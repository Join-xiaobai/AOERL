"""Faithful PyTorch baseline implementations audited in Phase 1:
- IQJEPABaseline (arXiv:2607.22351-style L0 complex masked latent prediction without geometry conditioning)
- FiLMPhysicsBeamformer (arXiv:2610.05751-style L1 FiLM aperture-conditioned supervised beamformer)
- RandomSkipRFInterpolator (arXiv:2609.28775-style sparse-channel RF/IQ interpolation)
- BINNBaseline (Xiao & Yu 2025-style differentiable DAS + learned image-domain refinement)
"""
from __future__ import annotations

import copy
import math
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.operator_schema import AcquisitionOperator
from src.models.aoerl import ComplexFFN, ComplexLinear, ComplexRMSNorm, ModReLU
from src.physics.differentiable_us import DifferentiableDAS, make_canonical_grid


class IQJEPABaseline(nn.Module):
    """IQ-JEPA-style (arXiv:2607.22351) complex U(1)-equivariant masked latent prediction baseline (no theta)."""

    def __init__(self, patch_t: int = 16, dim: int = 64, num_heads: int = 4, max_tokens: int = 4096):
        super().__init__()
        self.patch_t = patch_t
        self.dim = dim
        self.proj = ComplexLinear(patch_t, dim)
        self.norm = ComplexRMSNorm(dim)
        self.ctx_ffn = ComplexFFN(dim)
        self.ctx_norm = ComplexRMSNorm(dim)
        self.predictor = nn.Sequential(ComplexLinear(dim, dim), ModReLU(dim), ComplexLinear(dim, dim))
        self.target_proj = copy.deepcopy(self.proj)
        self.target_ffn = copy.deepcopy(self.ctx_ffn)
        for p in list(self.target_proj.parameters()) + list(self.target_ffn.parameters()):
            p.requires_grad = False

    def encode_context(self, iq: torch.Tensor) -> torch.Tensor:
        if iq.ndim == 3:
            iq = iq.unsqueeze(0)
        bsz, n_tx, n_el, n_ax = iq.shape
        pad_t = (self.patch_t - (n_ax % self.patch_t)) % self.patch_t
        if pad_t > 0:
            iq = F.pad(iq, (0, pad_t))
        n_tp = iq.shape[-1] // self.patch_t
        x = iq.reshape(bsz, n_tx * n_el * n_tp, self.patch_t)
        h = self.norm(self.proj(x))
        return self.ctx_norm(h + self.ctx_ffn(h))

    @torch.no_grad()
    def encode_target(self, iq: torch.Tensor) -> torch.Tensor:
        if iq.ndim == 3:
            iq = iq.unsqueeze(0)
        bsz, n_tx, n_el, n_ax = iq.shape
        pad_t = (self.patch_t - (n_ax % self.patch_t)) % self.patch_t
        if pad_t > 0:
            iq = F.pad(iq, (0, pad_t))
        n_tp = iq.shape[-1] // self.patch_t
        x = iq.reshape(bsz, n_tx * n_el * n_tp, self.patch_t)
        h = self.target_proj(x)
        return h + self.target_ffn(h)

    def forward_jepa_loss(self, iq: torch.Tensor, mask_ratio: float = 0.5) -> torch.Tensor:
        if iq.ndim == 3:
            iq = iq.unsqueeze(0)
        z_tgt = self.encode_target(iq)
        # Zero-mask random tokens on input for masked latent prediction
        bsz, n_tok, _ = z_tgt.shape
        mask = torch.rand(bsz, n_tok, device=iq.device) < mask_ratio
        if not mask.any():
            mask[:, 0] = True
        z_ctx = self.encode_context(iq)
        z_ctx_masked = torch.where(mask.unsqueeze(-1), torch.zeros_like(z_ctx), z_ctx)
        z_pred = self.predictor(z_ctx_masked)
        diff = (z_pred - z_tgt)[mask]
        return torch.sqrt(diff.real ** 2 + diff.imag ** 2 + 1e-8).mean()


class FiLMResBlock2D(nn.Module):
    def __init__(self, channels: int, cond_dim: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.norm1 = nn.GroupNorm(8, channels)
        self.norm2 = nn.GroupNorm(8, channels)
        self.film = nn.Linear(cond_dim, channels * 2)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.film(cond).chunk(2, dim=-1)
        h = self.norm1(self.conv1(x))
        h = h * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]
        h = F.silu(h)
        h = self.norm2(self.conv2(h))
        return F.silu(x + h)


class FiLMPhysicsBeamformer(nn.Module):
    """arXiv:2610.05751-style FiLM aperture/objective-conditioned beamformer (L1 strong competitor)."""

    def __init__(self, hidden: int = 32, cond_dim: int = 12):
        super().__init__()
        self.das = DifferentiableDAS(f_number=1.5)
        self.in_conv = nn.Conv2d(2, hidden, 3, padding=1)
        self.block1 = FiLMResBlock2D(hidden, cond_dim)
        self.block2 = FiLMResBlock2D(hidden, cond_dim)
        self.out_conv = nn.Conv2d(hidden, 2, 1)

    def forward(
        self,
        iq: torch.Tensor,
        theta: AcquisitionOperator,
        grid_xyz: torch.Tensor,
    ) -> torch.Tensor:
        bf = self.das(iq, theta, grid_xyz)  # [B, Nz, Nx] complex
        x = torch.stack([bf.real, bf.imag], dim=1)  # [B, 2, Nz, Nx]
        cond = theta.global_scalar_vector(device=x.device).unsqueeze(0).expand(x.shape[0], -1)
        h = F.silu(self.in_conv(x))
        h = self.block1(h, cond)
        h = self.block2(h, cond)
        out = x + self.out_conv(h)
        return torch.complex(out[:, 0], out[:, 1])


class RandomSkipRFInterpolator(nn.Module):
    """arXiv:2609.28775-style sparse-channel RF/IQ interpolation control."""

    def __init__(self, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, hidden, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(hidden, hidden, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(hidden, 2, kernel_size=3, padding=1),
        )

    def forward(self, iq_masked: torch.Tensor, keep_el_mask: torch.Tensor) -> torch.Tensor:
        """Interpolate missing receive channels across [B, M, E, T]."""
        if iq_masked.ndim == 3:
            iq_masked = iq_masked.unsqueeze(0)
        bsz, n_tx, n_el, n_ax = iq_masked.shape
        x = iq_masked.reshape(bsz * n_tx, n_el, n_ax)
        m = keep_el_mask.view(1, n_el, 1).expand(bsz * n_tx, n_el, n_ax).float()
        inp = torch.stack([x.real, x.imag, m], dim=1)  # [B*M, 3, E, T]
        pred = self.net(inp)
        out_r = torch.where(m > 0.5, x.real, pred[:, 0])
        out_i = torch.where(m > 0.5, x.imag, pred[:, 1])
        return torch.complex(out_r, out_i).reshape(bsz, n_tx, n_el, n_ax)


class BINNBaseline(nn.Module):
    """Xiao & Yu (Ultrasonics 2025) BINN-style differentiable DAS + learned refinement without theta conditioning."""

    def __init__(self, hidden: int = 32):
        super().__init__()
        self.das = DifferentiableDAS(f_number=1.5)
        self.refine = nn.Sequential(
            nn.Conv2d(2, hidden, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, hidden, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, 2, 1),
        )

    def forward(self, iq: torch.Tensor, theta: AcquisitionOperator, grid_xyz: torch.Tensor) -> torch.Tensor:
        bf = self.das(iq, theta, grid_xyz)
        x = torch.stack([bf.real, bf.imag], dim=1)
        out = x + self.refine(x)
        return torch.complex(out[:, 0], out[:, 1])
