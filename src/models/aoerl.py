"""AOERL: Acquisition-Operator-Conditioned Scene Representation Learning with strict U(1) & permutation discipline.

Supports four controlled ablation levels:
- L0: Fixed-index raw-channel encoder/decoder without physical metadata theta (IQ-JEPA-style control).
- L1: Global scalar metadata FiLM conditioning (arXiv:2610.05751-style coarse conditioning control).
- L2: Continuous physical coordinate tokenization (strict receive-element permutation equivariance + U(1) phase equivariance).
- L3: L2 + differentiable DAS physics consistency + cross-protocol counterfactual rendering D(Z_a, theta_b) ~ Y_b.
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.operator_schema import AcquisitionOperator
from src.physics.differentiable_us import DifferentiableDAS, make_canonical_grid


class ComplexLinear(nn.Module):
    """Bias-free complex linear layer preserving strict U(1) phase equivariance: W(e^{i a} z) = e^{i a} W(z)."""

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.wr = nn.Linear(in_features, out_features, bias=False)
        self.wi = nn.Linear(in_features, out_features, bias=False)
        scale = 1.0 / math.sqrt(2.0 * in_features)
        nn.init.normal_(self.wr.weight, std=scale)
        nn.init.normal_(self.wi.weight, std=scale)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        zr, zi = z.real, z.imag
        out_r = self.wr(zr) - self.wi(zi)
        out_i = self.wr(zi) + self.wi(zr)
        return torch.complex(out_r, out_i)


class ModReLU(nn.Module):
    """Phase-preserving radial nonlinearity: ReLU(|z| + b) * z / (|z| + eps). Strictly U(1)-equivariant."""

    def __init__(self, features: int, eps: float = 1e-6):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(features))
        self.eps = eps

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        mag = torch.sqrt(z.real ** 2 + z.imag ** 2 + self.eps ** 2)
        scale = F.relu(mag + self.bias) / mag
        return torch.complex(z.real * scale, z.imag * scale)


class ComplexRMSNorm(nn.Module):
    """Strictly U(1)-equivariant RMS normalization on complex vectors."""

    def __init__(self, features: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(features))
        self.eps = eps

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt((z.real ** 2 + z.imag ** 2).mean(dim=-1, keepdim=True) + self.eps)
        scale = self.weight / rms
        return torch.complex(z.real * scale, z.imag * scale)


class ComplexFFN(nn.Module):
    """Two-layer U(1)-equivariant complex feed-forward block."""

    def __init__(self, dim: int, mult: int = 2):
        super().__init__()
        self.fc1 = ComplexLinear(dim, dim * mult)
        self.act = ModReLU(dim * mult)
        self.fc2 = ComplexLinear(dim * mult, dim)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(z)))


class HermitianCrossAttention(nn.Module):
    """U(1)-equivariant cross-attention using real-valued physical coordinate affinity + Hermitian inner product.

    Under global phase rotation z -> e^{i a} z:
      - Real physical coordinate logits are unchanged.
      - Hermitian inner product Re(q^* k) is invariant to a.
      - Output sum_j A_ij v_j rotates by e^{i a} (strict U(1) equivariance).
    """

    def __init__(self, dim: int, coord_dim: int, num_heads: int = 4):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.q_coord = nn.Linear(coord_dim, dim)
        self.k_coord = nn.Linear(coord_dim, dim)
        self.q_complex = ComplexLinear(dim, dim)
        self.k_complex = ComplexLinear(dim, dim)
        self.v_complex = ComplexLinear(dim, dim)
        self.out_proj = ComplexLinear(dim, dim)

    def forward(
        self,
        q_coords: torch.Tensor,
        k_coords: torch.Tensor,
        kv_complex: torch.Tensor,
        q_complex: Optional[torch.Tensor] = None,
        kv_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            q_coords: [B, Nq, coord_dim] real
            k_coords: [B, Nk, coord_dim] real
            kv_complex: [B, Nk, dim] complex
            q_complex: optional [B, Nq, dim] complex
            kv_mask: optional [B, Nk] bool (True = valid, False = masked out)
        Returns:
            out: [B, Nq, dim] complex
        """
        bsz, nq, _ = q_coords.shape
        nk = k_coords.shape[1]

        qc = self.q_coord(q_coords).view(bsz, nq, self.num_heads, self.head_dim).transpose(1, 2)
        kc = self.k_coord(k_coords).view(bsz, nk, self.num_heads, self.head_dim).transpose(1, 2)
        logits = torch.matmul(qc, kc.transpose(-2, -1)) * self.scale  # [B, H, Nq, Nk] real

        if q_complex is not None:
            qz = self.q_complex(q_complex).view(bsz, nq, self.num_heads, self.head_dim).transpose(1, 2)
            kz = self.k_complex(kv_complex).view(bsz, nk, self.num_heads, self.head_dim).transpose(1, 2)
            # Re(q^* k) = q_r k_r + q_i k_i -> strictly U(1)-invariant!
            herm = (
                torch.matmul(qz.real, kz.real.transpose(-2, -1))
                + torch.matmul(qz.imag, kz.imag.transpose(-2, -1))
            ) * self.scale
            logits = logits + herm

        if kv_mask is not None:
            logits = logits.masked_fill(~kv_mask.view(bsz, 1, 1, nk), -1e9)

        attn = torch.softmax(logits, dim=-1)  # [B, H, Nq, Nk] real
        vz = self.v_complex(kv_complex).view(bsz, nk, self.num_heads, self.head_dim).transpose(1, 2)
        out_r = torch.matmul(attn, vz.real).transpose(1, 2).reshape(bsz, nq, self.dim)
        out_i = torch.matmul(attn, vz.imag).transpose(1, 2).reshape(bsz, nq, self.dim)
        return self.out_proj(torch.complex(out_r, out_i))


def build_token_physical_coords(
    theta: AcquisitionOperator,
    n_time_patches: int,
    device: torch.device,
) -> torch.Tensor:
    """Build permutation-equivariant continuous physical descriptor for every (m, e, p_t) token.

    Returns:
        coords: [M * E * P_t, 12] real float32 tensor.
    """
    geom = theta.probe_geometry.to(device)        # [E, 3]
    tx_orig = theta.tx_origins.to(device)         # [M, 3]
    tx_ang = theta.tx_angles.to(device)           # [M]
    n_tx = tx_ang.shape[0]
    n_el = geom.shape[0]

    # Normalized physical time / depth centers for each time patch
    t_centers = (
        theta.initial_time
        + (torch.arange(n_time_patches, dtype=torch.float32, device=device) + 0.5)
        * (theta.n_ax / float(n_time_patches))
        / theta.sampling_frequency
    )
    depth_centers = 0.5 * theta.sound_speed * t_centers  # meters, [P_t]

    # Broadcast to [M, E, P_t]
    el_x = geom[:, 0].view(1, n_el, 1).expand(n_tx, n_el, n_time_patches) * 50.0
    el_z = geom[:, 2].view(1, n_el, 1).expand(n_tx, n_el, n_time_patches) * 50.0
    tx_ox = tx_orig[:, 0].view(n_tx, 1, 1).expand(n_tx, n_el, n_time_patches) * 50.0
    tx_oz = tx_orig[:, 2].view(n_tx, 1, 1).expand(n_tx, n_el, n_time_patches) * 50.0
    sin_a = torch.sin(tx_ang).view(n_tx, 1, 1).expand(n_tx, n_el, n_time_patches)
    cos_a = torch.cos(tx_ang).view(n_tx, 1, 1).expand(n_tx, n_el, n_time_patches)
    z_est = depth_centers.view(1, 1, n_time_patches).expand(n_tx, n_el, n_time_patches) * 25.0
    fc_n = torch.full_like(el_x, theta.center_frequency / 1e7)
    fs_n = torch.full_like(el_x, theta.sampling_frequency / 1e7)
    c_n = torch.full_like(el_x, (theta.sound_speed - 1540.0) / 100.0)
    tx_t = torch.full_like(el_x, float(theta.tx_type_id) / 3.0)
    pf_t = torch.full_like(el_x, float(theta.probe_family_id) / 3.0)

    coords = torch.stack(
        [el_x, el_z, tx_ox, tx_oz, sin_a, cos_a, z_est, fc_n, fs_n, c_n, tx_t, pf_t],
        dim=-1,
    )
    return coords.reshape(-1, 12)


class AOERLModel(nn.Module):
    """Acquisition-Operator-Conditioned Scene Representation & Cross-Protocol Rendering Model.

    Ablation levels:
      - 'L0': Fixed index coordinates only (no physical theta metadata)
      - 'L1': Fixed index coordinates + global scalar FiLM conditioning on theta
      - 'L2': Continuous physical coordinate tokenization (strict permutation & U(1) discipline)
      - 'L3': Same architecture as L2, paired with differentiable DAS physics consistency in AOERLLoss
    """

    def __init__(
        self,
        level: str = "L3",
        dim: int = 64,
        num_heads: int = 4,
        patch_t: int = 16,
        scene_nz: int = 12,
        scene_nx: int = 12,
        coord_dim: int = 32,
        max_fixed_tokens: int = 32768,
    ):
        super().__init__()
        assert level in ("L0", "L1", "L2", "L3"), f"Invalid level: {level}"
        self.level = level
        self.dim = dim
        self.patch_t = patch_t
        self.scene_nz = scene_nz
        self.scene_nx = scene_nx
        self.n_scene = scene_nz * scene_nx

        # Patch tokenizer: complex time patch [patch_t] -> complex embedding [dim]
        self.patch_proj = ComplexLinear(patch_t, dim)
        self.patch_norm = ComplexRMSNorm(dim)

        # Coordinate / metadata encoders by ablation level
        if level in ("L0", "L1"):
            self.fixed_pos = nn.Parameter(torch.randn(1, max_fixed_tokens, coord_dim) * 0.02)
            self.scene_coord_emb = nn.Parameter(torch.randn(1, self.n_scene, coord_dim) * 0.02)
        if level == "L1":
            # Global scalar FiLM modulation (positive radial scale preserves U(1) phase equivariance)
            self.film_enc = nn.Sequential(nn.Linear(12, dim), nn.SiLU(), nn.Linear(dim, dim))
            self.film_dec = nn.Sequential(nn.Linear(12, dim), nn.SiLU(), nn.Linear(dim, dim))
        if level in ("L2", "L3"):
            self.token_coord_mlp = nn.Sequential(
                nn.Linear(12, coord_dim),
                nn.SiLU(),
                nn.Linear(coord_dim, coord_dim),
            )
            self.scene_coord_mlp = nn.Sequential(
                nn.Linear(3, coord_dim),
                nn.SiLU(),
                nn.Linear(coord_dim, coord_dim),
            )

        # Canonical scene encoder E_phi: cross-attention from canonical grid -> channel tokens + refinement
        self.enc_cross = HermitianCrossAttention(dim=dim, coord_dim=coord_dim, num_heads=num_heads)
        self.enc_norm1 = ComplexRMSNorm(dim)
        self.enc_self = HermitianCrossAttention(dim=dim, coord_dim=coord_dim, num_heads=num_heads)
        self.enc_norm2 = ComplexRMSNorm(dim)
        self.enc_ffn = ComplexFFN(dim)
        self.enc_norm3 = ComplexRMSNorm(dim)

        # Operator-conditioned counterfactual rendering decoder D_psi: target operator queries Z -> target IQ
        self.dec_cross = HermitianCrossAttention(dim=dim, coord_dim=coord_dim, num_heads=num_heads)
        self.dec_norm1 = ComplexRMSNorm(dim)
        self.dec_ffn = ComplexFFN(dim)
        self.dec_norm2 = ComplexRMSNorm(dim)
        self.out_patch_proj = ComplexLinear(dim, patch_t)

        # Register canonical scene coordinates [Nz*Nx, 3]
        grid = make_canonical_grid(nx=scene_nx, nz=scene_nz)
        self.register_buffer("scene_grid_xyz", grid.reshape(-1, 3))

    def _get_coords(
        self,
        bsz: int,
        theta: AcquisitionOperator,
        n_time_patches: int,
        n_tokens: int,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.level in ("L0", "L1"):
            tok_c = self.fixed_pos[:, :n_tokens, :].expand(bsz, -1, -1)
            scn_c = self.scene_coord_emb.expand(bsz, -1, -1)
        else:
            raw_tok = build_token_physical_coords(theta, n_time_patches, device=device)  # [Nk, 12]
            tok_c = self.token_coord_mlp(raw_tok).unsqueeze(0).expand(bsz, -1, -1)
            scn_pts = self.scene_grid_xyz.to(device) * torch.tensor([50.0, 50.0, 25.0], device=device)
            scn_c = self.scene_coord_mlp(scn_pts).unsqueeze(0).expand(bsz, -1, -1)
        return tok_c, scn_c

    def encode(
        self,
        y_iq: torch.Tensor,
        theta: AcquisitionOperator,
        token_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Encode complex IQ [B, M, E, T] under operator theta into canonical scene Z [B, N_scene, D]."""
        if y_iq.ndim == 3:
            y_iq = y_iq.unsqueeze(0)
        bsz, n_tx, n_el, n_ax = y_iq.shape
        dev = y_iq.device

        # Pad time axis to multiple of patch_t
        pad_t = (self.patch_t - (n_ax % self.patch_t)) % self.patch_t
        if pad_t > 0:
            y_iq = F.pad(y_iq, (0, pad_t))
        n_tp = y_iq.shape[-1] // self.patch_t

        patches = y_iq.reshape(bsz, n_tx * n_el * n_tp, self.patch_t)
        tok = self.patch_norm(self.patch_proj(patches))  # [B, Nk, D] complex

        if self.level == "L1":
            gvec = theta.global_scalar_vector(device=dev)
            scale = (1.0 + 0.25 * torch.tanh(self.film_enc(gvec))).view(1, 1, self.dim)
            tok = torch.complex(tok.real * scale, tok.imag * scale)

        tok_c, scn_c = self._get_coords(bsz, theta, n_tp, tok.shape[1], dev)

        z = self.enc_cross(scn_c, tok_c, tok, q_complex=None, kv_mask=token_mask)
        z = self.enc_norm1(z)
        z = self.enc_norm2(z + self.enc_self(scn_c, scn_c, z, q_complex=z))
        z = self.enc_norm3(z + self.enc_ffn(z))
        return z

    def decode(
        self,
        z: torch.Tensor,
        theta_target: AcquisitionOperator,
    ) -> torch.Tensor:
        """Counterfactually render target-protocol complex IQ [B, M_b, E_b, T_b] from scene Z and operator theta_target."""
        bsz = z.shape[0]
        dev = z.device
        n_tx = int(theta_target.tx_angles.shape[0])
        n_el = int(theta_target.probe_geometry.shape[0])
        n_ax = int(theta_target.n_ax)
        n_tp = math.ceil(n_ax / self.patch_t)
        n_tokens = n_tx * n_el * n_tp

        tok_c, scn_c = self._get_coords(bsz, theta_target, n_tp, n_tokens, dev)
        h = self.dec_cross(tok_c, scn_c, z, q_complex=None)
        if self.level == "L1":
            gvec = theta_target.global_scalar_vector(device=dev)
            scale = (1.0 + 0.25 * torch.tanh(self.film_dec(gvec))).view(1, 1, self.dim)
            h = torch.complex(h.real * scale, h.imag * scale)

        h = self.dec_norm1(h)
        h = self.dec_norm2(h + self.dec_ffn(h))
        pred_patches = self.out_patch_proj(h)  # [B, M*E*P_t, patch_t] complex
        pred_iq = pred_patches.reshape(bsz, n_tx, n_el, n_tp * self.patch_t)[..., :n_ax]
        return pred_iq

    def forward(
        self,
        y_a: torch.Tensor,
        theta_a: AcquisitionOperator,
        theta_b: Optional[AcquisitionOperator] = None,
        token_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        z_a = self.encode(y_a, theta_a, token_mask=token_mask)
        y_hat_a = self.decode(z_a, theta_a)
        out = {"z_a": z_a, "y_hat_a": y_hat_a}
        if theta_b is not None:
            out["y_hat_a2b"] = self.decode(z_a, theta_b)
        return out


class AOERLLoss(nn.Module):
    """Anti-collapse physics-closed AOERL objective:
      L = L_mask + lambda_xrender * L_xrender + lambda_phys * L_phys (+ lambda_align * L_align)
    """

    def __init__(
        self,
        lambda_xrender: float = 1.0,
        lambda_phys: float = 0.5,
        lambda_align: float = 0.0,
        das_grid_size: int = 32,
    ):
        super().__init__()
        self.lambda_xrender = lambda_xrender
        self.lambda_phys = lambda_phys
        self.lambda_align = lambda_align
        self.das = DifferentiableDAS(f_number=1.5)
        self.das_grid_size = das_grid_size

    @staticmethod
    def complex_l1(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        diff = pred - target
        return torch.sqrt(diff.real ** 2 + diff.imag ** 2 + 1e-8).mean()

    def forward(
        self,
        model: AOERLModel,
        y_a: torch.Tensor,
        theta_a: AcquisitionOperator,
        y_b: Optional[torch.Tensor] = None,
        theta_b: Optional[AcquisitionOperator] = None,
        mask_ratio: float = 0.25,
    ) -> Dict[str, torch.Tensor]:
        if y_a.ndim == 3:
            y_a = y_a.unsqueeze(0)
        bsz, n_tx, n_el, n_ax = y_a.shape
        dev = y_a.device
        n_tp = math.ceil(n_ax / model.patch_t)
        n_tokens = n_tx * n_el * n_tp

        keep_mask = torch.rand(bsz, n_tokens, device=dev) > mask_ratio
        # Ensure at least one visible token per sample
        keep_mask[:, 0] = True

        out = model(y_a, theta_a, theta_b=theta_b, token_mask=keep_mask)
        l_mask = self.complex_l1(out["y_hat_a"], y_a)
        total = l_mask
        losses: Dict[str, torch.Tensor] = {"l_mask": l_mask}

        if y_b is not None and theta_b is not None:
            if y_b.ndim == 3:
                y_b = y_b.unsqueeze(0)
            y_a2b = out["y_hat_a2b"]
            l_xrender = self.complex_l1(y_a2b, y_b)
            losses["l_xrender"] = l_xrender
            total = total + self.lambda_xrender * l_xrender

            if model.level == "L3" and self.lambda_phys > 0.0:
                grid = make_canonical_grid(nx=self.das_grid_size, nz=self.das_grid_size, device=dev)
                bf_pred = self.das(y_a2b, theta_b, grid)
                bf_gt = self.das(y_b, theta_b, grid).detach()
                l_phys = self.complex_l1(bf_pred, bf_gt)
                losses["l_phys"] = l_phys
                total = total + self.lambda_phys * l_phys

            if self.lambda_align > 0.0:
                z_b = model.encode(y_b, theta_b).detach()
                l_align = self.complex_l1(out["z_a"], z_b)
                losses["l_align"] = l_align
                total = total + self.lambda_align * l_align

        losses["total"] = total
        return losses
