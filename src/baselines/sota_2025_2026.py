"""Paper-faithful implementations of 2026 (Primary) + 2025 (Secondary) SOTA baselines & Classical DAS/DMAS.

Classical Physics:
  - C1: Matched-theta DAS (DifferentiableDAS)
  - C2: Matched-theta Signed DMAS (Matrone et al., IEEE TMI 2015)

2026 SOTA (Primary):
  - S1: FiLMObjBeamformer (arXiv:2610.05751 — ToF channel cube -> FiLM objective/aperture-conditioned apodization)
  - S2: IQJEPAModel (arXiv:2607.22351 — Hermitian ViT front-end + Conjugate-Product FFN + EMA I-JEPA + readout)
  - S3: RFInterpMultiObj (arXiv:2609.28775 — Random-skip masking + RF L1 / Beamformed MSE with EMA balancing)
  - S4: DomainAlignBeamformer (Pan et al., Ultrasonics 2026 / PIDL-CoMTUS — Delayed-RF + CORAL alignment)

2025 SOTA (Secondary):
  - S5: BINNModel (Xiao & Yu, Ultrasonics 2025 — Embedded differentiable DAS + multi-scale residual UNet)
  - S6: ModulatedGaborINR (arXiv:2510.05731 — IQ latent conditioner + Complex Gabor Wavelet coordinate INR)
  - S7: JointRFImgUnrolled (IEEE TCI 2025 / Seoni 2025 — Unrolled RF data-consistency + image refinement)
"""
from __future__ import annotations

import copy
import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.operator_schema import AcquisitionOperator
from src.models.aoerl import ComplexLinear, ComplexRMSNorm, ModReLU
from src.physics.differentiable_us import DifferentiableDAS, compute_two_way_travel_time


# ---------------------------------------------------------------------------
# Shared helper: ToF-delayed element-wise IQ cube [B, E, Nz, Nx]
# ---------------------------------------------------------------------------
def compute_tof_delayed_cube(
    iq: torch.Tensor,
    theta: AcquisitionOperator,
    grid_xyz: torch.Tensor,
    f_number: float = 1.5,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute ToF-aligned element-wise complex cube [B, E, Nz, Nx] and receive apodization [1, E, Nz, Nx]."""
    if iq.ndim == 3:
        iq = iq.unsqueeze(0)
    bsz, n_tx, n_el, n_ax = iq.shape
    nz, nx, _ = grid_xyz.shape
    pts = grid_xyz.reshape(-1, 3)
    n_pts = pts.shape[0]
    dev = iq.device

    tau, _ = compute_two_way_travel_time(pts, theta)  # [M, E, P]
    sample_idx = (tau - theta.initial_time) * theta.sampling_frequency
    valid = (sample_idx >= 0.0) & (sample_idx <= float(n_ax - 1))

    geom = theta.probe_geometry.to(dev)
    dx = torch.abs(pts[:, 0].unsqueeze(0) - geom[:, 0:1])
    dz = torch.clamp(pts[:, 2].unsqueeze(0) - geom[:, 2:3], min=1e-4)
    half_ap = dz / (2.0 * f_number)
    apod = torch.clamp(1.0 - (dx / (half_ap + 1e-6)) ** 2, min=0.0)
    apod_me = apod.unsqueeze(0) * valid.float()  # [M, E, P]

    norm_t = (2.0 * sample_idx / max(float(n_ax - 1), 1.0)) - 1.0
    iq_ri = torch.stack([iq.real, iq.imag], dim=1).permute(0, 2, 3, 1, 4).reshape(bsz * n_tx * n_el, 2, 1, n_ax)
    grid_t = norm_t.unsqueeze(0).expand(bsz, -1, -1, -1).reshape(bsz * n_tx * n_el, 1, n_pts, 1)
    sample_grid = torch.cat([grid_t, torch.zeros_like(grid_t)], dim=-1)
    sampled = F.grid_sample(iq_ri, sample_grid, mode="bilinear", padding_mode="zeros", align_corners=True)
    sampled = sampled.squeeze(2).reshape(bsz, n_tx, n_el, 2, n_pts)
    delayed = torch.complex(sampled[:, :, :, 0, :], sampled[:, :, :, 1, :])

    phase = 2.0 * math.pi * theta.center_frequency * tau
    rot = torch.complex(torch.cos(phase), torch.sin(phase)).unsqueeze(0)
    delayed = delayed * rot

    # Coherent sum over transmits M -> element-wise cube [B, E, Nz, Nx]
    el_cube = (delayed * valid.float().unsqueeze(0)).sum(dim=1) / valid.float().sum(dim=0).clamp(min=1.0).unsqueeze(0)
    el_cube = el_cube.reshape(bsz, n_el, nz, nx)
    el_apod = apod_me.mean(dim=0).reshape(1, n_el, nz, nx)
    return el_cube, el_apod


# ---------------------------------------------------------------------------
# C2: Classical Signed DMAS (Matrone et al., IEEE TMI 2015)
# ---------------------------------------------------------------------------
class ClassicalDMAS(nn.Module):
    """Complex phase-preserving signed Delay-Multiply-and-Sum coherence beamformer."""

    def __init__(self, f_number: float = 1.5):
        super().__init__()
        self.f_number = f_number

    def forward(self, iq: torch.Tensor, theta: AcquisitionOperator, grid_xyz: torch.Tensor) -> torch.Tensor:
        el_cube, el_apod = compute_tof_delayed_cube(iq, theta, grid_xyz, f_number=self.f_number)
        weighted = el_cube * el_apod
        mag = torch.sqrt(weighted.real ** 2 + weighted.imag ** 2 + 1e-12)
        # Signed square-root compression preserving phase: y_tilde = sqrt(|y|) * y / |y|
        y_tilde = weighted / torch.sqrt(mag + 1e-12)
        sum_y = y_tilde.sum(dim=1)
        sum_sq = (y_tilde ** 2).sum(dim=1)
        # DMAS = 0.5 * ((sum y_tilde)^2 - sum y_tilde^2), keep complex envelope via sqrt magnitude
        dmas = 0.5 * (sum_y ** 2 - sum_sq)
        dmas_mag = torch.sqrt(dmas.real ** 2 + dmas.imag ** 2 + 1e-12)
        # Re-attach coherent DAS phase for fair complex comparison
        das_sum = weighted.sum(dim=1)
        das_phase = das_sum / (torch.sqrt(das_sum.real ** 2 + das_sum.imag ** 2 + 1e-12))
        return das_phase * torch.sqrt(dmas_mag + 1e-12)


# ---------------------------------------------------------------------------
# S1 (2026 Primary): arXiv:2610.05751 — FiLM Objective-Conditioned Deep Beamforming
# ---------------------------------------------------------------------------
class FiLMConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, cond_dim: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm1 = nn.GroupNorm(min(8, out_ch), out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(min(8, out_ch), out_ch)
        self.film = nn.Linear(cond_dim, out_ch * 2)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.film(cond).chunk(2, dim=-1)
        h = self.norm1(self.conv1(x))
        h = h * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]
        h = F.silu(h)
        h = self.norm2(self.conv2(h))
        return F.silu(h + self.skip(x))


class FiLMObjBeamformer(nn.Module):
    """arXiv:2610.05751 faithful reproduction:
    ToF-delayed channel cube -> FiLM-conditioned spatially-varying receive apodization + residual refinement.
    Handles variable element count E via aperture-normalized 1D resampling to fixed canonical K channels.
    """

    def __init__(self, canonical_el: int = 48, hidden: int = 48, cond_dim: int = 14):
        super().__init__()
        self.canonical_el = canonical_el
        self.enc1 = FiLMConvBlock(canonical_el * 2 + 2, hidden, cond_dim)
        self.enc2 = FiLMConvBlock(hidden, hidden * 2, cond_dim)
        self.bot = FiLMConvBlock(hidden * 2, hidden * 2, cond_dim)
        self.dec1 = FiLMConvBlock(hidden * 2 + hidden, hidden, cond_dim)
        # Predicts spatially varying receive apodization weights [B, K, Nz, Nx] + residual IQ [B, 2, Nz, Nx]
        self.apod_head = nn.Conv2d(hidden, canonical_el, 1)
        self.res_head = nn.Conv2d(hidden, 2, 1)

    def _resample_el(self, x: torch.Tensor) -> torch.Tensor:
        """Resample [B, E, Nz, Nx] along element axis to [B, K, Nz, Nx] via linear interpolation."""
        bsz, n_el, nz, nx = x.shape
        if n_el == self.canonical_el:
            return x
        x_flat = x.reshape(bsz, n_el, nz * nx).transpose(1, 2)  # [B, P, E]
        x_res = F.interpolate(x_flat, size=self.canonical_el, mode="linear", align_corners=True)
        return x_res.transpose(1, 2).reshape(bsz, self.canonical_el, nz, nx)

    def forward(
        self,
        iq: torch.Tensor,
        theta: AcquisitionOperator,
        grid_xyz: torch.Tensor,
        objective_q: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        el_cube, el_apod = compute_tof_delayed_cube(iq, theta, grid_xyz)
        bsz = el_cube.shape[0]
        dev = el_cube.device

        # Resample element axis to canonical_el for fixed-channel conv backbone
        cube_r = self._resample_el(el_cube.real)
        cube_i = self._resample_el(el_cube.imag)
        apod_k = self._resample_el(el_apod.expand(bsz, -1, -1, -1))
        das_r = (cube_r * apod_k).sum(dim=1, keepdim=True) / apod_k.sum(dim=1, keepdim=True).clamp(min=1e-6)
        das_i = (cube_i * apod_k).sum(dim=1, keepdim=True) / apod_k.sum(dim=1, keepdim=True).clamp(min=1e-6)

        inp = torch.cat([cube_r, cube_i, das_r, das_i], dim=1)  # [B, 2K+2, Nz, Nx]
        q = objective_q.to(dev) if objective_q is not None else torch.tensor([0.5, 0.5], device=dev)
        if q.ndim == 1:
            q = q.unsqueeze(0).expand(bsz, -1)
        gvec = theta.global_scalar_vector(device=dev).unsqueeze(0).expand(bsz, -1)
        cond = torch.cat([gvec, q], dim=-1)  # [B, 14]

        h1 = self.enc1(inp, cond)
        h2 = self.enc2(F.avg_pool2d(h1, 2), cond)
        hb = self.bot(h2, cond)
        hu = F.interpolate(hb, size=h1.shape[-2:], mode="bilinear", align_corners=False)
        hd = self.dec1(torch.cat([hu, h1], dim=1), cond)

        # Spatially varying physics-grounded apodization weights modulated over geometric apodization
        w_delta = F.softplus(self.apod_head(hd) + 0.5) * apod_k
        w_norm = w_delta / w_delta.sum(dim=1, keepdim=True).clamp(min=1e-6)
        bf_r = (cube_r * w_norm).sum(dim=1) + 0.1 * self.res_head(hd)[:, 0]
        bf_i = (cube_i * w_norm).sum(dim=1) + 0.1 * self.res_head(hd)[:, 1]
        return torch.complex(bf_r, bf_i)


# ---------------------------------------------------------------------------
# S2 (2026 Primary): arXiv:2607.22351 — IQ-JEPA (Hermitian ViT + Conj-Prod FFN + EMA JEPA)
# ---------------------------------------------------------------------------
class HermitianFrontBlock(nn.Module):
    """IQ-JEPA complex front-end block: Hermitian self-attention + Conjugate-Product FFN (p = u * w^*)."""

    def __init__(self, dim: int, num_heads: int = 4):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.norm1 = ComplexRMSNorm(dim)
        self.qkv = ComplexLinear(dim, dim * 3)
        self.proj = ComplexLinear(dim, dim)
        self.norm2 = ComplexRMSNorm(dim)
        self.u_proj = ComplexLinear(dim, dim)
        self.w_proj = ComplexLinear(dim, dim)
        self.out_real = nn.Linear(dim * 2, dim * 2)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        bsz, n_tok, _ = z.shape
        zn = self.norm1(z)
        qkv = self.qkv(zn)
        q, k, v = qkv[..., :self.dim], qkv[..., self.dim:2*self.dim], qkv[..., 2*self.dim:]
        q = q.view(bsz, n_tok, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, n_tok, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, n_tok, self.num_heads, self.head_dim).transpose(1, 2)
        # Hermitian inner product Re(q^* k) -> strictly U(1)-invariant!
        logits = (
            torch.matmul(q.real, k.real.transpose(-2, -1))
            + torch.matmul(q.imag, k.imag.transpose(-2, -1))
        ) * self.scale
        attn = torch.softmax(logits, dim=-1)
        ar = torch.matmul(attn, v.real).transpose(1, 2).reshape(bsz, n_tok, self.dim)
        ai = torch.matmul(attn, v.imag).transpose(1, 2).reshape(bsz, n_tok, self.dim)
        z = z + self.proj(torch.complex(ar, ai))

        # Conjugate-Product FFN: p = u * conj(w) -> U(1)-invariant phase differences -> real domain!
        zn2 = self.norm2(z)
        u = self.u_proj(zn2)
        w = self.w_proj(zn2)
        # u * conj(w) = (ur*wr + ui*wi) + j(ui*wr - ur*wi)
        pr = u.real * w.real + u.imag * w.imag
        pi = u.imag * w.real - u.real * w.imag
        real_feat = torch.cat([pr, pi], dim=-1)  # [B, N, 2D] real & U(1)-invariant!
        return self.out_real(real_feat)


class IQJEPAModel(nn.Module):
    """arXiv:2607.22351 faithful reproduction (scaled cleanly for RTX 2080 Ti 11 GB):
    Complex patch tokenizer -> 1 Hermitian Front Block (Conj-Prod FFN) -> 4 real ViT backbone blocks
    + EMA target encoder + predictor for I-JEPA latent SSL + image-formation readout head (no theta geometry).
    """

    def __init__(self, canonical_h: int = 48, canonical_w: int = 48, patch: int = 6, dim: int = 64, depth: int = 4):
        super().__init__()
        self.canonical_h = canonical_h
        self.canonical_w = canonical_w
        self.patch = patch
        self.grid_h = canonical_h // patch
        self.grid_w = canonical_w // patch
        self.n_patches = self.grid_h * self.grid_w
        self.real_dim = dim * 2

        self.patch_proj = ComplexLinear(patch * patch, dim)
        self.front = HermitianFrontBlock(dim, num_heads=4)
        self.pos_emb = nn.Parameter(torch.randn(1, self.n_patches, self.real_dim) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=self.real_dim, nhead=4, dim_feedforward=self.real_dim * 2,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.backbone = nn.TransformerEncoder(enc_layer, num_layers=depth)
        self.predictor = nn.Sequential(
            nn.Linear(self.real_dim, self.real_dim), nn.GELU(), nn.Linear(self.real_dim, self.real_dim)
        )
        # EMA target encoder (no grad)
        self.target_patch = copy.deepcopy(self.patch_proj)
        self.target_front = copy.deepcopy(self.front)
        self.target_backbone = copy.deepcopy(self.backbone)
        for p in list(self.target_patch.parameters()) + list(self.target_front.parameters()) + list(self.target_backbone.parameters()):
            p.requires_grad = False

        # Downstream beamforming readout head (maps fixed-layout IQ-JEPA tokens -> complex image)
        self.das = DifferentiableDAS(f_number=1.5)
        self.readout = nn.Sequential(
            nn.Conv2d(self.real_dim + 2, 64, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 2, 1),
        )

    def _iq_to_patches(self, iq: torch.Tensor) -> torch.Tensor:
        """Reshape arbitrary [B, M, E, T] raw IQ into fixed [B, N_patches, patch*patch] complex patches (no theta)."""
        if iq.ndim == 3:
            iq = iq.unsqueeze(0)
        bsz, n_tx, n_el, n_ax = iq.shape
        # Concatenate transmit angles laterally as in IQ-JEPA: [B, 2, T, M*E]
        x_ri = torch.stack([iq.real, iq.imag], dim=1).permute(0, 1, 4, 2, 3).reshape(bsz, 2, n_ax, n_tx * n_el)
        x_res = F.interpolate(x_ri, size=(self.canonical_h, self.canonical_w), mode="bilinear", align_corners=False)
        xc = torch.complex(x_res[:, 0], x_res[:, 1])  # [B, H, W]
        p = self.patch
        xc = xc.view(bsz, self.grid_h, p, self.grid_w, p).permute(0, 1, 3, 2, 4).reshape(bsz, self.n_patches, p * p)
        return xc

    def encode_context(self, iq: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        patches = self._iq_to_patches(iq)
        z = self.patch_proj(patches)
        h = self.front(z) + self.pos_emb
        if mask is not None:
            h = torch.where(mask.unsqueeze(-1), torch.zeros_like(h), h)
        return self.backbone(h)

    @torch.no_grad()
    def encode_target(self, iq: torch.Tensor) -> torch.Tensor:
        patches = self._iq_to_patches(iq)
        z = self.target_patch(patches)
        h = self.target_front(z) + self.pos_emb
        return self.target_backbone(h)

    @torch.no_grad()
    def update_ema(self, momentum: float = 0.996) -> None:
        for ps, pt in zip(self.patch_proj.parameters(), self.target_patch.parameters()):
            pt.data.mul_(momentum).add_(ps.data, alpha=1.0 - momentum)
        for ps, pt in zip(self.front.parameters(), self.target_front.parameters()):
            pt.data.mul_(momentum).add_(ps.data, alpha=1.0 - momentum)
        for ps, pt in zip(self.backbone.parameters(), self.target_backbone.parameters()):
            pt.data.mul_(momentum).add_(ps.data, alpha=1.0 - momentum)

    def jepa_ssl_loss(self, iq: torch.Tensor) -> torch.Tensor:
        """I-JEPA style latent MSE with ~28% visible context / 72% masked target blocks."""
        z_tgt = self.encode_target(iq)
        bsz, n_tok, _ = z_tgt.shape
        mask = torch.rand(bsz, n_tok, device=iq.device) < 0.70
        mask[:, 0] = False  # keep at least 1 context token
        if not mask.any():
            mask[:, -1] = True
        z_ctx = self.encode_context(iq, mask=mask)
        z_pred = self.predictor(z_ctx)
        return F.mse_loss(z_pred[mask], z_tgt[mask])

    def forward(self, iq: torch.Tensor, theta: AcquisitionOperator, grid_xyz: torch.Tensor) -> torch.Tensor:
        feats = self.encode_context(iq)  # [B, Gh*Gw, 2D]
        bsz = feats.shape[0]
        fmap = feats.transpose(1, 2).reshape(bsz, self.real_dim, self.grid_h, self.grid_w)
        bf_das = self.das(iq, theta, grid_xyz)
        fmap_up = F.interpolate(fmap, size=bf_das.shape[-2:], mode="bilinear", align_corners=False)
        das_ri = torch.stack([bf_das.real, bf_das.imag], dim=1)
        out = das_ri + 0.25 * self.readout(torch.cat([fmap_up, das_ri], dim=1))
        return torch.complex(out[:, 0], out[:, 1])


# ---------------------------------------------------------------------------
# S3 (2026 Primary): arXiv:2609.28775 — Random-Skip Physics-Guided RF Interpolation
# ---------------------------------------------------------------------------
class RFInterpMultiObj(nn.Module):
    """arXiv:2609.28775 faithful reproduction:
    Random-skip channel/transmit masking + residual 2D RF-channel UNet + EMA-balanced RF L1 & DAS MSE.
    """

    def __init__(self, hidden: int = 48):
        super().__init__()
        self.das = DifferentiableDAS(f_number=1.5)
        self.enc1 = nn.Sequential(nn.Conv2d(3, hidden, 3, padding=1), nn.SiLU(), nn.Conv2d(hidden, hidden, 3, padding=1), nn.SiLU())
        self.enc2 = nn.Sequential(nn.Conv2d(hidden, hidden * 2, 3, stride=2, padding=1), nn.SiLU(), nn.Conv2d(hidden * 2, hidden * 2, 3, padding=1), nn.SiLU())
        self.dec1 = nn.Sequential(nn.Conv2d(hidden * 3, hidden, 3, padding=1), nn.SiLU(), nn.Conv2d(hidden, 2, 3, padding=1))
        self.register_buffer("ema_rf", torch.tensor(1.0))
        self.register_buffer("ema_bf", torch.tensor(1.0))

    def interpolate_iq(self, iq_masked: torch.Tensor, keep_mask: torch.Tensor) -> torch.Tensor:
        if iq_masked.ndim == 3:
            iq_masked = iq_masked.unsqueeze(0)
        bsz, n_tx, n_el, n_ax = iq_masked.shape
        x = iq_masked.reshape(bsz * n_tx, n_el, n_ax)
        m = keep_mask.expand(bsz, n_tx, n_el, n_ax).reshape(bsz * n_tx, n_el, n_ax).float()
        inp = torch.stack([x.real, x.imag, m], dim=1)
        h1 = self.enc1(inp)
        h2 = self.enc2(h1)
        hu = F.interpolate(h2, size=h1.shape[-2:], mode="bilinear", align_corners=False)
        pred = self.dec1(torch.cat([hu, h1], dim=1))
        out_r = torch.where(m > 0.5, x.real + 0.15 * pred[:, 0], pred[:, 0])
        out_i = torch.where(m > 0.5, x.imag + 0.15 * pred[:, 1], pred[:, 1])
        return torch.complex(out_r, out_i).reshape(bsz, n_tx, n_el, n_ax)

    def multi_objective_loss(
        self,
        iq_full: torch.Tensor,
        theta: AcquisitionOperator,
        grid_xyz: torch.Tensor,
        skip_rate: float = 0.5,
    ) -> torch.Tensor:
        if iq_full.ndim == 3:
            iq_full = iq_full.unsqueeze(0)
        bsz, n_tx, n_el, n_ax = iq_full.shape
        keep_el = (torch.rand(bsz, 1, n_el, 1, device=iq_full.device) > skip_rate)
        keep_el[:, :, 0, :] = True
        iq_in = iq_full * keep_el
        iq_rec = self.interpolate_iq(iq_in, keep_el)

        diff_rf = iq_rec - iq_full
        l_rf = torch.sqrt(diff_rf.real ** 2 + diff_rf.imag ** 2 + 1e-8).mean()
        bf_rec = self.das(iq_rec, theta, grid_xyz)
        bf_gt = self.das(iq_full, theta, grid_xyz).detach()
        l_bf = ((bf_rec.real - bf_gt.real) ** 2 + (bf_rec.imag - bf_gt.imag) ** 2).mean()

        if self.training:
            with torch.no_grad():
                self.ema_rf.mul_(0.95).add_(l_rf.detach(), alpha=0.05)
                self.ema_bf.mul_(0.95).add_(l_bf.detach(), alpha=0.05)
        return l_rf / self.ema_rf.clamp(min=1e-4) + l_bf / self.ema_bf.clamp(min=1e-4)

    def forward(self, iq: torch.Tensor, theta: AcquisitionOperator, grid_xyz: torch.Tensor) -> torch.Tensor:
        if iq.ndim == 3:
            iq = iq.unsqueeze(0)
        keep_all = torch.ones(iq.shape[0], 1, iq.shape[2], 1, device=iq.device, dtype=torch.bool)
        iq_ref = self.interpolate_iq(iq, keep_all)
        return self.das(iq_ref, theta, grid_xyz)


# ---------------------------------------------------------------------------
# S4 (2026 Primary): Pan et al. (Ultrasonics 2026) / PIDL-CoMTUS — Delayed-RF Domain Alignment
# ---------------------------------------------------------------------------
class DomainAlignBeamformer(nn.Module):
    """Delayed-RF deep beamformer with CORAL feature-covariance alignment across domains."""

    def __init__(self, hidden: int = 48):
        super().__init__()
        self.das = DifferentiableDAS(f_number=1.5)
        self.enc = nn.Sequential(
            nn.Conv2d(4, hidden, 3, padding=1), nn.GroupNorm(8, hidden), nn.SiLU(),
            nn.Conv2d(hidden, hidden, 3, padding=1), nn.GroupNorm(8, hidden), nn.SiLU(),
            nn.Conv2d(hidden, hidden, 3, padding=1), nn.GroupNorm(8, hidden), nn.SiLU(),
        )
        self.head = nn.Conv2d(hidden, 2, 1)

    def extract_features(self, iq: torch.Tensor, theta: AcquisitionOperator, grid_xyz: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        el_cube, el_apod = compute_tof_delayed_cube(iq, theta, grid_xyz)
        w = el_apod / el_apod.sum(dim=1, keepdim=True).clamp(min=1e-6)
        bf = (el_cube * w).sum(dim=1)
        # Coherence std across elements alongside coherent mean (delayed-RF multi-probe cues)
        std_r = el_cube.real.std(dim=1, keepdim=True)
        std_i = el_cube.imag.std(dim=1, keepdim=True)
        inp = torch.cat([bf.real.unsqueeze(1), bf.imag.unsqueeze(1), std_r, std_i], dim=1)
        feat = self.enc(inp)
        return feat, bf

    @staticmethod
    def coral_loss(feat_s: torch.Tensor, feat_t: torch.Tensor) -> torch.Tensor:
        """Second-order covariance alignment (Deep CORAL) between two domains/operators."""
        def cov(f):
            x = f.permute(0, 2, 3, 1).reshape(-1, f.shape[1])
            xc = x - x.mean(dim=0, keepdim=True)
            return (xc.T @ xc) / max(x.shape[0] - 1, 1)
        return F.mse_loss(cov(feat_s), cov(feat_t))

    def forward(self, iq: torch.Tensor, theta: AcquisitionOperator, grid_xyz: torch.Tensor) -> torch.Tensor:
        feat, bf = self.extract_features(iq, theta, grid_xyz)
        res = self.head(feat)
        return torch.complex(bf.real + res[:, 0], bf.imag + res[:, 1])


# ---------------------------------------------------------------------------
# S5 (2025 Secondary): BINN (Xiao & Yu, Ultrasonics 2025)
# ---------------------------------------------------------------------------
class BINNModel(nn.Module):
    """Beamforming-Integrated Neural Network (Xiao & Yu 2025): embedded DAS + multi-scale residual UNet."""

    def __init__(self, hidden: int = 48):
        super().__init__()
        self.das = DifferentiableDAS(f_number=1.5)
        self.e1 = nn.Sequential(nn.Conv2d(2, hidden, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(hidden, hidden, 3, padding=1), nn.ReLU(inplace=True))
        self.e2 = nn.Sequential(nn.Conv2d(hidden, hidden * 2, 3, stride=2, padding=1), nn.ReLU(inplace=True), nn.Conv2d(hidden * 2, hidden * 2, 3, padding=1), nn.ReLU(inplace=True))
        self.d1 = nn.Sequential(nn.Conv2d(hidden * 3, hidden, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(hidden, 2, 1))

    def forward(self, iq: torch.Tensor, theta: AcquisitionOperator, grid_xyz: torch.Tensor) -> torch.Tensor:
        bf = self.das(iq, theta, grid_xyz)
        x = torch.stack([bf.real, bf.imag], dim=1)
        h1 = self.e1(x)
        h2 = self.e2(h1)
        hu = F.interpolate(h2, size=h1.shape[-2:], mode="bilinear", align_corners=False)
        out = x + self.d1(torch.cat([hu, h1], dim=1))
        return torch.complex(out[:, 0], out[:, 1])


# ---------------------------------------------------------------------------
# S6 (2025 Secondary): arXiv:2510.05731 — Modulated Complex Gabor INR
# ---------------------------------------------------------------------------
class ComplexGaborLayer(nn.Module):
    """Complex Gabor wavelet activation psi(v) = exp(j w0 v - |s0 v|^2) for oscillatory ultrasound signals."""

    def __init__(self, in_dim: int, out_dim: int, omega0: float = 12.0, sigma0: float = 6.0):
        super().__init__()
        self.lin_r = nn.Linear(in_dim, out_dim)
        self.lin_i = nn.Linear(in_dim, out_dim)
        self.omega0 = omega0
        self.sigma0 = sigma0

    def forward(self, x_r: torch.Tensor, x_i: torch.Tensor, mod_shift: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        vr = self.lin_r(x_r) - self.lin_i(x_i)
        vi = self.lin_r(x_i) + self.lin_i(x_r)
        if mod_shift is not None:
            vr = vr + mod_shift
        mag2 = vr ** 2 + vi ** 2
        env = torch.exp(-((self.sigma0 * 0.1) ** 2) * mag2)
        phase = self.omega0 * 0.1 * vr
        return env * torch.cos(phase), env * torch.sin(phase)


class ModulatedGaborINR(nn.Module):
    """arXiv:2510.05731 faithful reproduction:
    IQ delayed-cube encoder -> prior latent embedding z_prior -> modulates Complex Gabor coordinate INR at (x, z).
    """

    def __init__(self, latent_dim: int = 64, hidden: int = 64):
        super().__init__()
        self.das = DifferentiableDAS(f_number=1.5)
        self.encoder = nn.Sequential(
            nn.Conv2d(2, 32, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.SiLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(64, latent_dim),
        )
        self.mod1 = nn.Linear(latent_dim, hidden)
        self.mod2 = nn.Linear(latent_dim, hidden)
        self.gabor1 = ComplexGaborLayer(4, hidden, omega0=10.0, sigma0=5.0)
        self.gabor2 = ComplexGaborLayer(hidden, hidden, omega0=10.0, sigma0=5.0)
        self.out_r = nn.Linear(hidden, 1)
        self.out_i = nn.Linear(hidden, 1)

    def forward(self, iq: torch.Tensor, theta: AcquisitionOperator, grid_xyz: torch.Tensor) -> torch.Tensor:
        bf = self.das(iq, theta, grid_xyz)  # [B, Nz, Nx]
        bsz, nz, nx = bf.shape
        x_in = torch.stack([bf.real, bf.imag], dim=1)
        z_prior = self.encoder(x_in)  # [B, latent_dim]

        # Query continuous normalized coordinates (x, z) + local DAS prior value
        pts = grid_xyz.to(bf.device)
        xn = (pts[..., 0] / 0.02).unsqueeze(0).expand(bsz, -1, -1)
        zn = ((pts[..., 2] - 0.025) / 0.02).unsqueeze(0).expand(bsz, -1, -1)
        coord_r = torch.stack([xn, zn, bf.real, bf.imag], dim=-1).reshape(bsz, nz * nx, 4)
        coord_i = torch.zeros_like(coord_r)

        s1 = self.mod1(z_prior).unsqueeze(1)
        s2 = self.mod2(z_prior).unsqueeze(1)
        h1r, h1i = self.gabor1(coord_r, coord_i, mod_shift=s1)
        h2r, h2i = self.gabor2(h1r, h1i, mod_shift=s2)
        dr = self.out_r(h2r).reshape(bsz, nz, nx)
        di = self.out_i(h2i).reshape(bsz, nz, nx)
        return torch.complex(bf.real + dr, bf.imag + di)


# ---------------------------------------------------------------------------
# S7 (2025 Secondary): IEEE TCI 2025 / Seoni 2025 — Unrolled Joint RF + Image Model
# ---------------------------------------------------------------------------
class JointRFImgUnrolled(nn.Module):
    """Model-based 2-stage unrolled residual network with joint RF-channel + beamformed-image refinement."""

    def __init__(self, hidden: int = 32):
        super().__init__()
        self.das = DifferentiableDAS(f_number=1.5)
        self.rf_block = nn.Sequential(
            nn.Conv2d(2, hidden, 3, padding=1), nn.SiLU(),
            nn.Conv2d(hidden, 2, 3, padding=1),
        )
        self.img_block1 = nn.Sequential(
            nn.Conv2d(2, hidden, 3, padding=1), nn.SiLU(),
            nn.Conv2d(hidden, 2, 3, padding=1),
        )
        self.img_block2 = nn.Sequential(
            nn.Conv2d(2, hidden, 3, padding=1), nn.SiLU(),
            nn.Conv2d(hidden, 2, 3, padding=1),
        )
        self.alpha_rf = nn.Parameter(torch.tensor(0.2))
        self.alpha_img = nn.Parameter(torch.tensor(0.3))

    def refine_rf(self, iq: torch.Tensor) -> torch.Tensor:
        if iq.ndim == 3:
            iq = iq.unsqueeze(0)
        bsz, n_tx, n_el, n_ax = iq.shape
        x = torch.stack([iq.real, iq.imag], dim=2).reshape(bsz * n_tx, 2, n_el, n_ax)
        dx = self.rf_block(x)
        out = x + self.alpha_rf * dx
        out = out.reshape(bsz, n_tx, 2, n_el, n_ax)
        return torch.complex(out[:, :, 0], out[:, :, 1])

    def forward(self, iq: torch.Tensor, theta: AcquisitionOperator, grid_xyz: torch.Tensor) -> torch.Tensor:
        iq_ref = self.refine_rf(iq)
        bf = self.das(iq_ref, theta, grid_xyz)
        x = torch.stack([bf.real, bf.imag], dim=1)
        x = x + self.alpha_img * self.img_block1(x)
        x = x + self.alpha_img * self.img_block2(x)
        return torch.complex(x[:, 0], x[:, 1])
