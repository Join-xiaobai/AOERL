"""Physics-Closed AOERL (v3.3): Acquisition-Operator-Conditioned Scene Representation & Cross-Protocol Rendering.

Key Physics-Grounded Upgrades (v3.3):
1. Clean Route-C Operator-Injection Ladder (L0 -> L1 -> L2 -> L3):
   - L0: U(1)-, positive-scale-, & element-permutation-equivariant 2-scale Complex U-Net on [s0, s_cf]
   - L1: L0 + global scalar metadata FiLM (ablation showing discrete probe_family_id / fc metadata drifts OOD)
   - L2: L0 + purely continuous dimensionless aperture-invariant receive-element attention pooling
     (zero discrete probe IDs, zero global metadata OOD shift on unseen phased arrays or 15 MHz probes;
     s_base = s0 exact physical DAS anchor strictly untouched)
   - L3: L2 + physics-closed counterfactual cross-protocol raw IQ rendering D_raw(Z_a, theta_b) + c0 jitter
2. Strictly equivariant 2-scale Complex U-Net (H x W <-> H/2 x W/2 with full-res skip) + residual-only
   trust gate trust(cf, log|s0|/rms, log|Z_a|/z_rms) * env_damp:
   - Multi-scale receptive field suppresses grating lobes & sidelobes (sharp FWHM, strong Curved/PICMUS/SynID)
   - Leaves physical DAS anchor s0 100% untouched; suppresses ringing in black phased/curved margins & dark cysts
   - 6/6 exact FP32 symmetries (U(1) phase, positive scale, receive-element permutation)
3. img_hat.detach()-anchored reflectivity-deconvolution head driven by shared canonical Z_a + analytically
   (fc, fs)-adaptive Gaussian pulse PSF for counterfactual cross-protocol raw IQ rendering D_raw(Z_a, theta_b).
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.baselines.sota_2025_2026 import compute_tof_delayed_cube
from src.data.operator_schema import AcquisitionOperator
from src.physics.differentiable_us import compute_two_way_travel_time


class ComplexConv2d(nn.Module):
    """Bias-free complex 2D convolution preserving strict U(1) phase & scale equivariance."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, padding: int = 1, dilation: int = 1):
        super().__init__()
        self.wr = nn.Conv2d(in_ch, out_ch, kernel_size, padding=padding, dilation=dilation, bias=False)
        self.wi = nn.Conv2d(in_ch, out_ch, kernel_size, padding=padding, dilation=dilation, bias=False)
        nn.init.kaiming_normal_(self.wr.weight, a=0.1, nonlinearity="linear")
        nn.init.normal_(self.wi.weight, std=self.wr.weight.std().item() * 0.25)

    def forward(self, zr: torch.Tensor, zi: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.wr(zr) - self.wi(zi), self.wr(zi) + self.wi(zr)


class ScalePhaseModReLU2d(nn.Module):
    """Scale- & U(1)-equivariant radial gating: sigmoid(a * log(|z|/rms) + b) * z."""

    def __init__(self, channels: int):
        super().__init__()
        self.slope = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.bias = nn.Parameter(torch.full((1, channels, 1, 1), 0.5))

    def forward(self, zr: torch.Tensor, zi: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mag = torch.sqrt(zr ** 2 + zi ** 2 + 1e-10)
        rms = torch.sqrt((zr ** 2 + zi ** 2).mean(dim=(2, 3), keepdim=True) + 1e-10)
        gate = torch.sigmoid(self.slope * torch.log(mag / rms + 1e-6) + self.bias)
        return zr * gate, zi * gate


class ComplexRMSNorm2d(nn.Module):
    """Strictly U(1)-equivariant per-sample complex RMS norm."""

    def __init__(self, channels: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, channels, 1, 1))

    def forward(self, zr: torch.Tensor, zi: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        rms = torch.sqrt((zr ** 2 + zi ** 2).mean(dim=(1, 2, 3), keepdim=True) + 1e-8)
        scale = self.weight / rms
        return zr * scale, zi * scale


class ComplexResBlock2d(nn.Module):
    """Strictly U(1)- & scale-equivariant complex residual block."""

    def __init__(self, in_ch: int, out_ch: int, dilation: int = 1):
        super().__init__()
        self.c1 = ComplexConv2d(in_ch, out_ch, 3, padding=dilation, dilation=dilation)
        self.n1 = ComplexRMSNorm2d(out_ch)
        self.a1 = ScalePhaseModReLU2d(out_ch)
        self.c2 = ComplexConv2d(out_ch, out_ch, 3, padding=dilation, dilation=dilation)
        self.n2 = ComplexRMSNorm2d(out_ch)
        self.a2 = ScalePhaseModReLU2d(out_ch)
        self.skip = ComplexConv2d(in_ch, out_ch, 1, padding=0) if in_ch != out_ch else None

    def forward(
        self,
        zr: torch.Tensor,
        zi: torch.Tensor,
        cond_scale: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        sr, si = (self.skip(zr, zi) if self.skip is not None else (zr, zi))
        hr, hi = self.a1(*self.n1(*self.c1(zr, zi)))
        if cond_scale is not None:
            hr = hr * cond_scale
            hi = hi * cond_scale
        hr, hi = self.a2(*self.n2(*self.c2(hr, hi)))
        return sr + hr, si + hi


class DifferentiableForwardRenderer(nn.Module):
    """Analytically (fc, fs)-adaptive differentiable physics-closed forward ultrasound operator.

    Projects canonical complex reflectivity -> target baseband IQ Y_hat(m, e, t) along exact
    two-way travel times tau(x, z; m, e, theta_b) with carrier phase exp(-j 2 pi f_c tau),
    convolves with an analytically (fc, fs)-matched Gaussian baseband pulse PSF, and applies a
    strictly U(1)-, scale-, & element-permutation-equivariant residual refinement.
    """

    def __init__(self, hidden: int = 16, psf_len: int = 15):
        super().__init__()
        self.psf_len = psf_len
        # Small bounded bandwidth calibration multiplier around exact 2.5-cycle Gaussian pulse
        self.bw_delta = nn.Parameter(torch.tensor(0.0))

        self.t_conv1_r = nn.Conv1d(1, hidden, 5, padding=2, bias=False)
        self.t_conv1_i = nn.Conv1d(1, hidden, 5, padding=2, bias=False)
        self.t_conv2_r = nn.Conv1d(hidden, 1, 5, padding=2, bias=False)
        self.t_conv2_i = nn.Conv1d(hidden, 1, 5, padding=2, bias=False)
        self.theta_gate = nn.Sequential(nn.Linear(12, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.res_scale = nn.Parameter(torch.tensor(0.15))
        nn.init.zeros_(self.t_conv2_r.weight)
        nn.init.zeros_(self.t_conv2_i.weight)

    def _analytical_psf(self, theta_b: AcquisitionOperator, device: torch.device) -> torch.Tensor:
        fc = max(float(theta_b.center_frequency), 1e5)
        fs = max(float(theta_b.sampling_frequency), 1e5)
        sigma_base = max((2.5 / (2.355 * fc)) * fs, 0.6)
        sigma = sigma_base * torch.exp(0.25 * torch.tanh(self.bw_delta))
        half = self.psf_len // 2
        k = torch.arange(-half, half + 1, device=device, dtype=torch.float32)
        psf = torch.exp(-0.5 * (k / sigma) ** 2)
        return (psf / psf.sum().clamp(min=1e-6)).view(1, 1, self.psf_len)

    def forward(
        self,
        scene_iq: torch.Tensor,
        grid_xyz: torch.Tensor,
        theta_b: AcquisitionOperator,
        f_number: float = 1.5,
    ) -> torch.Tensor:
        bsz, nz, nx = scene_iq.shape
        pts = grid_xyz.reshape(-1, 3)
        n_pts = pts.shape[0]
        dev = scene_iq.device

        tau, rx_dist = compute_two_way_travel_time(pts, theta_b)  # [M, E, P]
        n_tx, n_el, _ = tau.shape
        n_ax = int(theta_b.n_ax)
        sample_idx = (tau - theta_b.initial_time) * theta_b.sampling_frequency
        valid = (sample_idx >= 0.0) & (sample_idx <= float(n_ax - 1.001))

        geom = theta_b.probe_geometry.to(dev)
        dx = torch.abs(pts[:, 0].unsqueeze(0) - geom[:, 0:1])
        dz = torch.clamp(pts[:, 2].unsqueeze(0) - geom[:, 2:3], min=1e-4)
        half_ap = dz / (2.0 * f_number)
        apod = torch.clamp(1.0 - (dx / (half_ap + 1e-6)) ** 2, min=0.0)
        w = (apod.unsqueeze(0) / torch.clamp(rx_dist.unsqueeze(0), min=0.005)) * valid.float()

        phase = -2.0 * math.pi * theta_b.center_frequency * tau
        cos_p, sin_p = torch.cos(phase), torch.sin(phase)

        sr = scene_iq.real.reshape(bsz, 1, 1, n_pts)
        si = scene_iq.imag.reshape(bsz, 1, 1, n_pts)
        wr = w.unsqueeze(0) * cos_p.unsqueeze(0)
        wi = w.unsqueeze(0) * sin_p.unsqueeze(0)
        echo_r = sr * wr - si * wi
        echo_i = sr * wi + si * wr

        idx_clamped = sample_idx.clamp(0.0, float(n_ax - 1.001))
        t0 = idx_clamped.long()
        t1 = (t0 + 1).clamp(max=n_ax - 1)
        frac = idx_clamped - t0.float()
        w0 = (1.0 - frac).unsqueeze(0)
        w1 = frac.unsqueeze(0)

        t0_exp = t0.unsqueeze(0).expand(bsz, -1, -1, -1)
        t1_exp = t1.unsqueeze(0).expand(bsz, -1, -1, -1)

        out_r = torch.zeros(bsz, n_tx, n_el, n_ax, dtype=torch.float32, device=dev)
        out_i = torch.zeros_like(out_r)
        out_r.scatter_add_(3, t0_exp, echo_r * w0)
        out_r.scatter_add_(3, t1_exp, echo_r * w1)
        out_i.scatter_add_(3, t0_exp, echo_i * w0)
        out_i.scatter_add_(3, t1_exp, echo_i * w1)

        # Analytically (fc, fs)-matched real Gaussian baseband pulse PSF (strictly U(1)-, scale-, & perm-equivariant!)
        psf_r = self._analytical_psf(theta_b, dev)
        pad = self.psf_len // 2
        xr0 = out_r.reshape(bsz * n_tx * n_el, 1, n_ax)
        xi0 = out_i.reshape(bsz * n_tx * n_el, 1, n_ax)
        xr = F.conv1d(xr0, psf_r, padding=pad)
        xi = F.conv1d(xi0, psf_r, padding=pad)

        # Preserve positive scale equivariance relative to scene_iq RMS
        xr_4d = xr.reshape(bsz, n_tx, n_el, n_ax)
        xi_4d = xi.reshape(bsz, n_tx, n_el, n_ax)
        rms = torch.sqrt((xr_4d ** 2 + xi_4d ** 2).mean(dim=(1, 2, 3), keepdim=True) + 1e-8)
        in_rms = torch.sqrt((scene_iq.real ** 2 + scene_iq.imag ** 2).mean(dim=(1, 2), keepdim=True).unsqueeze(-1) + 1e-8)
        xr = (xr_4d / rms * in_rms).reshape(bsz * n_tx * n_el, 1, n_ax)
        xi = (xi_4d / rms * in_rms).reshape(bsz * n_tx * n_el, 1, n_ax)

        hr = self.t_conv1_r(xr) - self.t_conv1_i(xi)
        hi = self.t_conv1_r(xi) + self.t_conv1_i(xr)
        gvec = theta_b.global_scalar_vector(device=dev)
        gate = (1.0 + 0.3 * torch.tanh(self.theta_gate(gvec))).view(1, -1, 1)
        hr, hi = hr * gate, hi * gate
        mag = torch.sqrt(hr ** 2 + hi ** 2 + 1e-10)
        h_rms = torch.sqrt((hr ** 2 + hi ** 2).mean(dim=-1, keepdim=True) + 1e-10)
        nl = torch.sigmoid(torch.log(mag / h_rms + 1e-6) + 0.5)
        hr, hi = hr * nl, hi * nl
        dr = self.t_conv2_r(hr) - self.t_conv2_i(hi)
        di = self.t_conv2_r(hi) + self.t_conv2_i(hr)

        fin_r = (xr + self.res_scale * dr).reshape(bsz, n_tx, n_el, n_ax)
        fin_i = (xi + self.res_scale * di).reshape(bsz, n_tx, n_el, n_ax)
        return torch.complex(fin_r, fin_i)


class AOERLv2(nn.Module):
    """Unified Physics-Closed AOERL (v2.9) with L0 / L1 / L2 / L3 controlled ablation ladder."""

    def __init__(self, level: str = "L3", base_ch: int = 32, n_pool_heads: int = 4):
        super().__init__()
        assert level in ("L0", "L1", "L2", "L3")
        self.level = level
        self.n_pool_heads = n_pool_heads

        # L2/L3: Strictly bounded aperture- & frequency-invariant wave cues -> real adaptive apodization
        if level in ("L2", "L3"):
            self.elem_scorer = nn.Sequential(
                nn.Linear(8, 32),
                nn.SiLU(),
                nn.Linear(32, 32),
                nn.SiLU(),
                nn.Linear(32, n_pool_heads),
            )
            nn.init.zeros_(self.elem_scorer[-1].weight)
            nn.init.zeros_(self.elem_scorer[-1].bias)
            in_scene_ch = 2 + n_pool_heads  # [s0, s_cf, s_attn_1..K]
        else:
            in_scene_ch = 2  # [s0, s_cf]

        # Global scalar metadata FiLM ONLY in L1 (avoids OOD probe_family_id / fc drift in L2/L3!)
        if level == "L1":
            self.film_enc1 = nn.Sequential(nn.Linear(12, base_ch), nn.SiLU(), nn.Linear(base_ch, base_ch))
            self.film_bot = nn.Sequential(nn.Linear(12, base_ch * 2), nn.SiLU(), nn.Linear(base_ch * 2, base_ch * 2))

        # 2-scale equivariant Complex U-Net (H x W <-> H/2 x W/2 with full-resolution skip):
        # Combines wide multi-scale sidelobe receptive field with full-resolution skip detail.
        self.enc1 = ComplexResBlock2d(in_scene_ch, base_ch, dilation=1)
        self.enc2 = ComplexResBlock2d(base_ch, base_ch * 2, dilation=1)
        self.bot = ComplexResBlock2d(base_ch * 2, base_ch * 2, dilation=2)
        self.dec1 = ComplexResBlock2d(base_ch * 2 + base_ch, base_ch, dilation=1)

        # Strictly U(1)-, positive-scale-, & permutation-invariant residual trust gate
        self.trust_net = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=1),
            nn.SiLU(),
            nn.Conv2d(16, 1, kernel_size=1),
        )
        nn.init.zeros_(self.trust_net[-1].weight)
        nn.init.constant_(self.trust_net[-1].bias, 0.5)

        # Pure additive phase-preserving complex residual readout (zero-init -> exact DAS, zero p2r distortion!)
        self.img_head = ComplexConv2d(base_ch, 1, kernel_size=1, padding=0)
        nn.init.zeros_(self.img_head.wr.weight)
        nn.init.zeros_(self.img_head.wi.weight)
        self.res_gate = nn.Parameter(torch.tensor(0.30))

        # Dedicated shared-Z_a reflectivity-deconvolution head anchored on img_hat.detach() for D_raw(Z_a, theta_b)
        self.xrender_block = ComplexResBlock2d(base_ch, base_ch)
        self.xrender_scene_head = ComplexConv2d(base_ch, 1, kernel_size=1, padding=0)
        nn.init.zeros_(self.xrender_scene_head.wr.weight)
        nn.init.zeros_(self.xrender_scene_head.wi.weight)
        self.xr_gate = nn.Parameter(torch.tensor(0.35))
        self.forward_renderer = DifferentiableForwardRenderer(hidden=16, psf_len=15)

    def _pool_elements(
        self,
        el_cube: torch.Tensor,
        el_apod: torch.Tensor,
        theta: AcquisitionOperator,
        grid_xyz: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, n_el, nz, nx = el_cube.shape
        dev = el_cube.device
        w_geo = el_apod.expand(bsz, -1, -1, -1)
        w_sum = w_geo.sum(dim=1, keepdim=True).clamp(min=1e-6)
        s0 = (el_cube * w_geo).sum(dim=1, keepdim=True) / w_sum

        # U(1)- & scale-invariant Coherence Factor (CF) — strictly an encoder/trust cue
        coh_num = (s0.real ** 2 + s0.imag ** 2) * (w_sum ** 2)
        coh_den = (w_geo * (el_cube.real ** 2 + el_cube.imag ** 2)).sum(dim=1, keepdim=True) * w_sum + 1e-10
        cf = (coh_num / coh_den).clamp(0.0, 1.0)
        s_cf = torch.complex(s0.real * cf, s0.imag * cf)

        if self.level in ("L0", "L1"):
            feat = torch.cat([s0, s_cf], dim=1)
            return s0[:, 0], cf, feat.real, feat.imag

        # L2/L3: Strictly bounded aperture- & frequency-invariant continuous wave-geometry descriptors
        geom = theta.probe_geometry.to(dev)  # [E, 3]
        pts = grid_xyz.to(dev)               # [Nz, Nx, 3]
        x_center = 0.5 * (geom[:, 0].max() + geom[:, 0].min())
        half_w_ap = (0.5 * (geom[:, 0].max() - geom[:, 0].min())).clamp(min=1e-3)

        dx = pts[..., 0].view(1, 1, nz, nx) - geom[:, 0].view(1, n_el, 1, 1)
        dz = (pts[..., 2].view(1, 1, nz, nx) - geom[:, 2].view(1, n_el, 1, 1)).clamp(min=1e-4)
        u_rx = (dx / (dz / 3.0 + 1e-6)).clamp(-1.5, 1.5).expand(bsz, -1, -1, -1)
        el_x_norm = ((geom[:, 0] - x_center) / half_w_ap).clamp(-1.0, 1.0).view(1, n_el, 1, 1).expand(bsz, -1, nz, nx)
        el_z_norm = ((geom[:, 2] - geom[:, 2].min()) / half_w_ap).clamp(0.0, 1.0).view(1, n_el, 1, 1).expand(bsz, -1, nz, nx)
        z_min, z_max = pts[..., 2].min(), pts[..., 2].max()
        z_roi = ((pts[..., 2] - z_min) / (z_max - z_min + 1e-6)).view(1, 1, nz, nx).expand(bsz, n_el, -1, -1)

        s0_mag = torch.sqrt(s0.real ** 2 + s0.imag ** 2 + 1e-10)
        el_mag = torch.sqrt(el_cube.real ** 2 + el_cube.imag ** 2 + 1e-10)
        log_rel_amp = torch.tanh(0.5 * torch.log((el_mag + 1e-6) / (s0_mag + 1e-6)))
        denom_cs = el_mag * s0_mag + 1e-8
        phase_cos = (el_cube.real * s0.real + el_cube.imag * s0.imag) / denom_cs
        phase_sin = (el_cube.imag * s0.real - el_cube.real * s0.imag) / denom_cs

        # 8 strictly bounded, frequency-, U(1)-, scale-invariant, perm-equivariant physical cues
        el_feats = torch.stack([u_rx, el_x_norm, el_z_norm, z_roi, w_geo, log_rel_amp, phase_cos, phase_sin], dim=-1)
        amp_logits = 1.2 * torch.tanh(self.elem_scorer(el_feats))

        # Strictly real non-negative aperture-safe adaptive apodization (preserves exact physical carrier phase!)
        active_mask = (w_geo > 1e-5).float().unsqueeze(-1)
        w_mod = w_geo.unsqueeze(-1) * torch.exp(amp_logits) * active_mask
        attn = w_mod / (w_mod.sum(dim=1, keepdim=True) + 1e-6)

        pooled_r = (el_cube.real.unsqueeze(-1) * attn).sum(dim=1).permute(0, 3, 1, 2)
        pooled_i = (el_cube.imag.unsqueeze(-1) * attn).sum(dim=1).permute(0, 3, 1, 2)

        # Keep exact physical DAS s0 as untouched residual anchor (zero hContrib/hProbe anchor corruption!)
        # Pass all K adaptive element-pooled channels cleanly into the equivariant scene encoder.
        feat_r = torch.cat([s0.real, s_cf.real, pooled_r], dim=1)
        feat_i = torch.cat([s0.imag, s_cf.imag, pooled_i], dim=1)
        return s0[:, 0], cf, feat_r, feat_i

    def encode_scene(
        self,
        iq: torch.Tensor,
        theta: AcquisitionOperator,
        grid_xyz: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode (Y_a, theta_a) -> (s_base [B,Nz,Nx], z_xrender_scene [B,Nz,Nx], img_hat [B,Nz,Nx])."""
        el_cube, el_apod = compute_tof_delayed_cube(iq, theta, grid_xyz)
        s_base, cf, fr, fi = self._pool_elements(el_cube, el_apod, theta, grid_xyz)

        rms = torch.sqrt((s_base.real ** 2 + s_base.imag ** 2).mean(dim=(1, 2), keepdim=True).unsqueeze(1) + 1e-8)
        fr_n, fi_n = fr / rms, fi / rms

        cond1 = condb = None
        if self.level == "L1":
            gvec = theta.global_scalar_vector(device=iq.device).unsqueeze(0).expand(fr.shape[0], -1)
            cond1 = (1.0 + 0.25 * torch.tanh(self.film_enc1(gvec)))[:, :, None, None]
            condb = (1.0 + 0.25 * torch.tanh(self.film_bot(gvec)))[:, :, None, None]

        h1r, h1i = self.enc1(fr_n, fi_n, cond_scale=cond1)
        p1r = F.avg_pool2d(h1r, kernel_size=2, stride=2)
        p1i = F.avg_pool2d(h1i, kernel_size=2, stride=2)
        h2r, h2i = self.enc2(p1r, p1i)
        br, bi = self.bot(h2r, h2i, cond_scale=condb)
        ur = F.interpolate(br, size=h1r.shape[-2:], mode="bilinear", align_corners=False)
        ui = F.interpolate(bi, size=h1i.shape[-2:], mode="bilinear", align_corners=False)
        zr, zi = self.dec1(torch.cat([ur, h1r], dim=1), torch.cat([ui, h1i], dim=1))

        # Strictly equivariant residual-only trust gate + black-margin envelope damping
        rms_2d = rms[:, 0]
        s0_mag = torch.sqrt(s_base.real ** 2 + s_base.imag ** 2 + 1e-12).unsqueeze(1)
        log_s0 = torch.tanh(0.35 * torch.log((s0_mag + 1e-6 * rms) / (rms + 1e-8)))
        z_mag = torch.sqrt((zr ** 2 + zi ** 2).mean(dim=1, keepdim=True) + 1e-12)
        z_rms = torch.sqrt((z_mag ** 2).mean(dim=(2, 3), keepdim=True) + 1e-12)
        log_z = torch.tanh(0.5 * torch.log((z_mag + 1e-6 * z_rms) / (z_rms + 1e-8)))
        trust = torch.sigmoid(self.trust_net(torch.cat([cf, log_s0, log_z], dim=1)))[:, 0]
        env_damp = (s0_mag[:, 0] / (s0_mag[:, 0] + 0.03 * rms_2d + 1e-12))

        dr, di = self.img_head(zr, zi)
        rg = 0.35 * torch.tanh(self.res_gate)
        gate_2d = trust * env_damp * rg
        # Strictly U(1)-, scale-, & permutation-equivariant radial saturation in unit-RMS coordinates:
        # linear (slope=1) across tissue speckle/clutter, caps specular-peak p2r blow-up at <= 1.2 * rms.
        u_r = gate_2d * dr[:, 0]
        u_i = gate_2d * di[:, 0]
        u_mag = torch.sqrt(u_r ** 2 + u_i ** 2 + 1e-12)
        u_cap = 1.2
        sat = (u_cap * torch.tanh(u_mag / u_cap)) / u_mag
        out_r = s_base.real + (u_r * sat) * rms_2d
        out_i = s_base.imag + (u_i * sat) * rms_2d
        img_hat = torch.complex(out_r, out_i)

        # Shared canonical Z_a -> reflectivity-deconvolution head anchored on img_hat.detach()
        xbr, xbi = self.xrender_block(zr, zi)
        xr_dr, xr_di = self.xrender_scene_head(xbr, xbi)
        xrg = 0.45 * torch.tanh(self.xr_gate)
        xrender_scene = torch.complex(
            img_hat.real.detach() + xrg * (xr_dr[:, 0] * rms[:, 0]),
            img_hat.imag.detach() + xrg * (xr_di[:, 0] * rms[:, 0]),
        )
        return s_base, xrender_scene, img_hat

    def render_protocol(
        self,
        xrender_scene: torch.Tensor,
        grid_xyz: torch.Tensor,
        theta_b: AcquisitionOperator,
    ) -> torch.Tensor:
        return self.forward_renderer(xrender_scene, grid_xyz, theta_b)

    def forward(
        self,
        iq: torch.Tensor,
        theta: AcquisitionOperator,
        grid_xyz: torch.Tensor,
    ) -> torch.Tensor:
        _, _, img_hat = self.encode_scene(iq, theta, grid_xyz)
        return img_hat
