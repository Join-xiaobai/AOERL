"""Pure PyTorch differentiable ultrasound physics:
1. DifferentiableDAS: exact continuous-coordinate delay-and-sum for PW / DW / FI / FSA.
2. PairedOperatorSimulator: deterministic paired-operator acoustic-scene simulator generating
   exact cross-protocol pairs (Y_a, theta_a) <-> (Y_b, theta_b) + ground-truth cyst/point masks.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.operator_schema import AcquisitionOperator


def make_canonical_grid(
    x_lim: Tuple[float, float] = (-0.018, 0.018),
    z_lim: Tuple[float, float] = (0.005, 0.045),
    nx: int = 64,
    nz: int = 64,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Create canonical 2D spatial grid of shape [Nz, Nx, 3] in meters (x, y=0, z)."""
    xs = torch.linspace(x_lim[0], x_lim[1], nx, device=device)
    zs = torch.linspace(z_lim[0], z_lim[1], nz, device=device)
    zz, xx = torch.meshgrid(zs, xs, indexing="ij")
    yy = torch.zeros_like(xx)
    return torch.stack([xx, yy, zz], dim=-1)


def compute_two_way_travel_time(
    grid_xyz: torch.Tensor,
    theta: AcquisitionOperator,
    sound_speed: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute exact TX + RX acoustic travel times [M, E, P] (seconds) for P grid points.

    Args:
        grid_xyz: [P, 3] spatial points in meters.
        theta: AcquisitionOperator.
        sound_speed: optional differentiable scalar tensor overriding theta.sound_speed.

    Returns:
        tau: [M, E, P] total two-way travel time in seconds.
        rx_dist: [E, P] receive distance in meters.
    """
    dev = grid_xyz.device
    c = sound_speed if sound_speed is not None else torch.tensor(theta.sound_speed, dtype=torch.float32, device=dev)
    geom = theta.probe_geometry.to(dev)          # [E, 3]
    tx_angles = theta.tx_angles.to(dev)          # [M]
    tx_origins = theta.tx_origins.to(dev)        # [M, 3]
    focus_d = theta.focus_distances.to(dev)      # [M]

    # Receive path: distance from each pixel p to each element e -> [E, P]
    diff_rx = grid_xyz.unsqueeze(0) - geom.unsqueeze(1)  # [E, P, 3]
    rx_dist = torch.sqrt((diff_rx ** 2).sum(dim=-1) + 1e-12)  # [E, P]

    # Transmit path: [M, P]
    if theta.tx_type_id == 0:
        # Plane wave: d_tx = (x - x0)*sin(alpha) + (z - z0)*cos(alpha)
        sin_a = torch.sin(tx_angles).unsqueeze(1)  # [M, 1]
        cos_a = torch.cos(tx_angles).unsqueeze(1)  # [M, 1]
        dx = grid_xyz[:, 0].unsqueeze(0) - tx_origins[:, 0:1]
        dz = grid_xyz[:, 2].unsqueeze(0) - tx_origins[:, 2:3]
        tx_dist = dx * sin_a + dz * cos_a
        # Offset by minimum wavefront arrival across aperture if t0_delays align aperture
        x_min = geom[:, 0].min()
        x_max = geom[:, 0].max()
        x_ref = torch.where(tx_angles >= 0, x_min, x_max).unsqueeze(1)
        tx_dist = (grid_xyz[:, 0].unsqueeze(0) - x_ref) * sin_a + grid_xyz[:, 2].unsqueeze(0) * cos_a
    elif theta.tx_type_id in (1, 2):
        # Diverging wave (virtual source behind probe) or Focused wave (focus in front)
        vs = tx_origins.clone()
        # If focus_distances provided and tx_origins is zero, place virtual source along steering ray
        if torch.allclose(vs, torch.zeros_like(vs)) and torch.any(focus_d != 0):
            vs = torch.stack(
                [focus_d * torch.sin(tx_angles), torch.zeros_like(focus_d), focus_d * torch.cos(tx_angles)],
                dim=-1,
            )
        diff_tx = grid_xyz.unsqueeze(0) - vs.unsqueeze(1)  # [M, P, 3]
        dist_vs_p = torch.sqrt((diff_tx ** 2).sum(dim=-1) + 1e-12)
        if theta.tx_type_id == 1:
            # Diverging wave: virtual source at z < 0 -> subtract distance from vs to probe apex
            r0 = torch.sqrt((vs ** 2).sum(dim=-1) + 1e-12).unsqueeze(1)
            tx_dist = dist_vs_p - r0
        else:
            # Focused wave: signed distance relative to focal point
            r_focus = torch.sqrt((vs ** 2).sum(dim=-1) + 1e-12).unsqueeze(1)
            sign = torch.where(grid_xyz[:, 2].unsqueeze(0) >= vs[:, 2:3], 1.0, -1.0)
            tx_dist = r_focus + sign * dist_vs_p
    else:
        # FSA / STA: transmit originates directly from tx_origins (or element positions)
        origins = tx_origins
        if torch.allclose(origins, torch.zeros_like(origins)) and origins.shape[0] == geom.shape[0]:
            origins = geom
        diff_tx = grid_xyz.unsqueeze(0) - origins.unsqueeze(1)  # [M, P, 3]
        tx_dist = torch.sqrt((diff_tx ** 2).sum(dim=-1) + 1e-12)

    tau = (tx_dist.unsqueeze(1) + rx_dist.unsqueeze(0)) / c  # [M, E, P]
    return tau, rx_dist


class DifferentiableDAS(nn.Module):
    """Exact differentiable Delay-and-Sum beamformer for complex baseband IQ channel data.

    Fully differentiable w.r.t. channel IQ Y and physical parameters (sound_speed, geometry).
    """

    def __init__(self, f_number: float = 1.5, demodulate_phase: bool = True):
        super().__init__()
        self.f_number = f_number
        self.demodulate_phase = demodulate_phase

    def forward(
        self,
        iq: torch.Tensor,
        theta: AcquisitionOperator,
        grid_xyz: torch.Tensor,
        sound_speed: Optional[torch.Tensor] = None,
        return_delayed: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        """Beamform complex IQ tensor [B, M, E, T] onto grid_xyz [Nz, Nx, 3].

        Returns:
            bf_iq: complex tensor [B, Nz, Nx]
            (optional) delayed_iq: complex tensor [B, E, Nz, Nx] summed over transmits (for LOC)
        """
        if iq.ndim == 3:
            iq = iq.unsqueeze(0)
        bsz, n_tx, n_el, n_ax = iq.shape
        nz, nx, _ = grid_xyz.shape
        pts = grid_xyz.reshape(-1, 3)  # [P, 3]
        n_pts = pts.shape[0]
        dev = iq.device

        tau, _ = compute_two_way_travel_time(pts, theta, sound_speed=sound_speed)  # [M, E, P]
        sample_idx = (tau - theta.initial_time) * theta.sampling_frequency          # [M, E, P]
        valid = (sample_idx >= 0.0) & (sample_idx <= float(n_ax - 1))

        # Receive f-number aperture apodization [E, P]
        geom = theta.probe_geometry.to(dev)
        dx = torch.abs(pts[:, 0].unsqueeze(0) - geom[:, 0:1])
        dz = torch.clamp(pts[:, 2].unsqueeze(0) - geom[:, 2:3], min=1e-4)
        half_ap = dz / (2.0 * self.f_number)
        apod = torch.clamp(1.0 - (dx / (half_ap + 1e-6)) ** 2, min=0.0)  # smooth Hann-like [E, P]
        apod = apod.unsqueeze(0) * valid.float()                         # [M, E, P]

        # Differentiable linear interpolation along fast-time axis via grid_sample on real & imag
        norm_t = (2.0 * sample_idx / max(float(n_ax - 1), 1.0)) - 1.0    # [M, E, P]
        # Pack [B, M, E, T] -> [B*M*E, 2, 1, T]
        iq_ri = torch.stack([iq.real, iq.imag], dim=1)                   # [B, 2, M, E, T]
        iq_ri = iq_ri.permute(0, 2, 3, 1, 4).reshape(bsz * n_tx * n_el, 2, 1, n_ax)

        grid_t = norm_t.unsqueeze(0).expand(bsz, -1, -1, -1).reshape(bsz * n_tx * n_el, 1, n_pts, 1)
        grid_y = torch.zeros_like(grid_t)
        sample_grid = torch.cat([grid_t, grid_y], dim=-1)                # [B*M*E, 1, P, 2]

        sampled = F.grid_sample(
            iq_ri, sample_grid, mode="bilinear", padding_mode="zeros", align_corners=True
        )                                                                # [B*M*E, 2, 1, P]
        sampled = sampled.squeeze(2).reshape(bsz, n_tx, n_el, 2, n_pts)
        delayed = torch.complex(sampled[:, :, :, 0, :], sampled[:, :, :, 1, :])  # [B, M, E, P]

        # Baseband IQ phase rotation compensation exp(+j 2 pi fc tau)
        if self.demodulate_phase:
            phase = 2.0 * math.pi * theta.center_frequency * tau         # [M, E, P]
            rot = torch.complex(torch.cos(phase), torch.sin(phase)).unsqueeze(0)
            delayed = delayed * rot

        weighted = delayed * apod.unsqueeze(0)                           # [B, M, E, P]
        norm_w = apod.sum(dim=(0, 1)).clamp(min=1e-6)                    # [P]
        bf = weighted.sum(dim=(1, 2)) / norm_w.unsqueeze(0)              # [B, P]
        bf_img = bf.reshape(bsz, nz, nx)

        if return_delayed:
            el_sum = weighted.sum(dim=1).reshape(bsz, n_el, nz, nx)      # [B, E, Nz, Nx]
            return bf_img, el_sum
        return bf_img


def make_probe_operator(
    kind: str,
    device: Optional[torch.device] = None,
    sound_speed: float = 1540.0,
) -> AcquisitionOperator:
    """Construct canonical synthetic operators across heterogeneous probe families & transmit schemes."""
    if kind == "linear_pw5":
        n_el, n_tx, n_ax = 48, 5, 256
        x = torch.linspace(-0.015, 0.015, n_el, device=device)
        geom = torch.stack([x, torch.zeros_like(x), torch.zeros_like(x)], dim=-1)
        angles = torch.linspace(-0.22, 0.22, n_tx, device=device)
        return AcquisitionOperator(
            probe_geometry=geom,
            tx_origins=torch.zeros(n_tx, 3, device=device),
            tx_angles=angles,
            t0_delays=torch.zeros(n_tx, n_el, device=device),
            focus_distances=torch.zeros(n_tx, device=device),
            center_frequency=5.0e6,
            sampling_frequency=10.0e6,
            sound_speed=sound_speed,
            initial_time=0.0,
            tx_type_id=0,
            probe_family_id=0,
            n_ax=n_ax,
        )
    if kind == "linear_pw11_wide":
        n_el, n_tx, n_ax = 64, 11, 256
        x = torch.linspace(-0.018, 0.018, n_el, device=device)
        geom = torch.stack([x, torch.zeros_like(x), torch.zeros_like(x)], dim=-1)
        angles = torch.linspace(-0.28, 0.28, n_tx, device=device)
        return AcquisitionOperator(
            probe_geometry=geom,
            tx_origins=torch.zeros(n_tx, 3, device=device),
            tx_angles=angles,
            t0_delays=torch.zeros(n_tx, n_el, device=device),
            focus_distances=torch.zeros(n_tx, device=device),
            center_frequency=5.2e6,
            sampling_frequency=10.4e6,
            sound_speed=sound_speed,
            initial_time=0.0,
            tx_type_id=0,
            probe_family_id=0,
            n_ax=n_ax,
        )
    if kind == "linear_fsa":
        n_el, n_tx, n_ax = 32, 8, 256
        x = torch.linspace(-0.015, 0.015, n_el, device=device)
        geom = torch.stack([x, torch.zeros_like(x), torch.zeros_like(x)], dim=-1)
        tx_idx = torch.linspace(0, n_el - 1, n_tx, device=device).long()
        return AcquisitionOperator(
            probe_geometry=geom,
            tx_origins=geom[tx_idx],
            tx_angles=torch.zeros(n_tx, device=device),
            t0_delays=torch.zeros(n_tx, n_el, device=device),
            focus_distances=torch.zeros(n_tx, device=device),
            center_frequency=4.5e6,
            sampling_frequency=9.0e6,
            sound_speed=sound_speed,
            initial_time=0.0,
            tx_type_id=3,
            probe_family_id=0,
            n_ax=n_ax,
        )
    if kind == "curved_dw":
        n_el, n_tx, n_ax = 48, 7, 256
        radius = 0.045
        phi = torch.linspace(-0.32, 0.32, n_el, device=device)
        geom = torch.stack([radius * torch.sin(phi), torch.zeros_like(phi), radius * (torch.cos(phi) - 1.0)], dim=-1)
        angles = torch.linspace(-0.25, 0.25, n_tx, device=device)
        vs = torch.stack([0.008 * torch.sin(angles), torch.zeros_like(angles), torch.full_like(angles, -0.020)], dim=-1)
        return AcquisitionOperator(
            probe_geometry=geom,
            tx_origins=vs,
            tx_angles=angles,
            t0_delays=torch.zeros(n_tx, n_el, device=device),
            focus_distances=torch.full((n_tx,), -0.020, device=device),
            center_frequency=3.5e6,
            sampling_frequency=8.0e6,
            sound_speed=sound_speed,
            initial_time=0.0,
            tx_type_id=1,
            probe_family_id=1,
            n_ax=n_ax,
        )
    if kind == "phased_fi":
        n_el, n_tx, n_ax = 40, 9, 256
        x = torch.linspace(-0.010, 0.010, n_el, device=device)
        geom = torch.stack([x, torch.zeros_like(x), torch.zeros_like(x)], dim=-1)
        angles = torch.linspace(-0.30, 0.30, n_tx, device=device)
        focus_r = 0.028
        vs = torch.stack([focus_r * torch.sin(angles), torch.zeros_like(angles), focus_r * torch.cos(angles)], dim=-1)
        return AcquisitionOperator(
            probe_geometry=geom,
            tx_origins=vs,
            tx_angles=angles,
            t0_delays=torch.zeros(n_tx, n_el, device=device),
            focus_distances=torch.full((n_tx,), focus_r, device=device),
            center_frequency=3.2e6,
            sampling_frequency=8.0e6,
            sound_speed=sound_speed,
            initial_time=0.0,
            tx_type_id=2,
            probe_family_id=2,
            n_ax=n_ax,
        )
    raise ValueError(f"Unknown operator preset: {kind}")


class PairedOperatorSimulator:
    """Deterministic multi-scatterer simulator producing exact paired (Y_a, theta_a) <-> (Y_b, theta_b)."""

    def __init__(
        self,
        n_speckle: int = 180,
        n_points: int = 4,
        x_lim: Tuple[float, float] = (-0.014, 0.014),
        z_lim: Tuple[float, float] = (0.008, 0.036),
        pulse_cycles: float = 2.5,
    ):
        self.n_speckle = n_speckle
        self.n_points = n_points
        self.x_lim = x_lim
        self.z_lim = z_lim
        self.pulse_cycles = pulse_cycles

    def sample_scene(self, seed: int, device: Optional[torch.device] = None) -> Dict[str, torch.Tensor]:
        g = torch.Generator(device="cpu").manual_seed(seed)
        xs = torch.empty(self.n_speckle).uniform_(self.x_lim[0], self.x_lim[1], generator=g)
        zs = torch.empty(self.n_speckle).uniform_(self.z_lim[0], self.z_lim[1], generator=g)
        amps = torch.randn(self.n_speckle, generator=g) * 0.35

        # Add one anechoic cyst + one hyperechoic inclusion
        cyst_x = float(torch.empty(1).uniform_(-0.007, 0.007, generator=g).item())
        cyst_z = float(torch.empty(1).uniform_(0.015, 0.028, generator=g).item())
        cyst_r = float(torch.empty(1).uniform_(0.0030, 0.0045, generator=g).item())
        dist_c = torch.sqrt((xs - cyst_x) ** 2 + (zs - cyst_z) ** 2)
        amps = torch.where(dist_c < cyst_r, amps * 0.03, amps)

        # Add bright point scatterers
        px = torch.empty(self.n_points).uniform_(self.x_lim[0] * 0.8, self.x_lim[1] * 0.8, generator=g)
        pz = torch.empty(self.n_points).uniform_(self.z_lim[0] + 0.002, self.z_lim[1] - 0.002, generator=g)
        pamp = torch.full((self.n_points,), 2.2)

        all_x = torch.cat([xs, px])
        all_z = torch.cat([zs, pz])
        all_y = torch.zeros_like(all_x)
        all_a = torch.cat([amps, pamp])
        pts = torch.stack([all_x, all_y, all_z], dim=-1)

        return {
            "scatterer_xyz": pts.to(device),
            "scatterer_amp": all_a.to(device),
            "cyst_center_r": torch.tensor([cyst_x, cyst_z, cyst_r], dtype=torch.float32, device=device),
        }

    def render_iq(
        self,
        scene: Dict[str, torch.Tensor],
        theta: AcquisitionOperator,
        snr_db: Optional[float] = 28.0,
        noise_seed: Optional[int] = None,
    ) -> torch.Tensor:
        """Forward-render baseband complex IQ [M, E, T] for scene under operator theta."""
        pts = scene["scatterer_xyz"]
        amp = scene["scatterer_amp"]
        dev = pts.device

        tau, rx_dist = compute_two_way_travel_time(pts, theta)  # [M, E, S]
        t_axis = theta.initial_time + torch.arange(theta.n_ax, dtype=torch.float32, device=dev) / theta.sampling_frequency
        sigma_t = self.pulse_cycles / (2.355 * theta.center_frequency)

        # Vectorized Gaussian-envelope baseband echo synthesis: [M, E, T]
        # dt: [M, E, S, T] computed in chunks over S for low RAM
        n_tx, n_el, n_sc = tau.shape
        out_real = torch.zeros(n_tx, n_el, theta.n_ax, dtype=torch.float32, device=dev)
        out_imag = torch.zeros_like(out_real)
        att = (amp / torch.clamp(rx_dist, min=0.005)).unsqueeze(0)  # [1, E, S] -> broadcast with M

        chunk = 8
        for s0 in range(0, n_sc, chunk):
            s1 = min(s0 + chunk, n_sc)
            tau_c = tau[:, :, s0:s1].unsqueeze(-1)                  # [M, E, C, 1]
            dt = t_axis.view(1, 1, 1, -1) - tau_c                   # [M, E, C, T]
            env = torch.exp(-0.5 * (dt / sigma_t) ** 2)             # Gaussian baseband envelope
            phase = -2.0 * math.pi * theta.center_frequency * tau_c # Baseband carrier phase
            w = att[:, :, s0:s1].unsqueeze(-1) * env                # [M, E, C, T]
            out_real += (w * torch.cos(phase)).sum(dim=2)
            out_imag += (w * torch.sin(phase)).sum(dim=2)

        iq = torch.complex(out_real, out_imag)
        if snr_db is not None:
            sig_pow = (iq.abs() ** 2).mean().clamp(min=1e-12)
            noise_std = torch.sqrt(sig_pow / (10.0 ** (snr_db / 10.0)) / 2.0)
            g = torch.Generator(device="cpu").manual_seed(noise_seed or 0)
            nr = torch.randn(iq.shape, generator=g).to(dev) * noise_std
            ni = torch.randn(iq.shape, generator=g).to(dev) * noise_std
            iq = iq + torch.complex(nr, ni)

        rms = torch.sqrt((iq.abs() ** 2).mean() + 1e-8)
        return (iq / rms).to(torch.complex64)
