#!/usr/bin/env python3
"""Item #2 Strengthened Cross-Protocol Representation Consistency Benchmark (Zero Retraining).

Evaluates hard-negative cross-protocol retrieval beyond small random galleries where C1_DAS saturates via coarse
coordinate alignment alone. Evaluates locked 5-seed checkpoints across TWO tracks:

  Track A (Large-Scale Independent Gallery, N=256 scenes, seeds 9000..9255):
    - 5.3x larger negative pool across linear_pw5, curved_dw, and unseen phased_fi.
    - Controls: C1_DAS, Random-Init AOERL-L3 (same ToF coordinate front-end, untrained weights),
      WrongPerm (element-permuted theta), WrongProbe (mismatched probe-family theta),
      AOERL-L0..L3 canonical reflectivity field R_tilde, and AOERL-L3 intermediate Z_res.

  Track B (Hard-Negative Near-Duplicate Twin Gallery, K=48 base scenes x 8 twins = 384 scenes):
    - All 8 twins in each group share IDENTICAL background speckle (160 scatterers), IDENTICAL
      anechoic cyst (center & radius), and IDENTICAL 2 primary bright anchors (amp=2.2).
    - Twins differ ONLY in the fine local placement (radius 1.4-2.4 mm around a shared local
      anchor, 45-deg angular separation) of a moderate secondary scatterer (amp=1.5) — right at
      the probe-dependent sidelobe / grating-lobe confusion scale.
    - Evaluates both Within-Group Hard-Twin Retrieval (1-vs-7, K=48 independent groups) and
      Full 384-Scene Hard-Gallery Retrieval (1-vs-383), plus hard-negative cosine gap & L2 ratio.

Exports:
  - analysis/stage2/p0_latent_v2.json
  - analysis/stage2/p0_latent_v2_summary.csv
"""
from __future__ import annotations

import argparse
import csv
import gc
import io
import json
import math
import os
import sys
import tarfile
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.baselines.sota_2025_2026 import compute_tof_delayed_cube
from src.eval.metrics import paired_bootstrap_ci_and_wilcoxon
from src.models.aoerl_v2 import AOERLv2
from src.physics.differentiable_us import (
    PairedOperatorSimulator,
    make_canonical_grid,
    make_probe_operator,
)

TAR_PATH = os.environ.get("AOERL_LOCKED_TAR", os.path.join(PROJECT_ROOT, "checkpoints", "aoerl_locked_5seed_25ckpts.tar.gz"))
OUT_DIR = os.path.join(PROJECT_ROOT, "results", "stage2")
SEEDS = [42, 123, 2025, 2026, 3407]
PROTOS = ["linear_pw5", "curved_dw", "phased_fi"]
PAIRS = [
    ("linear_pw5", "curved_dw"),
    ("linear_pw5", "phased_fi"),
    ("curved_dw", "phased_fi"),
]


def load_ckpt_from_tar(tar: tarfile.TarFile, name: str, level: str, device: torch.device) -> AOERLv2:
    member = tar.getmember(name)
    raw = tar.extractfile(member).read()
    ckpt = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        state = ckpt["state_dict"]
    elif isinstance(ckpt, dict) and "model_state" in ckpt:
        state = ckpt["model_state"]
    else:
        state = ckpt
    model = AOERLv2(level=level, base_ch=32, n_pool_heads=4)
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()
    del raw, ckpt, state
    return model


def make_random_init_model(seed: int, device: torch.device) -> AOERLv2:
    """Randomly initialized AOERL-L3 with non-zero residual/xrender gates so untrained weights actively perturb s0."""
    torch.manual_seed(seed + 77777)
    model = AOERLv2(level="L3", base_ch=32, n_pool_heads=4)
    with torch.no_grad():
        # Match typical trained gate magnitudes (~0.25) so random U-Net features actually contribute
        model.res_gate.fill_(0.5)
        model.xr_gate.fill_(0.5)
    model.to(device)
    model.eval()
    return model


@torch.no_grad()
def forward_from_cube_batch(
    model: AOERLv2,
    el_cube: torch.Tensor,
    el_apod: torch.Tensor,
    theta,
    grid_xyz: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Batched single-pass extraction of (Z_res [B,32,Nz,Nx], R_tilde [B,Nz,Nx])."""
    bsz = el_cube.shape[0]
    el_apod_b = el_apod.expand(bsz, -1, -1, -1)
    s_base, cf, fr, fi = model._pool_elements(el_cube, el_apod_b, theta, grid_xyz)

    rms = torch.sqrt((s_base.real ** 2 + s_base.imag ** 2).mean(dim=(1, 2), keepdim=True).unsqueeze(1) + 1e-8)
    fr_n, fi_n = fr / rms, fi / rms

    cond1 = condb = None
    if model.level == "L1":
        gvec = theta.global_scalar_vector(device=el_cube.device).unsqueeze(0).expand(bsz, -1)
        cond1 = (1.0 + 0.25 * torch.tanh(model.film_enc1(gvec)))[:, :, None, None]
        condb = (1.0 + 0.25 * torch.tanh(model.film_bot(gvec)))[:, :, None, None]

    h1r, h1i = model.enc1(fr_n, fi_n, cond_scale=cond1)
    p1r = F.avg_pool2d(h1r, kernel_size=2, stride=2)
    p1i = F.avg_pool2d(h1i, kernel_size=2, stride=2)
    h2r, h2i = model.enc2(p1r, p1i)
    br, bi = model.bot(h2r, h2i, cond_scale=condb)
    ur = F.interpolate(br, size=h1r.shape[-2:], mode="bilinear", align_corners=False)
    ui = F.interpolate(bi, size=h1i.shape[-2:], mode="bilinear", align_corners=False)
    zr, zi = model.dec1(torch.cat([ur, h1r], dim=1), torch.cat([ui, h1i], dim=1))

    rms_2d = rms[:, 0]
    s0_mag = torch.sqrt(s_base.real ** 2 + s_base.imag ** 2 + 1e-12).unsqueeze(1)
    log_s0 = torch.tanh(0.35 * torch.log((s0_mag + 1e-6 * rms) / (rms + 1e-8)))
    z_mag = torch.sqrt((zr ** 2 + zi ** 2).mean(dim=1, keepdim=True) + 1e-12)
    z_rms = torch.sqrt((z_mag ** 2).mean(dim=(2, 3), keepdim=True) + 1e-12)
    log_z = torch.tanh(0.5 * torch.log((z_mag + 1e-6 * z_rms) / (z_rms + 1e-8)))
    trust = torch.sigmoid(model.trust_net(torch.cat([cf, log_s0, log_z], dim=1)))[:, 0]
    env_damp = s0_mag[:, 0] / (s0_mag[:, 0] + 0.03 * rms_2d + 1e-12)

    dr, di = model.img_head(zr, zi)
    rg = 0.35 * torch.tanh(model.res_gate)
    gate_2d = trust * env_damp * rg
    u_r = gate_2d * dr[:, 0]
    u_i = gate_2d * di[:, 0]
    u_mag = torch.sqrt(u_r ** 2 + u_i ** 2 + 1e-12)
    u_cap = 1.2
    sat = (u_cap * torch.tanh(u_mag / u_cap)) / u_mag
    img_hat = torch.complex(s_base.real + (u_r * sat) * rms_2d, s_base.imag + (u_i * sat) * rms_2d)

    xbr, xbi = model.xrender_block(zr, zi)
    xr_dr, xr_di = model.xrender_scene_head(xbr, xbi)
    xrg = 0.45 * torch.tanh(model.xr_gate)
    xr_scene = img_hat + torch.complex(xrg * xr_dr[:, 0] * rms_2d, xrg * xr_di[:, 0] * rms_2d)
    z_complex = torch.complex(zr, zi)
    return z_complex, xr_scene


def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)
    K = Xc @ Xc.T
    L = Yc @ Yc.T
    hsic_xy = float(np.sum(K * L))
    hsic_xx = float(np.sum(K * K))
    hsic_yy = float(np.sum(L * L))
    return hsic_xy / (np.sqrt(hsic_xx * hsic_yy) + 1e-12)


def normalize_log_mag(mag: np.ndarray) -> np.ndarray:
    """Apply scale-invariant log-RMS compression and flatten per sample."""
    # mag: [N, ...]
    rms = np.sqrt(np.mean(mag ** 2, axis=tuple(range(1, mag.ndim)), keepdims=True) + 1e-8)
    out = np.log1p(mag / rms)
    return out.reshape(mag.shape[0], -1).astype(np.float32)


def compute_standard_metrics(A: np.ndarray, B: np.ndarray) -> dict:
    n = A.shape[0]
    Ac = A - A.mean(axis=1, keepdims=True)
    Bc = B - B.mean(axis=1, keepdims=True)
    An = Ac / (np.linalg.norm(Ac, axis=1, keepdims=True) + 1e-12)
    Bn = Bc / (np.linalg.norm(Bc, axis=1, keepdims=True) + 1e-12)

    sim = An @ Bn.T  # [N, N]
    diag = np.diag(sim)
    mask_off = ~np.eye(n, dtype=bool)
    off = sim[mask_off]

    # Bidirectional exact ranks (vectorized)
    # Row ranks (A -> B): count strictly greater + 1
    row_ranks = np.sum(sim > diag[:, None], axis=1) + 1
    col_ranks = np.sum(sim > diag[None, :], axis=0) + 1
    all_ranks = np.concatenate([row_ranks, col_ranks]).astype(np.float64)
    per_scene_top1 = 0.5 * ((row_ranks == 1).astype(np.float64) + (col_ranks == 1).astype(np.float64)) * 100.0
    per_scene_mrr = 0.5 * (1.0 / row_ranks + 1.0 / col_ranks)

    dist = np.sqrt(np.maximum(0.0, 2.0 - 2.0 * sim))
    d_same = np.diag(dist)
    d_diff_mean = float(np.mean(dist[mask_off]))
    per_scene_cos_gap = diag - (sim.sum(axis=1) - diag) / (n - 1)

    return {
        "cos_same": float(np.mean(diag)),
        "cos_diff": float(np.mean(off)),
        "cos_gap": float(np.mean(diag) - np.mean(off)),
        "cka": linear_cka(An, Bn),
        "top1": float(np.mean(all_ranks == 1.0) * 100.0),
        "top5": float(np.mean(all_ranks <= 5.0) * 100.0),
        "mrr": float(np.mean(1.0 / all_ranks)),
        "l2_ratio": float(np.mean(d_same)) / (d_diff_mean + 1e-12),
        "per_scene_cos_gap": per_scene_cos_gap.astype(np.float64),
        "per_scene_top1": per_scene_top1.astype(np.float64),
        "per_scene_mrr": per_scene_mrr.astype(np.float64),
    }


def compute_hard_twin_metrics(A: np.ndarray, B: np.ndarray, n_groups: int, n_twins: int) -> dict:
    """Evaluate BOTH within-group (1-vs-7 near-duplicate twins) and full-gallery (1-vs-383) retrieval."""
    n = A.shape[0]
    assert n == n_groups * n_twins
    Ac = A - A.mean(axis=1, keepdims=True)
    Bc = B - B.mean(axis=1, keepdims=True)
    An = Ac / (np.linalg.norm(Ac, axis=1, keepdims=True) + 1e-12)
    Bn = Bc / (np.linalg.norm(Bc, axis=1, keepdims=True) + 1e-12)

    sim = An @ Bn.T  # [N, N]
    diag = np.diag(sim)
    dist = np.sqrt(np.maximum(0.0, 2.0 - 2.0 * sim))

    # Full 384-scene gallery retrieval (1-vs-383)
    row_ranks_full = np.sum(sim > diag[:, None], axis=1) + 1
    col_ranks_full = np.sum(sim > diag[None, :], axis=0) + 1
    full_top1_per_group = []
    full_mrr_per_group = []

    # Within-group hard-twin retrieval (1-vs-7 near-duplicate twins)
    wg_top1_per_group = []
    wg_mrr_per_group = []
    wg_cos_gap_per_group = []
    wg_l2_ratio_per_group = []

    mask_wg = ~np.eye(n_twins, dtype=bool)
    for g in range(n_groups):
        s0 = g * n_twins
        s1 = s0 + n_twins
        sub = sim[s0:s1, s0:s1]
        d_sub = np.diag(sub)
        r_row = np.sum(sub > d_sub[:, None], axis=1) + 1
        r_col = np.sum(sub > d_sub[None, :], axis=0) + 1
        r_all = np.concatenate([r_row, r_col]).astype(np.float64)
        wg_top1_per_group.append(float(np.mean(r_all == 1.0) * 100.0))
        wg_mrr_per_group.append(float(np.mean(1.0 / r_all)))
        wg_cos_gap_per_group.append(float(np.mean(d_sub) - np.mean(sub[mask_wg])))

        dist_sub = dist[s0:s1, s0:s1]
        wg_l2_ratio_per_group.append(float(np.mean(np.diag(dist_sub))) / (float(np.mean(dist_sub[mask_wg])) + 1e-12))

        rf_all = np.concatenate([row_ranks_full[s0:s1], col_ranks_full[s0:s1]]).astype(np.float64)
        full_top1_per_group.append(float(np.mean(rf_all == 1.0) * 100.0))
        full_mrr_per_group.append(float(np.mean(1.0 / rf_all)))

    wg_top1_arr = np.array(wg_top1_per_group, dtype=np.float64)
    wg_mrr_arr = np.array(wg_mrr_per_group, dtype=np.float64)
    wg_gap_arr = np.array(wg_cos_gap_per_group, dtype=np.float64)
    wg_l2_arr = np.array(wg_l2_ratio_per_group, dtype=np.float64)
    full_top1_arr = np.array(full_top1_per_group, dtype=np.float64)
    full_mrr_arr = np.array(full_mrr_per_group, dtype=np.float64)

    return {
        "hard_wg_top1": float(wg_top1_arr.mean()),
        "hard_wg_mrr": float(wg_mrr_arr.mean()),
        "hard_wg_cos_gap": float(wg_gap_arr.mean()),
        "hard_wg_l2_ratio": float(wg_l2_arr.mean()),
        "hard_full384_top1": float(full_top1_arr.mean()),
        "hard_full384_mrr": float(full_mrr_arr.mean()),
        "per_group_wg_top1": wg_top1_arr,
        "per_group_wg_cos_gap": wg_gap_arr,
        "per_group_full_top1": full_top1_arr,
    }


def build_hard_twin_scenes(sim: PairedOperatorSimulator, n_groups: int = 48, n_twins: int = 8) -> List[Dict[str, torch.Tensor]]:
    """Construct K=48 groups x 8 near-duplicate hard-negative twin scenes (384 total).

    Every twin in group k shares IDENTICAL 160 background speckle scatterers, IDENTICAL anechoic
    cyst, and IDENTICAL 2 primary bright point scatterers (amp=2.2), differing ONLY in a single
    fine secondary scatterer (amp=1.5) placed on a tight 1.8 mm radius ring (45 deg steps) around
    a shared local coordinate — challenging probe-dependent sidelobe/grating-lobe confusion.
    """
    scenes: List[Dict[str, torch.Tensor]] = []
    for k in range(n_groups):
        base = sim.sample_scene(seed=12000 + k)
        # Base has 160 speckle + 3 points (total 163). Keep 160 speckle + first 2 bright points shared!
        pts_shared = base["scatterer_xyz"][:-1].clone()   # [162, 3]
        amp_shared = base["scatterer_amp"][:-1].clone()   # [162]
        # Shared local center for the fine-grained perturbed scatterer (inside clean ROI interior)
        g = torch.Generator(device="cpu").manual_seed(22000 + k)
        cx = float(torch.empty(1).uniform_(-0.0085, 0.0085, generator=g).item())
        cz = float(torch.empty(1).uniform_(0.013, 0.031, generator=g).item())
        radius_m = 0.0018  # 1.8 mm ring -> adjacent twins only 1.38 mm apart!
        base_theta = float(torch.empty(1).uniform_(0.0, 2.0 * math.pi, generator=g).item())

        for v in range(n_twins):
            ang = base_theta + 2.0 * math.pi * v / n_twins
            px = cx + radius_m * math.cos(ang)
            pz = cz + radius_m * math.sin(ang)
            fine_pt = torch.tensor([[px, 0.0, pz]], dtype=torch.float32)
            fine_amp = torch.tensor([1.5], dtype=torch.float32)
            scenes.append({
                "scatterer_xyz": torch.cat([pts_shared, fine_pt], dim=0),
                "scatterer_amp": torch.cat([amp_shared, fine_amp], dim=0),
                "cyst_center_r": base["cyst_center_r"].clone(),
            })
    return scenes


@torch.no_grad()
def precompute_cubes(
    sim: PairedOperatorSimulator,
    scenes: List[Dict[str, torch.Tensor]],
    op_map_cpu: Dict[str, object],
    op_map_dev: Dict[str, object],
    grid: torch.Tensor,
    device: torch.device,
    noise_base_seed: int,
    include_wrong_controls: bool = True,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], Dict[str, np.ndarray], Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """Precompute exact matched ToF cubes + wrong-perm / wrong-probe ToF cubes cleanly on GPU."""
    n = len(scenes)
    cubes: Dict[str, List[torch.Tensor]] = {p: [] for p in PROTOS}
    apods: Dict[str, torch.Tensor] = {}
    das_mags: Dict[str, List[np.ndarray]] = {p: [] for p in PROTOS}

    # Wrong-operator definitions (mismatched element permutation & mismatched probe family)
    wrong_perm_cubes: Dict[str, List[torch.Tensor]] = {p: [] for p in PROTOS}
    wrong_perm_apods: Dict[str, torch.Tensor] = {}
    wrong_probe_cubes: Dict[str, List[torch.Tensor]] = {p: [] for p in PROTOS}
    wrong_probe_map = {
        "linear_pw5": "curved_dw",
        "curved_dw": "phased_fi",
        "phased_fi": "linear_pw5",
    }
    perm_ops = {}
    for j, p in enumerate(PROTOS):
        gen = torch.Generator().manual_seed(5555 + j)
        perm = torch.randperm(op_map_cpu[p].n_elements, generator=gen)
        perm_ops[p] = op_map_cpu[p].permute_elements(perm).to(device)

    for i, sc in enumerate(scenes):
        for j, p in enumerate(PROTOS):
            y = sim.render_iq(sc, op_map_cpu[p], snr_db=28.0, noise_seed=(noise_base_seed + i) * 17 + j).to(device)
            el_cube, el_apod = compute_tof_delayed_cube(y, op_map_dev[p], grid)
            cubes[p].append(el_cube[0].cpu())
            if p not in apods:
                apods[p] = el_apod.cpu()
            w_sum = el_apod.sum(dim=1, keepdim=True).clamp(min=1e-6)
            s0 = (el_cube * el_apod).sum(dim=1, keepdim=True)[0, 0] / w_sum[0, 0]
            das_mags[p].append(s0.abs().cpu().numpy().astype(np.float32))

            if include_wrong_controls:
                # WrongPerm: feed unpermuted y with permuted receive-element operator perm_ops[p]
                el_wp, el_apod_wp = compute_tof_delayed_cube(y, perm_ops[p], grid)
                wrong_perm_cubes[p].append(el_wp[0].cpu())
                if p not in wrong_perm_apods:
                    wrong_perm_apods[p] = el_apod_wp.cpu()

                # WrongProbe: decode y using a mismatched probe family operator (matched shape via TX/E slice/pad)
                wp_name = wrong_probe_map[p]
                op_w = op_map_dev[wp_name]
                y_adj = y
                # Match M_w and E_w via nearest resize along TX/E dims if needed
                m_t, e_t = op_w.tx_origins.shape[0], op_w.n_elements
                if y_adj.shape[0] != m_t:
                    idx_m = torch.linspace(0, y_adj.shape[0] - 1, m_t, device=device).long()
                    y_adj = y_adj[idx_m]
                if y_adj.shape[1] != e_t:
                    idx_e = torch.linspace(0, y_adj.shape[1] - 1, e_t, device=device).long()
                    y_adj = y_adj[:, idx_e]
                el_wpr, _ = compute_tof_delayed_cube(y_adj, op_w, grid)
                wrong_probe_cubes[p].append(el_wpr[0].cpu())
            del y, el_cube, el_apod

    cubes_t = {p: torch.stack(cubes[p], dim=0) for p in PROTOS}  # [N, E, Nz, Nx]
    das_feats = {p: normalize_log_mag(np.stack(das_mags[p], axis=0)) for p in PROTOS}
    wp_t = {p: torch.stack(wrong_perm_cubes[p], dim=0) for p in PROTOS} if include_wrong_controls else {}
    wpr_t = {p: torch.stack(wrong_probe_cubes[p], dim=0) for p in PROTOS} if include_wrong_controls else {}
    return cubes_t, apods, das_feats, wp_t, wrong_perm_apods, wpr_t


@torch.no_grad()
def extract_model_features(
    model: AOERLv2,
    cubes_t: Dict[str, torch.Tensor],
    apods_dev: Dict[str, torch.Tensor],
    op_map_dev: Dict[str, object],
    grid: torch.Tensor,
    device: torch.device,
    batch_size: int = 32,
    extract_zres: bool = False,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    r_feats: Dict[str, np.ndarray] = {}
    z_feats: Dict[str, np.ndarray] = {}
    for p in PROTOS:
        n = cubes_t[p].shape[0]
        r_list = []
        z_list = []
        for s0 in range(0, n, batch_size):
            s1 = min(s0 + batch_size, n)
            cb = cubes_t[p][s0:s1].to(device)
            zc, xr_sc = forward_from_cube_batch(model, cb, apods_dev[p], op_map_dev[p], grid)
            r_list.append(xr_sc.abs().cpu().numpy().astype(np.float32))
            if extract_zres:
                zm = zc.abs().cpu().numpy().astype(np.float32)  # [B, 32, 64, 64]
                zm_pool = zm.reshape(zm.shape[0], 32, 16, 4, 16, 4).mean(axis=(3, 5))
                z_list.append(zm_pool)
            del cb, zc, xr_sc
        r_feats[p] = normalize_log_mag(np.concatenate(r_list, axis=0))
        if extract_zres:
            z_feats[p] = normalize_log_mag(np.concatenate(z_list, axis=0))
    return r_feats, z_feats


def aggregate_seed_dicts(per_seed_list: List[dict], scalar_keys: List[str], array_keys: List[str]) -> Tuple[dict, dict]:
    summary = {}
    for k in scalar_keys:
        vals = [d[k] for d in per_seed_list]
        summary[f"{k}_mean"] = round(float(np.mean(vals)), 4)
        summary[f"{k}_sd"] = round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4)
    seed_avg_arrays = {}
    for ak in array_keys:
        seed_avg_arrays[ak] = np.mean([d[ak] for d in per_seed_list], axis=0)
    return summary, seed_avg_arrays


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--n-standard", type=int, default=256)
    parser.add_argument("--n-hard-groups", type=int, default=48)
    parser.add_argument("--n-hard-twins", type=int, default=8)
    args = parser.parse_args()

    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device(args.device)
    grid = make_canonical_grid(x_lim=(-0.015, 0.015), z_lim=(0.008, 0.036), nx=64, nz=64, device=device)

    sim = PairedOperatorSimulator(n_speckle=160, n_points=3)
    op_map_cpu = {p: make_probe_operator(p) for p in PROTOS}
    op_map_dev = {p: v.to(device) for p, v in op_map_cpu.items()}
    wrong_probe_map = {"linear_pw5": "curved_dw", "curved_dw": "phased_fi", "phased_fi": "linear_pw5"}
    op_wprobe_dev = {p: op_map_dev[wrong_probe_map[p]] for p in PROTOS}
    perm_ops_dev = {}
    for j, p in enumerate(PROTOS):
        gen = torch.Generator().manual_seed(5555 + j)
        perm = torch.randperm(op_map_cpu[p].n_elements, generator=gen)
        perm_ops_dev[p] = op_map_cpu[p].permute_elements(perm).to(device)

    print(f"=== Track A: Standard Large Gallery (N={args.n_standard}) ===", flush=True)
    std_scenes = [sim.sample_scene(seed=9000 + i) for i in range(args.n_standard)]
    std_cubes, apods_cpu, std_das, std_wp_cubes, apods_wp_cpu, std_wpr_cubes = precompute_cubes(
        sim, std_scenes, op_map_cpu, op_map_dev, grid, device, noise_base_seed=9000, include_wrong_controls=True
    )
    apods_dev = {p: apods_cpu[p].to(device) for p in PROTOS}
    apods_wp_dev = {p: apods_wp_cpu[p].to(device) for p in PROTOS}
    apods_wprobe_dev = {p: apods_dev[wrong_probe_map[p]] for p in PROTOS}
    print(f"  Track A cubes ready ({time.time()-t0:.1f}s)", flush=True)

    print(f"=== Track B: Hard-Negative Twin Gallery (K={args.n_hard_groups} x {args.n_hard_twins} = {args.n_hard_groups * args.n_hard_twins}) ===", flush=True)
    hard_scenes = build_hard_twin_scenes(sim, n_groups=args.n_hard_groups, n_twins=args.n_hard_twins)
    hard_cubes, _, hard_das, hard_wp_cubes, _, hard_wpr_cubes = precompute_cubes(
        sim, hard_scenes, op_map_cpu, op_map_dev, grid, device, noise_base_seed=30000, include_wrong_controls=True
    )
    print(f"  Track B cubes ready ({time.time()-t0:.1f}s)", flush=True)

    std_scalars = ["cos_same", "cos_diff", "cos_gap", "cka", "top1", "top5", "mrr", "l2_ratio"]
    std_arrays = ["per_scene_cos_gap", "per_scene_top1", "per_scene_mrr"]
    hard_scalars = ["hard_wg_top1", "hard_wg_mrr", "hard_wg_cos_gap", "hard_wg_l2_ratio", "hard_full384_top1", "hard_full384_mrr"]
    hard_arrays = ["per_group_wg_top1", "per_group_wg_cos_gap", "per_group_full_top1"]

    results = {
        "n_standard": args.n_standard,
        "n_hard_groups": args.n_hard_groups,
        "n_hard_twins": args.n_hard_twins,
        "n_hard_total": args.n_hard_groups * args.n_hard_twins,
        "seeds": SEEDS,
        "track_a_standard": {},
        "track_b_hard_twins": {},
        "paired_tests": {"track_a_N256": {}, "track_b_K48": {}},
    }

    per_unit_a: Dict[str, Dict[str, dict]] = {}
    per_unit_b: Dict[str, Dict[str, dict]] = {}

    # 1. C1_DAS
    results["track_a_standard"]["C1_DAS"] = {}
    results["track_b_hard_twins"]["C1_DAS"] = {}
    per_unit_a["C1_DAS"] = {}
    per_unit_b["C1_DAS"] = {}
    for p1, p2 in PAIRS:
        pk = f"{p1}__vs__{p2}"
        ma = compute_standard_metrics(std_das[p1], std_das[p2])
        mb = compute_hard_twin_metrics(hard_das[p1], hard_das[p2], args.n_hard_groups, args.n_hard_twins)
        results["track_a_standard"]["C1_DAS"][pk], per_unit_a["C1_DAS"][pk] = aggregate_seed_dicts([ma], std_scalars, std_arrays)
        results["track_b_hard_twins"]["C1_DAS"][pk], per_unit_b["C1_DAS"][pk] = aggregate_seed_dicts([mb], hard_scalars, hard_arrays)

    # 2. Untrained Random-Init AOERL-L3 (5 random seeds)
    rand_a = {f"{p1}__vs__{p2}": [] for p1, p2 in PAIRS}
    rand_b = {f"{p1}__vs__{p2}": [] for p1, p2 in PAIRS}
    for sd in SEEDS:
        rmodel = make_random_init_model(sd, device)
        ra_f, _ = extract_model_features(rmodel, std_cubes, apods_dev, op_map_dev, grid, device)
        rb_f, _ = extract_model_features(rmodel, hard_cubes, apods_dev, op_map_dev, grid, device)
        for p1, p2 in PAIRS:
            pk = f"{p1}__vs__{p2}"
            rand_a[pk].append(compute_standard_metrics(ra_f[p1], ra_f[p2]))
            rand_b[pk].append(compute_hard_twin_metrics(rb_f[p1], rb_f[p2], args.n_hard_groups, args.n_hard_twins))
        del rmodel
    results["track_a_standard"]["RandInit_AOERL"] = {}
    results["track_b_hard_twins"]["RandInit_AOERL"] = {}
    per_unit_a["RandInit_AOERL"] = {}
    per_unit_b["RandInit_AOERL"] = {}
    for p1, p2 in PAIRS:
        pk = f"{p1}__vs__{p2}"
        results["track_a_standard"]["RandInit_AOERL"][pk], per_unit_a["RandInit_AOERL"][pk] = aggregate_seed_dicts(rand_a[pk], std_scalars, std_arrays)
        results["track_b_hard_twins"]["RandInit_AOERL"][pk], per_unit_b["RandInit_AOERL"][pk] = aggregate_seed_dicts(rand_b[pk], hard_scalars, hard_arrays)

    # 3. Locked 5-seed AOERL L0, L1, L2, L3 + L3_Zres + WrongPerm + WrongProbe
    with tarfile.open(TAR_PATH, "r:gz") as tar:
        for level in ["L0", "L1", "L2", "L3"]:
            mkey = f"AOERL_{level}"
            sd_a = {f"{p1}__vs__{p2}": [] for p1, p2 in PAIRS}
            sd_b = {f"{p1}__vs__{p2}": [] for p1, p2 in PAIRS}
            sd_z_a = {f"{p1}__vs__{p2}": [] for p1, p2 in PAIRS}
            sd_z_b = {f"{p1}__vs__{p2}": [] for p1, p2 in PAIRS}
            sd_wp_a = {f"{p1}__vs__{p2}": [] for p1, p2 in PAIRS}
            sd_wp_b = {f"{p1}__vs__{p2}": [] for p1, p2 in PAIRS}
            sd_wpr_a = {f"{p1}__vs__{p2}": [] for p1, p2 in PAIRS}
            sd_wpr_b = {f"{p1}__vs__{p2}": [] for p1, p2 in PAIRS}

            for sd in SEEDS:
                model = load_ckpt_from_tar(tar, f"{mkey}_seed{sd}.pt", level=level, device=device)
                is_l3 = (level == "L3")
                ra_f, za_f = extract_model_features(model, std_cubes, apods_dev, op_map_dev, grid, device, extract_zres=is_l3)
                rb_f, zb_f = extract_model_features(model, hard_cubes, apods_dev, op_map_dev, grid, device, extract_zres=is_l3)
                for p1, p2 in PAIRS:
                    pk = f"{p1}__vs__{p2}"
                    sd_a[pk].append(compute_standard_metrics(ra_f[p1], ra_f[p2]))
                    sd_b[pk].append(compute_hard_twin_metrics(rb_f[p1], rb_f[p2], args.n_hard_groups, args.n_hard_twins))
                    if is_l3:
                        sd_z_a[pk].append(compute_standard_metrics(za_f[p1], za_f[p2]))
                        sd_z_b[pk].append(compute_hard_twin_metrics(zb_f[p1], zb_f[p2], args.n_hard_groups, args.n_hard_twins))

                if is_l3:
                    # WrongPerm control: encode protocol 1 cleanly, encode protocol 2 with permuted elements (and vice versa symmetric? Wait: corrupt target/both? Corrupt BOTH with distinct wrong operators to test operator-conditioned invariance!)
                    wpa_f, _ = extract_model_features(model, std_wp_cubes, apods_wp_dev, perm_ops_dev, grid, device)
                    wpb_f, _ = extract_model_features(model, hard_wp_cubes, apods_wp_dev, perm_ops_dev, grid, device)
                    wpra_f, _ = extract_model_features(model, std_wpr_cubes, apods_wprobe_dev, op_wprobe_dev, grid, device)
                    wprb_f, _ = extract_model_features(model, hard_wpr_cubes, apods_wprobe_dev, op_wprobe_dev, grid, device)
                    for p1, p2 in PAIRS:
                        pk = f"{p1}__vs__{p2}"
                        # Query clean protocol p1 against wrong-operator-encoded protocol p2
                        sd_wp_a[pk].append(compute_standard_metrics(ra_f[p1], wpa_f[p2]))
                        sd_wp_b[pk].append(compute_hard_twin_metrics(rb_f[p1], wpb_f[p2], args.n_hard_groups, args.n_hard_twins))
                        sd_wpr_a[pk].append(compute_standard_metrics(ra_f[p1], wpra_f[p2]))
                        sd_wpr_b[pk].append(compute_hard_twin_metrics(rb_f[p1], wprb_f[p2], args.n_hard_groups, args.n_hard_twins))

                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            results["track_a_standard"][mkey] = {}
            results["track_b_hard_twins"][mkey] = {}
            per_unit_a[mkey] = {}
            per_unit_b[mkey] = {}
            for p1, p2 in PAIRS:
                pk = f"{p1}__vs__{p2}"
                results["track_a_standard"][mkey][pk], per_unit_a[mkey][pk] = aggregate_seed_dicts(sd_a[pk], std_scalars, std_arrays)
                results["track_b_hard_twins"][mkey][pk], per_unit_b[mkey][pk] = aggregate_seed_dicts(sd_b[pk], hard_scalars, hard_arrays)

            if level == "L3":
                for extra_name, da, db in [
                    ("AOERL_L3_Zres", sd_z_a, sd_z_b),
                    ("AOERL_L3_WrongPerm", sd_wp_a, sd_wp_b),
                    ("AOERL_L3_WrongProbe", sd_wpr_a, sd_wpr_b),
                ]:
                    results["track_a_standard"][extra_name] = {}
                    results["track_b_hard_twins"][extra_name] = {}
                    per_unit_a[extra_name] = {}
                    per_unit_b[extra_name] = {}
                    for p1, p2 in PAIRS:
                        pk = f"{p1}__vs__{p2}"
                        results["track_a_standard"][extra_name][pk], per_unit_a[extra_name][pk] = aggregate_seed_dicts(da[pk], std_scalars, std_arrays)
                        results["track_b_hard_twins"][extra_name][pk], per_unit_b[extra_name][pk] = aggregate_seed_dicts(db[pk], hard_scalars, hard_arrays)

    # Paired independent-unit statistical tests (Track A: N=256 scenes; Track B: K=48 groups)
    for cmp_name in ["C1_DAS", "RandInit_AOERL", "AOERL_L2", "AOERL_L3_WrongPerm", "AOERL_L3_WrongProbe"]:
        results["paired_tests"]["track_a_N256"][f"L3_vs_{cmp_name}"] = {}
        results["paired_tests"]["track_b_K48"][f"L3_vs_{cmp_name}"] = {}
        for p1, p2 in PAIRS:
            pk = f"{p1}__vs__{p2}"
            results["paired_tests"]["track_a_N256"][f"L3_vs_{cmp_name}"][pk] = {
                "cos_gap": paired_bootstrap_ci_and_wilcoxon(
                    per_unit_a["AOERL_L3"][pk]["per_scene_cos_gap"],
                    per_unit_a[cmp_name][pk]["per_scene_cos_gap"],
                    n_resamples=2000, seed=42,
                ),
                "top1": paired_bootstrap_ci_and_wilcoxon(
                    per_unit_a["AOERL_L3"][pk]["per_scene_top1"],
                    per_unit_a[cmp_name][pk]["per_scene_top1"],
                    n_resamples=2000, seed=42,
                ),
            }
            results["paired_tests"]["track_b_K48"][f"L3_vs_{cmp_name}"][pk] = {
                "hard_wg_top1": paired_bootstrap_ci_and_wilcoxon(
                    per_unit_b["AOERL_L3"][pk]["per_group_wg_top1"],
                    per_unit_b[cmp_name][pk]["per_group_wg_top1"],
                    n_resamples=2000, seed=42,
                ),
                "hard_full384_top1": paired_bootstrap_ci_and_wilcoxon(
                    per_unit_b["AOERL_L3"][pk]["per_group_full_top1"],
                    per_unit_b[cmp_name][pk]["per_group_full_top1"],
                    n_resamples=2000, seed=42,
                ),
                "hard_wg_cos_gap": paired_bootstrap_ci_and_wilcoxon(
                    per_unit_b["AOERL_L3"][pk]["per_group_wg_cos_gap"],
                    per_unit_b[cmp_name][pk]["per_group_wg_cos_gap"],
                    n_resamples=2000, seed=42,
                ),
            }

    # Print concise summary table
    order = [
        "C1_DAS", "RandInit_AOERL", "AOERL_L3_WrongPerm", "AOERL_L3_WrongProbe",
        "AOERL_L0", "AOERL_L1", "AOERL_L2", "AOERL_L3", "AOERL_L3_Zres",
    ]
    print("\n=== SUMMARY: TRACK A (N=256) & TRACK B (K=48x8=384 HARD TWINS) ===", flush=True)
    csv_rows = []
    for mk in order:
        for p1, p2 in PAIRS:
            pk = f"{p1}__vs__{p2}"
            a = results["track_a_standard"][mk][pk]
            b = results["track_b_hard_twins"][mk][pk]
            print(
                f"  {mk:20s} | {pk:25s} | N256: dcos={a['cos_gap_mean']:.3f} CKA={a['cka_mean']:.3f} Top1={a['top1_mean']:5.1f}% L2={a['l2_ratio_mean']:.3f} | "
                f"Hard384: WG-Top1={b['hard_wg_top1_mean']:5.1f}% Full-Top1={b['hard_full384_top1_mean']:5.1f}% WG-dcos={b['hard_wg_cos_gap_mean']:.3f}",
                flush=True,
            )
            csv_rows.append({"method": mk, "pair": pk, **{f"std_{k}": v for k, v in a.items()}, **{f"hard_{k}": v for k, v in b.items()}})

    with open(os.path.join(OUT_DIR, "p0_latent_v2.json"), "w") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(OUT_DIR, "p0_latent_v2_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    print(f"\nDONE eval_p0_latent_v2.py in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
