#!/usr/bin/env python3
"""P0-3 Real Hardware Paired Raw-IQ Cross-Protocol Counterfactual Validation (5 Locked Seeds, Zero Retraining).

Directly validates counterfactual raw channel IQ synthesis Y_hat_{a->b} = D_psi(E_phi(Y_a, theta_a), theta_b)
against REAL hardware target raw IQ Y_b on identical physical phantoms across two independent scanner platforms:
  - University of Oslo (Verasonics L7-4): TheGB phantom (CPWC <-> FI, DW <-> FI)
  - Johns Hopkins PULSE Lab (Alpinion L3-8): hyperechoic & hypoechoic phantoms (CPWC <-> FI)

Evaluates 8 directed real hardware pairs (4 forward CPWC/DW -> FI + 4 reverse FI -> CPWC/DW) across:
  1. AOERL-L3 (5 locked seeds, matched target operator theta_b)
  2. AOERL-L3-WrongPerm (element-permuted target operator pi*theta_b control)
  3. AOERL-L3-WrongTX (flipped/mismatched TX geometry target operator control)
  4. AOERL-L2 / AOERL-L1 / AOERL-L0 (5 locked seeds each, ablation ladder)
  5. DAS-AnalyticalFwd (untouched physical DAS s_0 splatted through analytical forward renderer)

Computes both raw-channel IQ metrics restricted strictly to the canonical ROI axial time window
(envelope Pearson r at lag=0 and global trigger-aligned lag in [-16,+16], complex coherence,
log-envelope PSNR, element arrival-profile correlation) and cycle-consistent re-beamformed
PSNR/coherence comparing DAS(Y_hat_{a->b}, theta_b) vs. DAS(Y_b, theta_b).

Supports either local Open-H-RF files (--open-h-rf-root) or automatic zero-disk HTTP-Range
frame-0 streaming directly from HuggingFace nvidia/Open-H-RF.
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import gc
import io
import json
import os
import sys
import tarfile
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.data.operator_schema import (
    AcquisitionOperator,
    _infer_probe_family,
    _infer_tx_type,
    rf_to_complex_iq,
)
from src.eval.metrics import complex_to_bmode_db, paired_bootstrap_ci_and_wilcoxon
from src.eval_streaming import FastHTTPRangeFile
from src.models.aoerl_v2 import AOERLv2
from src.physics.differentiable_us import DifferentiableDAS, make_canonical_grid
from src.run_phase1b_sota import bf_metrics

TAR_PATH = os.environ.get("AOERL_LOCKED_TAR", os.path.join(PROJECT_ROOT, "checkpoints", "aoerl_locked_5seed_25ckpts.tar.gz"))
OUT_DIR = os.path.join(PROJECT_ROOT, "results", "stage2")
FIG_DIR = os.path.join(PROJECT_ROOT, "fig")
SEEDS = [42, 123, 2025, 2026, 3407]

# 4 physical pairs -> 8 directed cross-protocol raw-IQ synthesis tasks
PAIRED_SPECS = [
    ("oslo_TheGB_CPWC2FI", "forward", "oslo/C_verasonics_phantom/L7_CPWC_TheGB.hdf5", "oslo/C_verasonics_phantom/L7_FI_TheGB.hdf5"),
    ("oslo_TheGB_DW2FI", "forward", "oslo/C_verasonics_phantom/L7_DW_TheGB.hdf5", "oslo/C_verasonics_phantom/L7_FI_TheGB.hdf5"),
    ("jhu_hyperechoic_CPWC2FI", "forward", "jhu-pulselab/alpinion_phantom/JHU_Alpinion_L3-8_CPWC_hyperechoic_scatterers.hdf5", "jhu-pulselab/alpinion_phantom/JHU_Alpinion_L3-8_FI_hyperechoic_scatterers.hdf5"),
    ("jhu_hypoechoic_CPWC2FI", "forward", "jhu-pulselab/alpinion_phantom/JHU_Alpinion_L3-8_CPWC_hypoechoic.hdf5", "jhu-pulselab/alpinion_phantom/JHU_Alpinion_L3-8_FI_hypoechoic.hdf5"),
    ("oslo_TheGB_FI2CPWC", "reverse", "oslo/C_verasonics_phantom/L7_FI_TheGB.hdf5", "oslo/C_verasonics_phantom/L7_CPWC_TheGB.hdf5"),
    ("oslo_TheGB_FI2DW", "reverse", "oslo/C_verasonics_phantom/L7_FI_TheGB.hdf5", "oslo/C_verasonics_phantom/L7_DW_TheGB.hdf5"),
    ("jhu_hyperechoic_FI2CPWC", "reverse", "jhu-pulselab/alpinion_phantom/JHU_Alpinion_L3-8_FI_hyperechoic_scatterers.hdf5", "jhu-pulselab/alpinion_phantom/JHU_Alpinion_L3-8_CPWC_hyperechoic_scatterers.hdf5"),
    ("jhu_hypoechoic_FI2CPWC", "reverse", "jhu-pulselab/alpinion_phantom/JHU_Alpinion_L3-8_FI_hypoechoic.hdf5", "jhu-pulselab/alpinion_phantom/JHU_Alpinion_L3-8_CPWC_hypoechoic.hdf5"),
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


def _load_single_h5_frame(
    hf,
    n_tx_keep: int,
    max_ax: int = 512,
    frame_idx: int = 0,
    range_file: Optional[FastHTTPRangeFile] = None,
) -> Tuple[torch.Tensor, AcquisitionOperator]:
    """Load one frame from an open h5py.File (local or HTTP-Range) into canonical (Y_iq [M,E,T], theta)."""
    root_grp = hf["tracks/track_0"] if ("tracks" in hf and "track_0" in hf["tracks"]) else hf
    ds = root_grp["data/raw_data"]
    scan = root_grp["scan"]
    probe = hf["probe"]

    n_tx_total = int(ds.shape[1])
    n_ax_total = int(ds.shape[2])
    n_el_total = int(ds.shape[3])

    fs = float(scan["sampling_frequency"][()]) if "sampling_frequency" in scan else 20e6
    fc = float(scan["center_frequency"][()]) if "center_frequency" in scan else 5e6
    c0 = float(scan["sound_speed"][()]) if "sound_speed" in scan else 1540.0
    t0 = float(np.asarray(scan["initial_times"][()]).reshape(-1)[0]) if "initial_times" in scan else 0.0

    idx = np.unique(np.linspace(0, n_tx_total - 1, min(n_tx_keep, n_tx_total), dtype=np.int64))
    ax_end = min(max_ax, n_ax_total)

    if range_file is not None and ds.chunks is not None:
        # Prefetch only the chunks intersecting frame_idx, idx, and :ax_end
        tx_set = set(idx.tolist())
        ranges = []
        dsid = ds.id
        for c_idx in range(dsid.get_num_chunks()):
            info = dsid.get_chunk_info(c_idx)
            off = info.chunk_offset
            if off[0] > frame_idx or off[0] + ds.chunks[0] <= frame_idx:
                continue
            if off[2] >= ax_end:
                continue
            tx_lo, tx_hi = off[1], off[1] + ds.chunks[1]
            if any(tx_lo <= t < tx_hi for t in tx_set):
                ranges.append((info.byte_offset, info.size))
        if ranges:
            range_file.prefetch_ranges(ranges, max_workers=8)

    raw = np.asarray(ds[frame_idx, idx.tolist(), :ax_end, ...])
    if raw.ndim == 3:
        raw = raw[..., None]

    geom = np.asarray(probe["probe_geometry"][:], dtype=np.float32)
    polar_all = np.asarray(scan["polar_angles"][:], dtype=np.float32).reshape(-1)[:n_tx_total] if "polar_angles" in scan else np.zeros((n_tx_total,), dtype=np.float32)
    t0_delays_all = np.asarray(scan["t0_delays"][:], dtype=np.float32)[:n_tx_total, :n_el_total] if "t0_delays" in scan else np.zeros((n_tx_total, n_el_total), dtype=np.float32)
    focus_all = np.asarray(scan["focus_distances"][:], dtype=np.float32).reshape(-1)[:n_tx_total] if "focus_distances" in scan else np.full((n_tx_total,), np.inf, dtype=np.float32)
    tx_origins_all = np.asarray(scan["tx_origins"][:], dtype=np.float32)[:n_tx_total, :3] if "tx_origins" in scan else np.zeros((n_tx_total, 3), dtype=np.float32)

    polar_angles = polar_all[idx]
    t0_delays = t0_delays_all[idx]
    focus_distances = focus_all[idx]
    tx_origins = tx_origins_all[idx]

    raw_t = np.transpose(raw, (0, 2, 1, 3))  # [M, E, T, C]
    if raw_t.shape[-1] == 2:
        iq = (raw_t[..., 0] + 1j * raw_t[..., 1]).astype(np.complex64)
    else:
        iq = rf_to_complex_iq(raw_t[..., 0], fs=fs, fc=fc, t0=t0, axis=-1)

    rms = float(np.sqrt(np.mean(np.abs(iq) ** 2)) + 1e-8)
    iq = iq / rms

    tx_type_id = _infer_tx_type(focus_distances, polar_angles, len(idx), n_el_total)
    probe_family_id = _infer_probe_family(geom)
    focus_clean = np.where(np.isfinite(focus_distances), focus_distances, 0.0).astype(np.float32)

    theta = AcquisitionOperator(
        probe_geometry=torch.from_numpy(geom.copy()),
        tx_origins=torch.from_numpy(tx_origins.copy()),
        tx_angles=torch.from_numpy(polar_angles.copy()),
        t0_delays=torch.from_numpy(t0_delays.copy()),
        focus_distances=torch.from_numpy(focus_clean),
        center_frequency=fc,
        sampling_frequency=fs,
        sound_speed=c0,
        initial_time=t0,
        tx_type_id=tx_type_id,
        probe_family_id=probe_family_id,
        n_ax=int(iq.shape[-1]),
        is_iq=True,
    )
    return torch.from_numpy(iq), theta


def load_open_h_rf_file(
    rel_path: str,
    n_tx_keep: int,
    open_h_rf_root: Optional[str],
    hf_endpoint: str,
    max_ax: int = 512,
) -> Tuple[torch.Tensor, AcquisitionOperator, str]:
    import hdf5plugin  # noqa: F401
    import h5py

    if open_h_rf_root:
        local_p = os.path.join(open_h_rf_root, rel_path)
        if os.path.exists(local_p):
            with h5py.File(local_p, "r") as hf:
                y, th = _load_single_h5_frame(hf, n_tx_keep=n_tx_keep, max_ax=max_ax)
            return y, th, f"local:{local_p}"

    url = f"{hf_endpoint.rstrip('/')}/datasets/nvidia/Open-H-RF/resolve/main/{rel_path}"
    rf = FastHTTPRangeFile(url)
    try:
        with h5py.File(rf, "r") as hf:
            y, th = _load_single_h5_frame(hf, n_tx_keep=n_tx_keep, max_ax=max_ax, range_file=rf)
        mb = rf.bytes_fetched / (1024.0 * 1024.0)
        return y, th, f"http-range:{mb:.2f}MB"
    finally:
        rf.close()


def roi_time_window_indices(theta: AcquisitionOperator, z_min_m: float = 0.008, z_max_m: float = 0.036) -> Tuple[int, int]:
    """Compute exact axial sample window [t_lo, t_hi) corresponding to the canonical ROI depth span [z_min, z_max]."""
    t_lo = int(np.floor((2.0 * z_min_m / theta.sound_speed - theta.initial_time) * theta.sampling_frequency))
    t_hi = int(np.ceil((2.0 * z_max_m / theta.sound_speed - theta.initial_time) * theta.sampling_frequency))
    t_lo = max(0, min(t_lo, theta.n_ax - 16))
    t_hi = max(t_lo + 16, min(t_hi, theta.n_ax))
    return t_lo, t_hi


def compute_real_raw_iq_metrics(
    y_pred: torch.Tensor,
    y_true: torch.Tensor,
    theta_b: AcquisitionOperator,
    max_lag: int = 16,
) -> dict:
    """Quantify direct raw-channel IQ consistency strictly within the canonical ROI axial time window.

    Reports both zero-lag (strict timing) and global-scalar trigger-aligned metrics (a single scalar
    delay shift delta_t in [-max_lag, +max_lag] shared across all M*E channels to account for
    scanner transmit-sequence trigger offsets between distinct CPWC and FI acquisitions).
    """
    yp = y_pred.detach().cpu().numpy()  # [M, E, T]
    yt = y_true.detach().cpu().numpy()  # [M, E, T]
    if yp.ndim == 4:
        yp = yp[0]
    if yt.ndim == 4:
        yt = yt[0]

    t_lo, t_hi = roi_time_window_indices(theta_b)
    # Trim edges by max_lag for clean lag-aligned comparisons
    c_lo = min(t_lo + max_lag, yt.shape[-1] - 16)
    c_hi = max(c_lo + 16, min(t_hi - max_lag, yt.shape[-1]))

    def _eval_pair(a: np.ndarray, b: np.ndarray) -> Tuple[float, float, float, float]:
        ea = np.abs(a)
        eb = np.abs(b)
        ea_f = ea.reshape(-1)
        eb_f = eb.reshape(-1)
        ea_c = ea_f - ea_f.mean()
        eb_c = eb_f - eb_f.mean()
        env_r = float(np.dot(ea_c, eb_c) / (np.linalg.norm(ea_c) * np.linalg.norm(eb_c) + 1e-12))

        # Global phase-invariant complex coherence
        coh = float(np.abs(np.vdot(a.reshape(-1), b.reshape(-1))) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))

        # Log-envelope PSNR (40 dB dynamic range)
        da = np.clip(20.0 * np.log10(ea / (ea.max() + 1e-12) + 1e-6), -40.0, 0.0)
        db = np.clip(20.0 * np.log10(eb / (eb.max() + 1e-12) + 1e-6), -40.0, 0.0)
        mse = float(np.mean((da - db) ** 2))
        log_psnr = float(20.0 * np.log10(40.0 / (np.sqrt(mse) + 1e-12)))

        # Per-element mean energy profile correlation across [M, E]
        pa = np.mean(ea, axis=-1).reshape(-1)
        pb = np.mean(eb, axis=-1).reshape(-1)
        pa_c = pa - pa.mean()
        pb_c = pb - pb.mean()
        prof_r = float(np.dot(pa_c, pb_c) / (np.linalg.norm(pa_c) * np.linalg.norm(pb_c) + 1e-12))
        return env_r, coh, log_psnr, prof_r

    # Zero-lag over full ROI window
    env_r0, coh0, psnr0, prof_r0 = _eval_pair(yp[..., t_lo:t_hi], yt[..., t_lo:t_hi])

    # Single global trigger-offset search across all M*E channels jointly
    best_lag = 0
    best_env_r = -2.0
    best_stats = (env_r0, coh0, psnr0, prof_r0)
    yt_core = yt[..., c_lo:c_hi]
    for lag in range(-max_lag, max_lag + 1):
        s_lo = c_lo + lag
        s_hi = c_hi + lag
        if s_lo < 0 or s_hi > yp.shape[-1]:
            continue
        er, co, lp, pr = _eval_pair(yp[..., s_lo:s_hi], yt_core)
        if er > best_env_r:
            best_env_r = er
            best_lag = lag
            best_stats = (er, co, lp, pr)

    return {
        "roi_t_lo": int(t_lo),
        "roi_t_hi": int(t_hi),
        "iq_env_corr_lag0": round(env_r0, 4),
        "iq_coh_lag0": round(coh0, 4),
        "iq_log_psnr_lag0_db": round(psnr0, 3),
        "iq_profile_corr": round(prof_r0, 4),
        "best_global_lag_samples": int(best_lag),
        "iq_env_corr_aligned": round(best_stats[0], 4),
        "iq_coh_aligned": round(best_stats[1], 4),
        "iq_log_psnr_aligned_db": round(best_stats[2], 3),
    }


def make_wrong_tx_operator(theta_b: AcquisitionOperator) -> AcquisitionOperator:
    """Create a physically mismatched target TX operator with identical tensor shape [M_b, E_b, T_b]."""
    m = theta_b.tx_origins.shape[0]
    rev = torch.arange(m - 1, -1, -1, device=theta_b.tx_origins.device)
    # Reverse TX sequence order + invert steering angles + shift origin laterally
    return dataclasses.replace(
        theta_b,
        tx_origins=theta_b.tx_origins[rev].clone(),
        tx_angles=-theta_b.tx_angles[rev].clone(),
        t0_delays=theta_b.t0_delays[rev].clone(),
        focus_distances=theta_b.focus_distances[rev].clone(),
    )


def plot_real_paired_raw_iq_figure(vis_cases: List[dict], agg_summary: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 8.2,
        "axes.titlesize": 8.6,
        "axes.labelsize": 8.0,
        "legend.fontsize": 7.0,
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.4,
    })

    n_rows = min(2, len(vis_cases))
    fig, axes = plt.subplots(n_rows, 5, figsize=(13.0, 3.1 * n_rows), gridspec_kw={"wspace": 0.28, "hspace": 0.38})
    if n_rows == 1:
        axes = axes[None, :]

    def to_db(arr: np.ndarray, floor: float = -35.0) -> np.ndarray:
        mx = np.max(arr) + 1e-12
        return np.clip(20.0 * np.log10(arr / mx + 1e-6), floor, 0.0)

    for r_idx in range(n_rows):
        vc = vis_cases[r_idx]
        t_lo, t_hi = vc["t_lo"], vc["t_hi"]
        tx_mid = vc["y_true_env"].shape[0] // 2
        y_gt = vc["y_true_env"][tx_mid, :, t_lo:t_hi].T  # [T_roi, E]
        y_pr = vc["y_pred_env"][tx_mid, :, t_lo:t_hi].T
        y_wr = vc["y_wrong_env"][tx_mid, :, t_lo:t_hi].T

        axes[r_idx, 0].imshow(to_db(y_gt, -35.0), cmap="magma", aspect="auto", vmin=-35, vmax=0)
        axes[r_idx, 0].set_title(f"{vc['short_label']}\nReal Target IQ $|Y_b|$ (TX #{tx_mid})")
        axes[r_idx, 0].set_ylabel("ROI Time Sample $t$")
        axes[r_idx, 0].set_xlabel("Receive Element $e$")

        axes[r_idx, 1].imshow(to_db(y_pr, -35.0), cmap="magma", aspect="auto", vmin=-35, vmax=0)
        axes[r_idx, 1].set_title(f"AOERL-L3 Synth. $|\\hat{{Y}}_{{a\\to b}}|$\n($r_{{\\mathrm{{env}}}}={vc['env_r']:.3f}$)")
        axes[r_idx, 1].set_xlabel("Receive Element $e$")
        axes[r_idx, 1].set_yticklabels([])

        axes[r_idx, 2].imshow(to_db(y_wr, -35.0), cmap="magma", aspect="auto", vmin=-35, vmax=0)
        axes[r_idx, 2].set_title(f"Wrong-Op Control $|\\hat{{Y}}_{{a\\to \\tilde{{\\theta}}_b}}|$\n($r_{{\\mathrm{{env}}}}={vc['wrong_env_r']:.3f}$)")
        axes[r_idx, 2].set_xlabel("Receive Element $e$")
        axes[r_idx, 2].set_yticklabels([])

        axes[r_idx, 3].imshow(to_db(vc["bf_true"], -40.0), cmap="gray", aspect="auto", extent=[-15, 15, 36, 8], vmin=-40, vmax=0)
        axes[r_idx, 3].set_title("Real Target B-Mode\n$\\mathrm{DAS}(Y_b, \\theta_b)$")
        axes[r_idx, 3].set_xlabel("Lateral x (mm)")
        axes[r_idx, 3].set_ylabel("Depth z (mm)")

        axes[r_idx, 4].imshow(to_db(vc["bf_rebf"], -40.0), cmap="gray", aspect="auto", extent=[-15, 15, 36, 8], vmin=-40, vmax=0)
        axes[r_idx, 4].set_title(f"Re-Beamformed Synth.\n$\\mathrm{{DAS}}(\\hat{{Y}}_{{a\\to b}}, \\theta_b)$ ({vc['rebf_psnr']:.2f} dB)")
        axes[r_idx, 4].set_xlabel("Lateral x (mm)")
        axes[r_idx, 4].set_yticklabels([])

    fig.suptitle(
        "Real Hardware Cross-Protocol Counterfactual Raw-IQ Rendering Validation (Verasonics L7-4 & Alpinion L3-8, Zero Retraining)",
        fontsize=9.6,
        fontweight="bold",
        y=1.01,
    )
    os.makedirs(FIG_DIR, exist_ok=True)
    for ext in ("pdf", "png"):
        out_p = os.path.join(FIG_DIR, f"fig_real_paired_raw_iq.{ext}")
        fig.savefig(out_p, dpi=300 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure -> {os.path.join(FIG_DIR, 'fig_real_paired_raw_iq.pdf')}", flush=True)


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--open-h-rf-root", type=str, default="", help="Optional local Open-H-RF directory; missing files stream over HTTP-Range.")
    ap.add_argument("--hf-endpoint", type=str, default=os.environ.get("HF_ENDPOINT", "https://huggingface.co"))
    ap.add_argument("--max-ax", type=int, default=512)
    args = ap.parse_args()

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) or args.device == "cuda" else "cpu")
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)

    grid = make_canonical_grid(x_lim=(-0.015, 0.015), z_lim=(0.008, 0.036), nx=64, nz=64, device=device)
    das = DifferentiableDAS(f_number=1.5).to(device)

    print(f"=== P0-3 Real Hardware Paired Raw-IQ Validation (device={device}) ===", flush=True)
    # Cache each unique file once (7 unique HDF5 files -> 8 directed cross-protocol pairs)
    unique_files: Dict[str, Tuple[torch.Tensor, AcquisitionOperator]] = {}
    for _, _, pa, pb in PAIRED_SPECS:
        for rel, n_tx in [(pa, 7 if "CPWC" in pa or "DW" in pa else 15), (pb, 15 if "FI" in pb else 7)]:
            key = f"{rel}::tx{n_tx}"
            if key not in unique_files:
                y, th, src_desc = load_open_h_rf_file(
                    rel,
                    n_tx_keep=n_tx,
                    open_h_rf_root=args.open_h_rf_root or None,
                    hf_endpoint=args.hf_endpoint,
                    max_ax=args.max_ax,
                )
                unique_files[key] = (y, th)
                print(f"  Loaded {rel} (shape={tuple(y.shape)}, fc={th.center_frequency/1e6:.2f}MHz, fs={th.sampling_frequency/1e6:.1f}MHz) [{src_desc}]", flush=True)

    # Pre-beamform real targets
    pair_items = []
    for name, direction, pa, pb in PAIRED_SPECS:
        ka = f"{pa}::tx{7 if ('CPWC' in pa or 'DW' in pa) else 15}"
        kb = f"{pb}::tx{15 if 'FI' in pb else 7}"
        ya, tha = unique_files[ka]
        yb, thb = unique_files[kb]
        bf_b = das(yb.to(device), thb.to(device), grid)[0].cpu()
        s0_a = das(ya.to(device), tha.to(device), grid)[0].cpu()
        gen = torch.Generator().manual_seed(2026)
        perm_b = torch.randperm(thb.n_elements, generator=gen)
        thb_perm = thb.permute_elements(perm_b)
        thb_wrong_tx = make_wrong_tx_operator(thb)
        pair_items.append({
            "name": name,
            "direction": direction,
            "y_a": ya,
            "th_a": tha,
            "y_b": yb,
            "th_b": thb,
            "th_b_perm": thb_perm,
            "th_b_wrong_tx": thb_wrong_tx,
            "bf_b": bf_b,
            "s0_a": s0_a,
        })

    # Evaluate across all 5 locked seeds for L0..L3 + wrong-operator controls + DAS analytical forward
    eval_methods = [
        ("AOERL_L3", "L3", "matched"),
        ("AOERL_L3_WrongPerm", "L3", "wrong_perm"),
        ("AOERL_L3_WrongTX", "L3", "wrong_tx"),
        ("AOERL_L2", "L2", "matched"),
        ("AOERL_L1", "L1", "matched"),
        ("AOERL_L0", "L0", "matched"),
        ("DAS_AnalyticalFwd", "L3", "das_anchor_fwd"),
    ]

    detailed: Dict[str, Dict[str, List[dict]]] = {m[0]: {it["name"]: [] for it in pair_items} for m in eval_methods}
    vis_cases = []
    vis_targets = {"jhu_hypoechoic_CPWC2FI", "oslo_TheGB_DW2FI"}

    with tarfile.open(TAR_PATH, "r:gz") as tar:
        for method_name, level, mode in eval_methods:
            for sd in SEEDS:
                model = load_ckpt_from_tar(tar, f"AOERL_{level}_seed{sd}.pt", level=level, device=device)
                for it in pair_items:
                    ya_d = it["y_a"].to(device)
                    tha_d = it["th_a"].to(device)
                    thb_d = it["th_b"].to(device)
                    s0_d, xr_scene, img_hat = model.encode_scene(ya_d, tha_d, grid)

                    if mode == "matched":
                        y_hat = model.render_protocol(xr_scene, grid, thb_d)
                    elif mode == "wrong_perm":
                        y_hat = model.render_protocol(xr_scene, grid, it["th_b_perm"].to(device))
                    elif mode == "wrong_tx":
                        y_hat = model.render_protocol(xr_scene, grid, it["th_b_wrong_tx"].to(device))
                    elif mode == "das_anchor_fwd":
                        y_hat = model.render_protocol(s0_d, grid, thb_d)
                    else:
                        raise ValueError(mode)

                    raw_m = compute_real_raw_iq_metrics(y_hat, it["y_b"], it["th_b"], max_lag=16)
                    rebf = das(y_hat, thb_d, grid)[0]
                    bf_m = bf_metrics(rebf, it["bf_b"].to(device))
                    bp = complex_to_bmode_db(rebf.detach().cpu().numpy())
                    bt = complex_to_bmode_db(it["bf_b"].detach().cpu().numpy())
                    mu_p, mu_t = float(bp.mean()), float(bt.mean())
                    var_p, var_t = float(bp.var()), float(bt.var())
                    cov_pt = float(np.mean((bp - mu_p) * (bt - mu_t)))
                    c1, c2 = (0.01 * 60.0) ** 2, (0.03 * 60.0) ** 2
                    ssim_val = float(((2 * mu_p * mu_t + c1) * (2 * cov_pt + c2)) / ((mu_p ** 2 + mu_t ** 2 + c1) * (var_p + var_t + c2) + 1e-12))
                    rec = {
                        "seed": sd,
                        **raw_m,
                        "rebf_psnr_db": round(float(bf_m["psnr_db"]), 4),
                        "rebf_coh": round(float(bf_m["complex_coh"]), 4),
                        "rebf_ssim": round(ssim_val, 4),
                    }
                    detailed[method_name][it["name"]].append(rec)

                    if sd == 42 and it["name"] in vis_targets and method_name in ("AOERL_L3", "AOERL_L3_WrongPerm"):
                        existing = next((v for v in vis_cases if v["name"] == it["name"]), None)
                        if existing is None:
                            existing = {
                                "name": it["name"],
                                "short_label": "JHU Alpinion L3-8 (CPWC→FI)" if "jhu" in it["name"] else "Oslo Verasonics L7-4 (DW→FI)",
                                "t_lo": raw_m["roi_t_lo"],
                                "t_hi": raw_m["roi_t_hi"],
                                "y_true_env": it["y_b"].abs().numpy(),
                                "bf_true": it["bf_b"].abs().numpy(),
                            }
                            vis_cases.append(existing)
                        if method_name == "AOERL_L3":
                            existing["y_pred_env"] = y_hat[0].abs().cpu().numpy()
                            existing["bf_rebf"] = rebf.abs().cpu().numpy()
                            existing["env_r"] = raw_m["iq_env_corr_aligned"]
                            existing["rebf_psnr"] = float(bf_m["psnr_db"])
                        else:
                            existing["y_wrong_env"] = y_hat[0].abs().cpu().numpy()
                            existing["wrong_env_r"] = raw_m["iq_env_corr_aligned"]

                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                gc.collect()

    # Aggregate 5-seed Mean +/- SD per method (overall 8 pairs, forward 4 pairs, reverse 4 pairs, and per pair)
    metric_keys = [
        "iq_env_corr_lag0",
        "iq_env_corr_aligned",
        "iq_coh_aligned",
        "iq_log_psnr_aligned_db",
        "iq_profile_corr",
        "rebf_psnr_db",
        "rebf_coh",
        "rebf_ssim",
    ]
    summary_rows = []
    agg_json = {"seeds": SEEDS, "n_pairs": len(pair_items), "methods": {}, "per_pair": {}, "paired_stats_pair_level_N8": {}}

    for method_name, _, _ in eval_methods:
        agg_json["methods"][method_name] = {}
        for subset_name, subset_filter in [("all8", lambda d: True), ("forward4", lambda d: d == "forward"), ("reverse4", lambda d: d == "reverse")]:
            selected_pairs = [it["name"] for it in pair_items if subset_filter(it["direction"])]
            per_seed_means = {mk: [] for mk in metric_keys}
            for s_idx in range(len(SEEDS)):
                for mk in metric_keys:
                    per_seed_means[mk].append(float(np.mean([detailed[method_name][pn][s_idx][mk] for pn in selected_pairs])))
            sub_agg = {}
            for mk in metric_keys:
                sub_agg[f"{mk}_mean"] = round(float(np.mean(per_seed_means[mk])), 4)
                sub_agg[f"{mk}_sd"] = round(float(np.std(per_seed_means[mk], ddof=1)), 4)
            agg_json["methods"][method_name][subset_name] = sub_agg
            summary_rows.append({"method": method_name, "subset": subset_name, **sub_agg})

        print(
            f"  {method_name:20s} | All8: env_r(lag0)={agg_json['methods'][method_name]['all8']['iq_env_corr_lag0_mean']:.4f}, "
            f"env_r(aln)={agg_json['methods'][method_name]['all8']['iq_env_corr_aligned_mean']:.4f}±{agg_json['methods'][method_name]['all8']['iq_env_corr_aligned_sd']:.4f}, "
            f"IQ_coh={agg_json['methods'][method_name]['all8']['iq_coh_aligned_mean']:.4f}, "
            f"reBF_PSNR={agg_json['methods'][method_name]['all8']['rebf_psnr_db_mean']:.2f}±{agg_json['methods'][method_name]['all8']['rebf_psnr_db_sd']:.2f} dB",
            flush=True,
        )

    for it in pair_items:
        pn = it["name"]
        agg_json["per_pair"][pn] = {}
        for method_name, _, _ in eval_methods:
            recs = detailed[method_name][pn]
            agg_json["per_pair"][pn][method_name] = {
                f"{mk}_mean": round(float(np.mean([r[mk] for r in recs])), 4) for mk in metric_keys
            }

    # Independent pair-level (N=8, seed-averaged) paired Bootstrap + Wilcoxon: AOERL_L3 vs controls
    for cmp_name in ["AOERL_L3_WrongPerm", "AOERL_L3_WrongTX", "AOERL_L2", "AOERL_L1", "AOERL_L0", "DAS_AnalyticalFwd"]:
        agg_json["paired_stats_pair_level_N8"][f"L3_vs_{cmp_name}"] = {}
        for mk in ["iq_env_corr_aligned", "iq_coh_aligned", "rebf_psnr_db"]:
            a = np.array([agg_json["per_pair"][it["name"]]["AOERL_L3"][f"{mk}_mean"] for it in pair_items])
            b = np.array([agg_json["per_pair"][it["name"]][cmp_name][f"{mk}_mean"] for it in pair_items])
            st = paired_bootstrap_ci_and_wilcoxon(a, b, n_resamples=2000, seed=42)
            agg_json["paired_stats_pair_level_N8"][f"L3_vs_{cmp_name}"][mk] = {k: round(float(v), 5) for k, v in st.items()}

    with open(os.path.join(OUT_DIR, "p0_real_paired_iq.json"), "w") as f:
        json.dump(agg_json, f, indent=2)
    with open(os.path.join(OUT_DIR, "p0_real_paired_iq.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    if vis_cases:
        plot_real_paired_raw_iq_figure(vis_cases, agg_json)

    print(f"P0-3 REAL PAIRED RAW-IQ DONE in {time.time() - t0:.1f}s -> {OUT_DIR}/p0_real_paired_iq.json", flush=True)


if __name__ == "__main__":
    main()
