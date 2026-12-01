#!/usr/bin/env python3
"""5-seed sub-pixel physical image-formation quality audit on external PICMUS RF benchmark.

Reuses all 70 locked 5-seed checkpoints (plus parameter-free C1_DAS and C2_DMAS) on the exact
6 official PICMUS RF benchmark scans at the canonical 64x64 ROI:
  - PSNR (dB) and Complex Coherence across all 6 scans (parity-checked with main 5-seed table)
  - Cyst gCNR, CNR, and Contrast Ratio CR (dB) across standard anechoic cyst ROIs
  - Sub-pixel linearly-interpolated -6 dB Lateral FWHM (mm) and Axial FWHM (mm) on point targets
  - In-vivo Carotid (cross + long) PSNR (dB)
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.operator_schema import load_zea_hdf5_sample
from src.eval.metrics import complex_to_bmode_db, compute_cnr_cr, compute_gcnr
from src.eval_streaming import instantiate_model_from_ckpt
from src.physics.differentiable_us import DifferentiableDAS, make_canonical_grid
from src.run_phase1b_sota import PICMUS_ROOT, bf_metrics

ALL_MODELS = [
    "C1_DAS",
    "C2_DMAS",
    "B0a_PooledFixedRFUNet",
    "B0b_FamilySpecRFUNet",
    "S1_FiLM2610",
    "S2_IQJEPA2607",
    "S3_RFInterp2609",
    "S4_DomainAlign26",
    "S5_BINN25",
    "S6_ModGaborINR2510",
    "S7_JointRFImgTCI25",
    "AOERL_L0",
    "AOERL_L1",
    "AOERL_L2",
    "AOERL_L3",
    "AOERL_L3_CtrlLoss",
]

SEEDS = [42, 123, 2025, 2026, 3407]

PICMUS_RF_FILES = [
    "database/experiments/contrast_speckle/contrast_speckle_expe_dataset_rf/contrast_speckle_expe_dataset_rf.hdf5",
    "database/experiments/resolution_distorsion/resolution_distorsion_expe_dataset_rf/resolution_distorsion_expe_dataset_rf.hdf5",
    "database/simulation/contrast_speckle/contrast_speckle_simu_dataset_rf/contrast_speckle_simu_dataset_rf.hdf5",
    "database/simulation/resolution_distorsion/resolution_distorsion_simu_dataset_rf/resolution_distorsion_simu_dataset_rf.hdf5",
    "in_vivo/carotid_cross/carotid_cross_expe_dataset_rf/carotid_cross_expe_dataset_rf.hdf5",
    "in_vivo/carotid_long/carotid_long_expe_dataset_rf/carotid_long_expe_dataset_rf.hdf5",
]


def compute_fwhm_subpixel(profile_envelope: np.ndarray, spacing_m: float) -> float:
    """Compute sub-pixel linearly interpolated -6 dB FWHM (in mm) around the peak."""
    env = np.asarray(profile_envelope, dtype=np.float64)
    if env.size < 3:
        return float("nan")
    peak_idx = int(np.argmax(env))
    peak_val = float(env[peak_idx])
    half = 0.5 * peak_val
    if half <= 1e-12:
        return float("nan")

    # Left crossing
    left_pos = 0.0
    for i in range(peak_idx, 0, -1):
        if env[i] >= half and env[i - 1] < half:
            denom = max(env[i] - env[i - 1], 1e-12)
            frac = (env[i] - half) / denom
            left_pos = i - frac
            break

    # Right crossing
    right_pos = float(env.size - 1)
    for i in range(peak_idx, env.size - 1):
        if env[i] >= half and env[i + 1] < half:
            denom = max(env[i] - env[i + 1], 1e-12)
            frac = (env[i] - half) / denom
            right_pos = i + frac
            break

    return float((right_pos - left_pos) * spacing_m * 1e3)


def find_reference_point_peaks(ref_env: np.ndarray, k_top: int = 5, min_dist: int = 6) -> List[Tuple[int, int]]:
    """Find top-k well-separated point scatterer peaks in the clean dense-TX reference image."""
    h, w = ref_env.shape
    # Exclude 3-pixel border
    masked = ref_env.copy()
    masked[:3, :] = 0.0
    masked[-3:, :] = 0.0
    masked[:, :3] = 0.0
    masked[:, -3:] = 0.0
    peaks: List[Tuple[int, int]] = []
    for _ in range(k_top):
        idx = int(np.argmax(masked))
        iz, ix = np.unravel_index(idx, (h, w))
        if masked[iz, ix] <= 0.15 * float(ref_env.max()):
            break
        peaks.append((int(iz), int(ix)))
        z0, z1 = max(0, iz - min_dist), min(h, iz + min_dist + 1)
        x0, x1 = max(0, ix - min_dist), min(w, ix + min_dist + 1)
        masked[z0:z1, x0:x1] = 0.0
    return peaks


@torch.no_grad()
def evaluate_picmus_model(
    model: torch.nn.Module,
    items: List[dict],
    grid: torch.Tensor,
    dx_m: float,
    dz_m: float,
    device: torch.device,
) -> Dict[str, float]:
    g_np = grid.cpu().numpy()
    psnrs, cohs, carotid_psnrs = [], [], []
    cyst_gcnrs, cyst_cnrs, cyst_crs = [], [], []
    lat_fwhms, ax_fwhms = [], []

    for it in items:
        nm = it["name"].lower()
        pred = model(it["y_src"].to(device), it["th_src"].to(device), grid)[0]
        m = bf_metrics(pred, it["bf_tgt"])
        psnrs.append(m["psnr_db"])
        cohs.append(m["complex_coh"])
        if "carotid" in nm:
            carotid_psnrs.append(m["psnr_db"])

        env = np.abs(pred.cpu().numpy())
        bmode = complex_to_bmode_db(pred.cpu().numpy())
        if "contrast_speckle" in nm:
            for cx, cz, cr in [(0.0, 0.018, 0.0032), (-0.008, 0.028, 0.0032), (0.008, 0.028, 0.0032)]:
                dist = np.sqrt((g_np[..., 0] - cx) ** 2 + (g_np[..., 2] - cz) ** 2)
                r_in = dist < cr * 0.80
                r_out = (dist > cr * 1.25) & (dist < cr * 2.10)
                if r_in.sum() >= 4 and r_out.sum() >= 8:
                    cyst_gcnrs.append(compute_gcnr(env, r_in, r_out))
                    cnr, cr_db = compute_cnr_cr(bmode, r_in, r_out)
                    cyst_cnrs.append(cnr)
                    cyst_crs.append(cr_db)
        elif "resolution_distorsion" in nm:
            for pz, px in it["ref_peaks"]:
                # Allow +-2 pixel local peak tracking around each reference scatterer
                z0, z1 = max(0, pz - 2), min(env.shape[0], pz + 3)
                x0, x1 = max(0, px - 2), min(env.shape[1], px + 3)
                sub = env[z0:z1, x0:x1]
                lz, lx = np.unravel_index(int(np.argmax(sub)), sub.shape)
                iz, ix = z0 + int(lz), x0 + int(lx)
                lat_prof = env[iz, max(0, ix - 8) : min(env.shape[1], ix + 9)]
                ax_prof = env[max(0, iz - 8) : min(env.shape[0], iz + 9), ix]
                fw_lat = compute_fwhm_subpixel(lat_prof, dx_m)
                fw_ax = compute_fwhm_subpixel(ax_prof, dz_m)
                if not np.isnan(fw_lat):
                    lat_fwhms.append(fw_lat)
                if not np.isnan(fw_ax):
                    ax_fwhms.append(fw_ax)

    return {
        "picmus_psnr": float(np.mean(psnrs)),
        "picmus_coh": float(np.mean(cohs)),
        "picmus_carotid_psnr": float(np.mean(carotid_psnrs)),
        "picmus_cyst_gcnr": float(np.nanmean(cyst_gcnrs)),
        "picmus_cyst_cnr": float(np.nanmean(cyst_cnrs)),
        "picmus_cyst_cr_db": float(np.nanmean(cyst_crs)),
        "picmus_lat_fwhm_mm": float(np.nanmean(lat_fwhms)),
        "picmus_ax_fwhm_mm": float(np.nanmean(ax_fwhms)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt_dir", default=os.environ.get("AOERL_CKPT_DIR", "checkpoints/formal_5seed"))
    ap.add_argument("--out_dir", default="results/stage2_picmus_physics")
    ap.add_argument("--grid_n", type=int, default=64)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    das_ref = DifferentiableDAS(f_number=1.5).to(device)
    grid = make_canonical_grid(x_lim=(-0.015, 0.015), z_lim=(0.008, 0.036), nx=args.grid_n, nz=args.grid_n, device=device)
    dx_m = 0.030 / max(args.grid_n - 1, 1)
    dz_m = 0.028 / max(args.grid_n - 1, 1)

    t0 = time.time()
    items = []
    for rel in PICMUS_RF_FILES:
        fp = os.path.join(PICMUS_ROOT, rel)
        assert os.path.exists(fp), f"Missing PICMUS file: {fp}"
        y_s, th_s = load_zea_hdf5_sample(fp, frame_idx=0, tx_indices=np.linspace(0, 74, 7, dtype=int), max_ax=768)
        y_t, th_t = load_zea_hdf5_sample(fp, frame_idx=0, tx_indices=np.arange(0, 75, 2), max_ax=768)
        with torch.no_grad():
            bf_t = das_ref(y_t.to(device), th_t.to(device), grid)[0].cpu()
        peaks = find_reference_point_peaks(np.abs(bf_t.numpy()), k_top=5, min_dist=6) if "resolution_distorsion" in rel else []
        items.append({"name": os.path.basename(rel), "y_src": y_s, "th_src": th_s, "bf_tgt": bf_t, "ref_peaks": peaks})

    print(f"Loaded {len(items)} official PICMUS RF scans in {time.time() - t0:.1f}s", flush=True)

    summary_rows = []
    full_json = {"n_scans": len(items), "scans": [it["name"] for it in items], "models": {}}

    metric_keys = [
        "picmus_psnr",
        "picmus_coh",
        "picmus_carotid_psnr",
        "picmus_cyst_gcnr",
        "picmus_cyst_cnr",
        "picmus_cyst_cr_db",
        "picmus_lat_fwhm_mm",
        "picmus_ax_fwhm_mm",
    ]

    for mname in ALL_MODELS:
        m_seeds = [SEEDS[0]] if mname in ("C1_DAS", "C2_DMAS") else SEEDS
        seed_res = []
        for s in m_seeds:
            ckpt = None if mname in ("C1_DAS", "C2_DMAS") else os.path.join(args.ckpt_dir, f"{mname}_seed{s}.pt")
            model = instantiate_model_from_ckpt(mname, ckpt, device)
            res = evaluate_picmus_model(model, items, grid, dx_m, dz_m, device)
            seed_res.append({"seed": s, **res})
            del model
        agg = {"model": mname, "n_seeds": len(m_seeds)}
        for k in metric_keys:
            vals = [r[k] for r in seed_res]
            agg[f"{k}_mean"] = round(float(np.mean(vals)), 4)
            agg[f"{k}_std"] = round(float(np.std(vals, ddof=0)), 4)
        summary_rows.append(agg)
        full_json["models"][mname] = {"summary": agg, "per_seed": seed_res}
        print(
            f"[{mname:22s}] PSNR={agg['picmus_psnr_mean']:.2f}±{agg['picmus_psnr_std']:.2f} | "
            f"Coh={agg['picmus_coh_mean']:.3f} | gCNR={agg['picmus_cyst_gcnr_mean']:.3f} | "
            f"CNR={agg['picmus_cyst_cnr_mean']:.3f} | CR={agg['picmus_cyst_cr_db_mean']:.2f} dB | "
            f"LatFWHM={agg['picmus_lat_fwhm_mm_mean']:.2f}±{agg['picmus_lat_fwhm_mm_std']:.2f} | "
            f"AxFWHM={agg['picmus_ax_fwhm_mm_mean']:.2f}±{agg['picmus_ax_fwhm_mm_std']:.2f}",
            flush=True,
        )

    csv_path = os.path.join(args.out_dir, "picmus_physics_summary.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    json_path = os.path.join(args.out_dir, "picmus_physics_summary.json")
    with open(json_path, "w") as f:
        json.dump(full_json, f, indent=2)

    print(f"PICMUS_PHYSICS_DONE in {time.time() - t0:.1f}s -> {csv_path}", flush=True)


if __name__ == "__main__":
    main()
