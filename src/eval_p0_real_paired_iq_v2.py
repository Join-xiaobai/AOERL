#!/usr/bin/env python3
"""Item #3 Strengthened Real Hardware Paired Raw-IQ Cross-Protocol Counterfactual Validation (v2).

Builds on eval_p0_real_paired_iq.py with zero retraining (5 locked seeds) for full per-pair
statistical and ablation auditing:
  1. Exports complete per-pair breakdown for ALL 8 directed hardware pairs (Oslo Verasonics L7-4
     & JHU Alpinion L3-8).
  2. Adds full N=8 independent pair-level paired Wilcoxon & Bootstrap tests comparing AOERL-L3 vs.:
     - DAS_AnalyticalFwd, AOERL-L2/L1/L0
     - AOERL_L3_WrongPerm (permuted receive elements)
     - AOERL_L3_WrongTX_Rev (original reversed-TX control — exposing symmetric DW degeneracy)
     - AOERL_L3_WrongTX_Phys (NEW non-degenerate physical TX mismatch: +0.35 rad steering shift
       & mismatched focus/mode so theta_wrong != theta_b strictly on ALL 8 pairs)
  3. Separates Re-Beamformed Cycle-Consistent Image Fidelity from Direct Raw-IQ Channel Consistency.
  4. Adds quantitative hardware-physics boundary diagnostics on real target Y_b:
     - Active receive-element fraction per TX line (walking sub-aperture width)
     - Active-sub-aperture-masked ROI raw-IQ envelope correlation (isolating unrecorded walking
       sub-aperture mask vs. wavefront geometry)
     - Per-TX trigger-phase-invariant complex coherence (isolating hardware per-TX trigger phase
       jitter vs. spatial receive wavefront curvature across elements)

Exports:
  - analysis/stage2/p0_real_paired_iq_v2.json
  - analysis/stage2/p0_real_paired_iq_v2_pairs.csv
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

from src.data.operator_schema import AcquisitionOperator
from src.eval.metrics import complex_to_bmode_db, paired_bootstrap_ci_and_wilcoxon
from src.eval_p0_real_paired_iq import (
    PAIRED_SPECS,
    SEEDS,
    TAR_PATH,
    compute_real_raw_iq_metrics,
    load_ckpt_from_tar,
    load_open_h_rf_file,
    make_wrong_tx_operator,
    roi_time_window_indices,
)
from src.physics.differentiable_us import DifferentiableDAS, make_canonical_grid
from src.run_phase1b_sota import bf_metrics

OUT_DIR = os.path.join(PROJECT_ROOT, "results", "stage2")


def make_nondegenerate_wrong_tx_operator(theta_b: AcquisitionOperator) -> AcquisitionOperator:
    """Physically mismatched target TX operator guaranteed to differ strictly from theta_b on ALL 8 pairs.

    Applies a +0.35 rad (~20 deg) steering-angle offset, flips TX mode (FI <-> PW/DW), and shifts
    virtual source / focus depth so symmetric zero-angle scans (e.g., Oslo DW) never degenerate.
    """
    m = theta_b.tx_origins.shape[0]
    dev = theta_b.tx_origins.device
    new_angles = theta_b.tx_angles + 0.35  # +20 deg strong oblique steering shift
    new_origins = theta_b.tx_origins.clone()
    new_origins[:, 0] = new_origins[:, 0] + 0.012  # +12 mm lateral TX origin shift
    # Switch between plane-wave (0) and focused/diverging (2/1)
    if theta_b.tx_type_id == 0:
        new_tx_type = 1  # PW -> DW
        new_focus = torch.full((m,), -0.015, dtype=torch.float32, device=dev)
        new_origins[:, 2] = -0.015
    else:
        new_tx_type = 0  # FI/DW -> steep PW
        new_focus = torch.zeros(m, dtype=torch.float32, device=dev)
        new_origins[:, 2] = 0.0
    return dataclasses.replace(
        theta_b,
        tx_origins=new_origins,
        tx_angles=new_angles,
        focus_distances=new_focus,
        tx_type_id=new_tx_type,
        t0_delays=torch.zeros_like(theta_b.t0_delays),
    )


def compute_hardware_attribution_metrics(
    y_pred: torch.Tensor,
    y_true: torch.Tensor,
    theta_b: AcquisitionOperator,
    best_lag: int,
) -> dict:
    """Quantify individual contributions of walking sub-aperture mask & per-TX trigger phase."""
    yp = y_pred.detach().cpu().numpy()
    yt = y_true.detach().cpu().numpy()
    if yp.ndim == 4:
        yp = yp[0]
    if yt.ndim == 4:
        yt = yt[0]

    t_lo, t_hi = roi_time_window_indices(theta_b)
    max_lag = 16
    c_lo = min(t_lo + max_lag, yt.shape[-1] - 16)
    c_hi = max(c_lo + 16, min(t_hi - max_lag, yt.shape[-1]))
    s_lo = max(0, min(c_lo + best_lag, yp.shape[-1] - (c_hi - c_lo)))
    s_hi = s_lo + (c_hi - c_lo)

    a = yp[..., s_lo:s_hi]  # [M, E, T_roi]
    b = yt[..., c_lo:c_hi]  # [M, E, T_roi]
    ea = np.abs(a)
    eb = np.abs(b)

    # 1. Measure real scanner active receive sub-aperture fraction per TX line (>20% of per-TX peak RMS)
    el_rms_true = np.sqrt(np.mean(eb ** 2, axis=-1) + 1e-12)  # [M, E]
    tx_peak = np.max(el_rms_true, axis=-1, keepdims=True) + 1e-12
    active_mask = el_rms_true >= (0.20 * tx_peak)  # [M, E]
    active_frac = float(np.mean(active_mask))

    # 2. Active-sub-aperture-masked envelope correlation (isolates walking-aperture mismatch)
    mask_3d = np.broadcast_to(active_mask[..., None], eb.shape)
    ea_act = ea[mask_3d]
    eb_act = eb[mask_3d]
    ea_c = ea_act - ea_act.mean()
    eb_c = eb_act - eb_act.mean()
    env_r_active = float(np.dot(ea_c, eb_c) / (np.linalg.norm(ea_c) * np.linalg.norm(eb_c) + 1e-12))

    # 3. Per-TX-line phase-invariant complex coherence (removes arbitrary per-TX trigger phase,
    #    keeping spatial receive wavefront phase coherence across E elements & T_roi samples intact)
    pertx_cohs = []
    pertx_cohs_active = []
    for m_idx in range(a.shape[0]):
        am = a[m_idx]
        bm = b[m_idx]
        c_m = float(np.abs(np.vdot(am.reshape(-1), bm.reshape(-1))) / (np.linalg.norm(am) * np.linalg.norm(bm) + 1e-12))
        pertx_cohs.append(c_m)
        act_e = active_mask[m_idx]
        if np.any(act_e):
            am_a = am[act_e]
            bm_a = bm[act_e]
            c_ma = float(np.abs(np.vdot(am_a.reshape(-1), bm_a.reshape(-1))) / (np.linalg.norm(am_a) * np.linalg.norm(bm_a) + 1e-12))
            pertx_cohs_active.append(c_ma)

    # 4. Per-TX-line element-profile correlation (within each TX line, does predicted arrival profile match?)
    per_tx_prof = []
    for m_idx in range(a.shape[0]):
        pa = np.mean(ea[m_idx], axis=-1)
        pb = np.mean(eb[m_idx], axis=-1)
        pac, pbc = pa - pa.mean(), pb - pb.mean()
        denom = np.linalg.norm(pac) * np.linalg.norm(pbc)
        if denom > 1e-12:
            per_tx_prof.append(float(np.dot(pac, pbc) / denom))

    return {
        "scanner_active_aperture_frac": round(active_frac, 4),
        "iq_env_corr_active_mask": round(env_r_active, 4),
        "iq_coh_pertx_phase": round(float(np.mean(pertx_cohs)), 4),
        "iq_coh_pertx_active": round(float(np.mean(pertx_cohs_active)) if pertx_cohs_active else 0.0, 4),
        "iq_pertx_profile_corr": round(float(np.mean(per_tx_prof)) if per_tx_prof else 0.0, 4),
    }


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--open-h-rf-root", default=None)
    parser.add_argument("--hf-endpoint", default=os.environ.get("HF_ENDPOINT", "https://huggingface.co"))
    args = parser.parse_args()

    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device(args.device)
    grid = make_canonical_grid(x_lim=(-0.015, 0.015), z_lim=(0.008, 0.036), nx=64, nz=64, device=device)
    das = DifferentiableDAS(f_number=1.5).to(device)

    print(f"=== Item #3 Real Hardware Paired Raw-IQ Audit v2 (device={device}) ===", flush=True)
    unique_files: Dict[str, Tuple[torch.Tensor, AcquisitionOperator]] = {}
    for _, _, pa, pb in PAIRED_SPECS:
        for p, ntx in [(pa, 7 if ("CPWC" in pa or "DW" in pa) else 15), (pb, 15 if "FI" in pb else 7)]:
            key = f"{p}::tx{ntx}"
            if key not in unique_files:
                y, th, src_info = load_open_h_rf_file(p, n_tx_keep=ntx, open_h_rf_root=args.open_h_rf_root, hf_endpoint=args.hf_endpoint, max_ax=512)
                unique_files[key] = (y, th)
                print(f"  Loaded {os.path.basename(p)} [{tuple(y.shape)}] fc={th.center_frequency/1e6:.2f}MHz ({src_info})", flush=True)

    pair_items = []
    for name, direction, pa, pb in PAIRED_SPECS:
        ka = f"{pa}::tx{7 if ('CPWC' in pa or 'DW' in pa) else 15}"
        kb = f"{pb}::tx{15 if 'FI' in pb else 7}"
        ya, tha = unique_files[ka]
        yb, thb = unique_files[kb]
        bf_b = das(yb.to(device), thb.to(device), grid)[0].cpu()
        gen = torch.Generator().manual_seed(2026)
        perm_b = torch.randperm(thb.n_elements, generator=gen)
        thb_perm = thb.permute_elements(perm_b)
        thb_wrong_tx_rev = make_wrong_tx_operator(thb)
        thb_wrong_tx_phys = make_nondegenerate_wrong_tx_operator(thb)
        # Check whether rev control is identical (symmetric DW degeneracy!)
        rev_is_identical = bool(
            torch.allclose(thb.tx_origins, thb_wrong_tx_rev.tx_origins, atol=1e-6)
            and torch.allclose(thb.tx_angles, thb_wrong_tx_rev.tx_angles, atol=1e-6)
        )
        pair_items.append({
            "name": name,
            "direction": direction,
            "y_a": ya,
            "th_a": tha,
            "y_b": yb,
            "th_b": thb,
            "th_b_perm": thb_perm,
            "th_b_wrong_tx_rev": thb_wrong_tx_rev,
            "th_b_wrong_tx_phys": thb_wrong_tx_phys,
            "rev_is_identical": rev_is_identical,
            "bf_b": bf_b,
        })

    eval_methods = [
        ("AOERL_L3", "L3", "matched"),
        ("AOERL_L3_WrongPerm", "L3", "wrong_perm"),
        ("AOERL_L3_WrongTX_Rev", "L3", "wrong_tx_rev"),
        ("AOERL_L3_WrongTX_Phys", "L3", "wrong_tx_phys"),
        ("AOERL_L2", "L2", "matched"),
        ("AOERL_L1", "L1", "matched"),
        ("AOERL_L0", "L0", "matched"),
        ("DAS_AnalyticalFwd", "L3", "das_anchor_fwd"),
    ]
    detailed: Dict[str, Dict[str, List[dict]]] = {m[0]: {it["name"]: [] for it in pair_items} for m in eval_methods}

    with tarfile.open(TAR_PATH, "r:gz") as tar:
        for method_name, level, mode in eval_methods:
            for sd in SEEDS:
                model = load_ckpt_from_tar(tar, f"AOERL_{level}_seed{sd}.pt", level=level, device=device)
                for it in pair_items:
                    ya_d = it["y_a"].to(device)
                    tha_d = it["th_a"].to(device)
                    thb_d = it["th_b"].to(device)
                    s0_d, xr_scene, _ = model.encode_scene(ya_d, tha_d, grid)

                    if mode == "matched":
                        y_hat = model.render_protocol(xr_scene, grid, thb_d)
                    elif mode == "wrong_perm":
                        y_hat = model.render_protocol(xr_scene, grid, it["th_b_perm"].to(device))
                    elif mode == "wrong_tx_rev":
                        y_hat = model.render_protocol(xr_scene, grid, it["th_b_wrong_tx_rev"].to(device))
                    elif mode == "wrong_tx_phys":
                        y_hat = model.render_protocol(xr_scene, grid, it["th_b_wrong_tx_phys"].to(device))
                    elif mode == "das_anchor_fwd":
                        y_hat = model.render_protocol(s0_d, grid, thb_d)
                    else:
                        raise ValueError(mode)

                    raw_m = compute_real_raw_iq_metrics(y_hat, it["y_b"], it["th_b"], max_lag=16)
                    attr_m = compute_hardware_attribution_metrics(y_hat, it["y_b"], it["th_b"], best_lag=raw_m["best_global_lag_samples"])
                    rebf = das(y_hat, thb_d, grid)[0]
                    bf_m = bf_metrics(rebf, it["bf_b"].to(device))
                    bp = complex_to_bmode_db(rebf.detach().cpu().numpy())
                    bt = complex_to_bmode_db(it["bf_b"].detach().cpu().numpy())
                    mu_p, mu_t = float(bp.mean()), float(bt.mean())
                    var_p, var_t = float(bp.var()), float(bt.var())
                    cov_pt = float(np.mean((bp - mu_p) * (bt - mu_t)))
                    c1, c2 = (0.01 * 60.0) ** 2, (0.03 * 60.0) ** 2
                    ssim_val = float(((2 * mu_p * mu_t + c1) * (2 * cov_pt + c2)) / ((mu_p ** 2 + mu_t ** 2 + c1) * (var_p + var_t + c2) + 1e-12))

                    detailed[method_name][it["name"]].append({
                        "seed": sd,
                        **raw_m,
                        **attr_m,
                        "rebf_psnr_db": round(float(bf_m["psnr_db"]), 4),
                        "rebf_coh": round(float(bf_m["complex_coh"]), 4),
                        "rebf_ssim": round(ssim_val, 4),
                    })
                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                gc.collect()

    metric_keys = [
        "rebf_psnr_db",
        "rebf_ssim",
        "rebf_coh",
        "iq_profile_corr",
        "iq_pertx_profile_corr",
        "iq_env_corr_lag0",
        "iq_env_corr_aligned",
        "iq_env_corr_active_mask",
        "iq_coh_lag0",
        "iq_coh_aligned",
        "iq_coh_pertx_phase",
        "iq_coh_pertx_active",
        "scanner_active_aperture_frac",
    ]

    agg = {
        "seeds": SEEDS,
        "n_pairs": len(pair_items),
        "pair_metadata": {
            it["name"]: {
                "direction": it["direction"],
                "rev_wrong_tx_is_identical": it["rev_is_identical"],
                "target_shape": list(it["y_b"].shape),
                "target_fc_mhz": round(it["th_b"].center_frequency / 1e6, 2),
            }
            for it in pair_items
        },
        "methods": {},
        "per_pair": {},
        "paired_stats_pair_level_N8": {},
    }

    for method_name, _, _ in eval_methods:
        agg["methods"][method_name] = {}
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
            agg["methods"][method_name][subset_name] = sub_agg

    csv_rows = []
    for it in pair_items:
        pn = it["name"]
        agg["per_pair"][pn] = {}
        for method_name, _, _ in eval_methods:
            recs = detailed[method_name][pn]
            p_agg = {}
            for mk in metric_keys:
                vals = [r[mk] for r in recs]
                p_agg[f"{mk}_mean"] = round(float(np.mean(vals)), 4)
                p_agg[f"{mk}_sd"] = round(float(np.std(vals, ddof=1)), 4)
            agg["per_pair"][pn][method_name] = p_agg
            csv_rows.append({"pair": pn, "direction": it["direction"], "method": method_name, **p_agg})

    # Independent pair-level N=8 Wilcoxon & Bootstrap tests for ALL comparisons
    pair_names = [it["name"] for it in pair_items]
    test_metrics = [
        "rebf_psnr_db",
        "rebf_ssim",
        "iq_profile_corr",
        "iq_env_corr_aligned",
        "iq_env_corr_active_mask",
        "iq_coh_aligned",
        "iq_coh_pertx_phase",
    ]
    for cmp_name in ["DAS_AnalyticalFwd", "AOERL_L2", "AOERL_L1", "AOERL_L0", "AOERL_L3_WrongPerm", "AOERL_L3_WrongTX_Rev", "AOERL_L3_WrongTX_Phys"]:
        agg["paired_stats_pair_level_N8"][f"L3_vs_{cmp_name}"] = {}
        for mk in test_metrics:
            a_arr = np.array([agg["per_pair"][pn]["AOERL_L3"][f"{mk}_mean"] for pn in pair_names], dtype=np.float64)
            b_arr = np.array([agg["per_pair"][pn][cmp_name][f"{mk}_mean"] for pn in pair_names], dtype=np.float64)
            agg["paired_stats_pair_level_N8"][f"L3_vs_{cmp_name}"][mk] = paired_bootstrap_ci_and_wilcoxon(a_arr, b_arr, n_resamples=2000, seed=42)

    print("\n=== SUMMARY ALL 8 PAIRS ===", flush=True)
    for m_name, _, _ in eval_methods:
        s = agg["methods"][m_name]["all8"]
        f4 = agg["methods"][m_name]["forward4"]
        r4 = agg["methods"][m_name]["reverse4"]
        print(
            f"  {m_name:22s} | ReBF={s['rebf_psnr_db_mean']:5.2f} (F:{f4['rebf_psnr_db_mean']:5.2f} R:{r4['rebf_psnr_db_mean']:5.2f}) "
            f"SSIM={s['rebf_ssim_mean']:.3f} | prof={s['iq_profile_corr_mean']:+.3f} "
            f"env={s['iq_env_corr_aligned_mean']:+.4f} act_env={s['iq_env_corr_active_mask_mean']:+.4f} "
            f"coh={s['iq_coh_aligned_mean']:.4f} pertx_coh={s['iq_coh_pertx_phase_mean']:.4f}",
            flush=True,
        )

    with open(os.path.join(OUT_DIR, "p0_real_paired_iq_v2.json"), "w") as f:
        json.dump(agg, f, indent=2)
    with open(os.path.join(OUT_DIR, "p0_real_paired_iq_v2_pairs.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    print(f"\nDONE eval_p0_real_paired_iq_v2.py in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
