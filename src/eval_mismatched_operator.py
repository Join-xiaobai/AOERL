#!/usr/bin/env python3
"""Stage-2 Control: Mismatched-Operator & Permutation-Consistency Audit.

Evaluates locked 5-seed checkpoints (zero retraining) under matched vs. mismatched physical operators theta:
  1) Wrong-probe-family mismatch: feed linear_pw5 IQ with curved_dw or phased_fi theta (and phased_fi with linear_pw5).
  2) Element-permutation consistency vs. mismatch:
       - Jointly permuted (pi * Y, pi * theta): verifies exact 0.00 dB drop for equivariant AOERL vs fixed-layout drift.
       - Mismatched permutation (pi * Y, theta): quantifies sensitivity to physical receive-element geometry.
  3) Counterfactual target-operator verification (AOERL_L3):
       - Matched rendering D_psi(Z_a, theta_b) vs. Y_b
       - Mismatched rendering D_psi(Z_a, theta_wrong) beamformed under theta_b vs. Y_b
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import os
import sys
import time
from collections import defaultdict
from typing import Dict, List

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.eval.metrics import compute_xrender_metrics, paired_bootstrap_ci_and_wilcoxon
from src.eval_streaming import load_model_bank
from src.models.aoerl_v2 import AOERLv2
from src.physics.differentiable_us import (
    DifferentiableDAS,
    PairedOperatorSimulator,
    make_canonical_grid,
    make_probe_operator,
)
from src.run_phase1b_sota import bf_metrics
from src.run_phase2_aoerl import permute_op

DEFAULT_MODELS = [
    "C1_DAS",
    "B0a_PooledFixedRFUNet",
    "S1_FiLM2610",
    "S2_IQJEPA2607",
    "S5_BINN25",
    "AOERL_L0",
    "AOERL_L1",
    "AOERL_L2",
    "AOERL_L3",
]


def _slice_op_elements(theta, n_el: int):
    """Adapt mismatched operator element count to match IQ tensor when testing wrong probe family."""
    cur_el = theta.probe_geometry.shape[0]
    if cur_el == n_el:
        return theta
    idx = np.linspace(0, cur_el - 1, n_el, dtype=int)
    t0 = theta.t0_delays[:, idx] if theta.t0_delays.ndim == 2 and theta.t0_delays.shape[1] == cur_el else theta.t0_delays
    return dataclasses.replace(theta, probe_geometry=theta.probe_geometry[idx], t0_delays=t0)


def _match_tx_count(theta, n_tx: int):
    cur_tx = theta.tx_angles.shape[0]
    if cur_tx == n_tx:
        return theta
    idx = np.linspace(0, cur_tx - 1, n_tx, dtype=int)
    return dataclasses.replace(
        theta,
        tx_origins=theta.tx_origins[idx],
        tx_angles=theta.tx_angles[idx],
        t0_delays=theta.t0_delays[idx],
        focus_distances=theta.focus_distances[idx],
    )


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt_dir", default=os.environ.get("AOERL_CKPT_DIR", "checkpoints/formal_5seed"))
    ap.add_argument("--models", default=",".join(DEFAULT_MODELS))
    ap.add_argument("--seeds", default="42,123,2025,2026,3407")
    ap.add_argument("--n_syn", type=int, default=32)
    ap.add_argument("--grid_n", type=int, default=64)
    ap.add_argument("--out_dir", default="results/stage2_mismatched_operator")
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_names = [m.strip() for m in args.models.split(",") if m.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    bank = load_model_bank(model_names, seeds, args.ckpt_dir, device)

    das = DifferentiableDAS(f_number=1.5).to(device)
    grid = make_canonical_grid(x_lim=(-0.015, 0.015), z_lim=(0.008, 0.036), nx=args.grid_n, nz=args.grid_n, device=device)
    sim = PairedOperatorSimulator(n_speckle=160, n_points=3)
    op_ref = make_probe_operator("linear_pw11_wide")
    op_lin = make_probe_operator("linear_pw5")
    op_curv = make_probe_operator("curved_dw")
    op_ph = make_probe_operator("phased_fi")

    # Wrong-family operators adjusted solely in tensor count so forward pass executes cleanly
    op_lin_wrong_curv = _match_tx_count(_slice_op_elements(op_curv, op_lin.probe_geometry.shape[0]), op_lin.tx_angles.shape[0])
    op_lin_wrong_ph = _match_tx_count(_slice_op_elements(op_ph, op_lin.probe_geometry.shape[0]), op_lin.tx_angles.shape[0])

    scenes = []
    for i in range(args.n_syn):
        sc = sim.sample_scene(seed=9000 + i)
        y_ref = sim.render_iq(sc, op_ref, snr_db=32.0, noise_seed=90000 + i)
        bf_ref = das(y_ref.to(device), op_ref.to(device), grid)[0].cpu()
        y_lin = sim.render_iq(sc, op_lin, snr_db=28.0, noise_seed=(9000 + i) * 13)
        y_curv = sim.render_iq(sc, op_curv, snr_db=28.0, noise_seed=(9000 + i) * 13 + 1)
        y_ph = sim.render_iq(sc, op_ph, snr_db=28.0, noise_seed=(9000 + i) * 13 + 2)
        scenes.append({"y_lin": y_lin, "y_curv": y_curv, "y_ph": y_ph, "bf_ref": bf_ref})

    rng = np.random.default_rng(2026)
    perm_lin = torch.tensor(rng.permutation(op_lin.probe_geometry.shape[0]), dtype=torch.long)
    op_lin_perm = permute_op(op_lin, perm_lin)

    conditions = [
        ("matched_linear", lambda s: (s["y_lin"], op_lin)),
        ("joint_perm_matched", lambda s: (s["y_lin"][:, perm_lin, :], op_lin_perm)),
        ("mismatched_perm_only", lambda s: (s["y_lin"][:, perm_lin, :], op_lin)),
        ("mismatched_probe_curved", lambda s: (s["y_lin"], op_lin_wrong_curv)),
        ("mismatched_probe_phased", lambda s: (s["y_lin"], op_lin_wrong_ph)),
    ]

    rows: List[dict] = []
    matched_scores: Dict[str, np.ndarray] = {}
    for cond_name, fn in conditions:
        for m_name, seed_models in bank.items():
            psnrs, cohs = [], []
            for sd, mdl in seed_models:
                for sc in scenes:
                    y_in, th_in = fn(sc)
                    pred = mdl(y_in.to(device), th_in.to(device), grid)[0]
                    met = bf_metrics(pred, sc["bf_ref"])
                    psnrs.append(met["psnr_db"])
                    cohs.append(met["complex_coh"])
            arr = np.array(psnrs, dtype=np.float64)
            if cond_name == "matched_linear":
                matched_scores[m_name] = arr
                delta_str, p_str = 0.0, 1.0
            else:
                st = paired_bootstrap_ci_and_wilcoxon(arr, matched_scores[m_name], n_resamples=1000, seed=42)
                delta_str, p_str = round(st["mean_diff"], 4), round(st["wilcoxon_p"], 6)
            row = {
                "condition": cond_name,
                "model": m_name,
                "psnr_mean": round(float(arr.mean()), 4),
                "psnr_sd": round(float(arr.std()), 4),
                "coh_mean": round(float(np.mean(cohs)), 5),
                "delta_vs_matched_db": delta_str,
                "wilcoxon_p_vs_matched": p_str,
            }
            rows.append(row)
            print(f"[{cond_name:24s}] {m_name:22s} | PSNR={row['psnr_mean']:6.2f} (delta={row['delta_vs_matched_db']:+6.2f} dB)", flush=True)

    # Counterfactual rendering target-operator fidelity check (AOERL_L3)
    xrender_ctrl = []
    if "AOERL_L3" in bank:
        th_lin_d = op_lin.to(device)
        th_curv_d = op_curv.to(device)
        th_ph_d = op_ph.to(device)
        th_wrong_curv = _match_tx_count(_slice_op_elements(op_ph, op_curv.probe_geometry.shape[0]), op_curv.tx_angles.shape[0]).to(device)
        m_matched, m_wrong = [], []
        for sd, mdl in bank["AOERL_L3"]:
            assert isinstance(mdl, AOERLv2)
            for sc in scenes:
                _, xr, _ = mdl.encode_scene(sc["y_lin"].to(device), th_lin_d, grid)
                y_curv_gt = sc["y_curv"].unsqueeze(0).to(device)
                bf_gt = das(y_curv_gt, th_curv_d, grid)
                y_hat_ok = mdl.render_protocol(xr, grid, th_curv_d)
                y_hat_bad = mdl.render_protocol(xr, grid, th_wrong_curv)
                xm_ok = compute_xrender_metrics(y_hat_ok, y_curv_gt, das(y_hat_ok, th_curv_d, grid), bf_gt)
                xm_bad = compute_xrender_metrics(y_hat_bad, y_curv_gt, das(y_hat_bad, th_curv_d, grid), bf_gt)
                m_matched.append(xm_ok["bmode_psnr_db"])
                m_wrong.append(xm_bad["bmode_psnr_db"])
        st_xr = paired_bootstrap_ci_and_wilcoxon(np.array(m_matched), np.array(m_wrong), n_resamples=1000, seed=42)
        xrender_ctrl.append({
            "task": "xrender_lin2curv_matched_vs_wrong_target_theta",
            "matched_bf_psnr_mean": round(float(np.mean(m_matched)), 3),
            "mismatched_bf_psnr_mean": round(float(np.mean(m_wrong)), 3),
            "delta_db": round(st_xr["mean_diff"], 3),
            "wilcoxon_p": round(st_xr["wilcoxon_p"], 6),
        })
        print(f"[xRender Target Control] matched={xrender_ctrl[0]['matched_bf_psnr_mean']:.2f} vs mismatched={xrender_ctrl[0]['mismatched_bf_psnr_mean']:.2f} dB (delta={xrender_ctrl[0]['delta_db']:+.2f})", flush=True)

    os.makedirs(args.out_dir, exist_ok=True)
    csv_path = os.path.join(args.out_dir, "mismatched_operator_summary.csv")
    json_path = os.path.join(args.out_dir, "mismatched_operator_summary.json")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(json_path, "w") as f:
        json.dump(
            {"elapsed_sec": round(time.time() - t0, 1), "rows": rows, "xrender_target_control": xrender_ctrl},
            f,
            indent=2,
        )
    print(f"MISMATCHED_OPERATOR_DONE ({time.time()-t0:.1f}s) -> {csv_path}", flush=True)


if __name__ == "__main__":
    main()
