#!/usr/bin/env python3
"""Stage-2 Axis 4: Systematic theta-Perturbation & Metadata-Missingness Stress Benchmark.

Evaluates locked 5-seed checkpoints (zero retraining) under 5 physical acquisition perturbations:
  1) Sound-speed mismatch: delta_c0 in [-100, -75, -50, -25, 0, +25, +50, +75, +100] m/s
  2) Receive-element position jitter: sigma / pitch in [0.0, 0.05, 0.10, 0.20, 0.35]
  3) Transmit steering angle jitter: sigma_deg in [0.0, 0.5, 1.0, 2.0, 4.0] deg
  4) Receive-element dropout (variable sub-aperture): drop_frac in [0.0, 0.10, 0.25, 0.50]
  5) Metadata missingness / coarsening: nominal, default_c0_1540, fc_plus15pct, t0_plus2us

Evaluates on synthetic paired-operator test scenes (linear_pw5 & held-out phased_fi) and optionally
external PICMUS (when available on disk). Exports structured JSON, CSV, and paired Bootstrap/Wilcoxon.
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
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.operator_schema import AcquisitionOperator, load_zea_hdf5_sample
from src.eval.metrics import paired_bootstrap_ci_and_wilcoxon
from src.eval_streaming import load_model_bank
from src.physics.differentiable_us import (
    DifferentiableDAS,
    PairedOperatorSimulator,
    make_canonical_grid,
    make_probe_operator,
)
from src.run_phase1b_sota import PICMUS_ROOT, bf_metrics

DEFAULT_STRESS_MODELS = [
    "C1_DAS",
    "C2_DMAS",
    "B0a_PooledFixedRFUNet",
    "S1_FiLM2610",
    "S2_IQJEPA2607",
    "S3_RFInterp2609",
    "S5_BINN25",
    "AOERL_L0",
    "AOERL_L1",
    "AOERL_L2",
    "AOERL_L3",
]


def perturb_operator_and_iq(
    y: torch.Tensor,
    theta: AcquisitionOperator,
    family: str,
    level: str,
    rng: np.random.Generator,
) -> Tuple[torch.Tensor, AcquisitionOperator]:
    """Return perturbed (y_pert, theta_pert) for a given stress family and level."""
    if family == "sos_mismatch":
        dc = float(level)
        th_p = dataclasses.replace(theta, sound_speed=float(theta.sound_speed + dc))
        return y, th_p

    if family == "elem_pos_jitter":
        sigma_rel = float(level)
        if sigma_rel <= 0.0:
            return y, theta
        geom = theta.probe_geometry.clone()
        n_el = geom.shape[0]
        aperture = float((geom[:, 0].max() - geom[:, 0].min()).item()) if n_el > 1 else 0.02
        pitch = aperture / max(n_el - 1.0, 1.0)
        noise_x = torch.tensor(rng.normal(0.0, sigma_rel * pitch, size=(n_el,)), dtype=geom.dtype, device=geom.device)
        noise_z = torch.tensor(rng.normal(0.0, 0.5 * sigma_rel * pitch, size=(n_el,)), dtype=geom.dtype, device=geom.device)
        geom[:, 0] = geom[:, 0] + noise_x
        geom[:, 2] = geom[:, 2] + noise_z
        return y, dataclasses.replace(theta, probe_geometry=geom)

    if family == "tx_angle_jitter":
        sigma_deg = float(level)
        if sigma_deg <= 0.0:
            return y, theta
        ang = theta.tx_angles.clone()
        noise = torch.tensor(
            rng.normal(0.0, np.deg2rad(sigma_deg), size=tuple(ang.shape)),
            dtype=ang.dtype,
            device=ang.device,
        )
        return y, dataclasses.replace(theta, tx_angles=ang + noise)

    if family == "elem_dropout":
        drop_frac = float(level)
        if drop_frac <= 0.0:
            return y, theta
        n_el = theta.probe_geometry.shape[0]
        n_keep = max(8, int(round(n_el * (1.0 - drop_frac))))
        keep_idx = np.sort(rng.choice(n_el, size=n_keep, replace=False))
        idx_t = torch.tensor(keep_idx, dtype=torch.long, device=y.device)
        y_sub = y[:, idx_t, :] if y.ndim == 3 else y[:, :, idx_t, :]
        geom_sub = theta.probe_geometry[keep_idx]
        t0_sub = theta.t0_delays[:, keep_idx] if theta.t0_delays.ndim == 2 and theta.t0_delays.shape[1] == n_el else theta.t0_delays
        th_sub = dataclasses.replace(theta, probe_geometry=geom_sub, t0_delays=t0_sub)
        return y_sub, th_sub

    if family == "metadata_missing":
        if level == "nominal":
            return y, theta
        if level == "default_c0_1540":
            return y, dataclasses.replace(theta, sound_speed=1540.0)
        if level == "fc_plus15pct":
            return y, dataclasses.replace(theta, center_frequency=float(theta.center_frequency * 1.15))
        if level == "t0_plus2us":
            return y, dataclasses.replace(theta, initial_time=float(theta.initial_time + 2.0e-6))
        raise ValueError(f"Unknown metadata_missing level: {level}")

    raise ValueError(f"Unknown stress family: {family}")


def build_stress_datasets(
    n_syn: int,
    grid_n: int,
    device: torch.device,
    include_picmus: bool,
) -> Tuple[torch.Tensor, Dict[str, List[dict]]]:
    das_ref = DifferentiableDAS(f_number=1.5).to(device)
    grid = make_canonical_grid(x_lim=(-0.015, 0.015), z_lim=(0.008, 0.036), nx=grid_n, nz=grid_n, device=device)

    sim = PairedOperatorSimulator(n_speckle=160, n_points=3)
    op_ref = make_probe_operator("linear_pw11_wide")
    op_lin = make_probe_operator("linear_pw5")
    op_ph = make_probe_operator("phased_fi")

    suites: Dict[str, List[dict]] = {"syn_linear_pw5": [], "syn_phased_fi": []}
    for i in range(n_syn):
        scene = sim.sample_scene(seed=9000 + i)
        y_ref = sim.render_iq(scene, op_ref, snr_db=32.0, noise_seed=90000 + i)
        with torch.no_grad():
            bf_ref = das_ref(y_ref.to(device), op_ref.to(device), grid)[0].cpu()
        y_lin = sim.render_iq(scene, op_lin, snr_db=28.0, noise_seed=(9000 + i) * 13)
        y_ph = sim.render_iq(scene, op_ph, snr_db=28.0, noise_seed=(9000 + i) * 13 + 2)
        suites["syn_linear_pw5"].append({"name": f"syn_{i:03d}", "y_src": y_lin, "th_src": op_lin, "bf_tgt": bf_ref})
        suites["syn_phased_fi"].append({"name": f"syn_{i:03d}", "y_src": y_ph, "th_src": op_ph, "bf_tgt": bf_ref})

    if include_picmus and os.path.isdir(PICMUS_ROOT):
        picmus_rf_files = [
            "database/experiments/contrast_speckle/contrast_speckle_expe_dataset_rf/contrast_speckle_expe_dataset_rf.hdf5",
            "database/experiments/resolution_distorsion/resolution_distorsion_expe_dataset_rf/resolution_distorsion_expe_dataset_rf.hdf5",
            "database/simulation/contrast_speckle/contrast_speckle_simu_dataset_rf/contrast_speckle_simu_dataset_rf.hdf5",
            "database/simulation/resolution_distorsion/resolution_distorsion_simu_dataset_rf/resolution_distorsion_simu_dataset_rf.hdf5",
            "in_vivo/carotid_cross/carotid_cross_expe_dataset_rf/carotid_cross_expe_dataset_rf.hdf5",
            "in_vivo/carotid_long/carotid_long_expe_dataset_rf/carotid_long_expe_dataset_rf.hdf5",
        ]
        pic_items = []
        for rel in picmus_rf_files:
            fp = os.path.join(PICMUS_ROOT, rel)
            if os.path.exists(fp):
                y_s, th_s = load_zea_hdf5_sample(fp, frame_idx=0, tx_indices=np.linspace(0, 74, 7, dtype=int), max_ax=768)
                y_t, th_t = load_zea_hdf5_sample(fp, frame_idx=0, tx_indices=np.arange(0, 75, 2), max_ax=768)
                with torch.no_grad():
                    bf_t = das_ref(y_t.to(device), th_t.to(device), grid)[0].cpu()
                pic_items.append({"name": os.path.basename(rel), "y_src": y_s, "th_src": th_s, "bf_tgt": bf_t})
        if pic_items:
            suites["picmus_zs"] = pic_items

    return grid, suites


STRESS_GRID: List[Tuple[str, List[str]]] = [
    ("sos_mismatch", ["-100", "-75", "-50", "-25", "0", "+25", "+50", "+75", "+100"]),
    ("elem_pos_jitter", ["0.0", "0.05", "0.10", "0.20", "0.35"]),
    ("tx_angle_jitter", ["0.0", "0.5", "1.0", "2.0", "4.0"]),
    ("elem_dropout", ["0.0", "0.10", "0.25", "0.50"]),
    ("metadata_missing", ["nominal", "default_c0_1540", "fc_plus15pct", "t0_plus2us"]),
]


@torch.no_grad()
def run_stress_suite(
    bank: Dict[str, List[Tuple[int, nn.Module]]],
    grid: torch.Tensor,
    suites: Dict[str, List[dict]],
    device: torch.device,
    ref_model: str = "AOERL_L3",
) -> Tuple[List[dict], dict]:
    rows: List[dict] = []
    paired_stats: Dict[str, dict] = {}

    for suite_name, items in suites.items():
        for family, levels in STRESS_GRID:
            for lvl_idx, lvl in enumerate(levels):
                per_model_samples: Dict[str, List[float]] = defaultdict(list)
                per_model_coh: Dict[str, List[float]] = defaultdict(list)

                # Deterministic per-sample perturbation identical across ALL models
                perturbed = []
                for s_idx, it in enumerate(items):
                    rng = np.random.default_rng(100000 + lvl_idx * 1000 + s_idx)
                    yp, thp = perturb_operator_and_iq(it["y_src"], it["th_src"], family, lvl, rng)
                    perturbed.append((yp.to(device), thp.to(device), it["bf_tgt"]))

                for m_name, seed_models in bank.items():
                    for sd, mdl in seed_models:
                        for yp_d, thp_d, bf_tgt in perturbed:
                            pred = mdl(yp_d, thp_d, grid)[0]
                            met = bf_metrics(pred, bf_tgt)
                            per_model_samples[m_name].append(met["psnr_db"])
                            per_model_coh[m_name].append(met["complex_coh"])

                ref_arr = np.array(per_model_samples.get(ref_model, []), dtype=np.float64)
                key_tag = f"{suite_name}|{family}|{lvl}"
                paired_stats[key_tag] = {}

                for m_name in bank.keys():
                    arr = np.array(per_model_samples[m_name], dtype=np.float64)
                    arr_c = np.array(per_model_coh[m_name], dtype=np.float64)
                    row = {
                        "suite": suite_name,
                        "family": family,
                        "level": lvl,
                        "model": m_name,
                        "n_evals": int(len(arr)),
                        "psnr_mean": round(float(np.mean(arr)), 4),
                        "psnr_sd": round(float(np.std(arr)), 4),
                        "coh_mean": round(float(np.mean(arr_c)), 5),
                        "coh_sd": round(float(np.std(arr_c)), 5),
                        "delta_L3_minus_m": "",
                        "wilcoxon_p": "",
                    }
                    if m_name != ref_model and len(ref_arr) >= 4:
                        # Broadcast deterministic 1-seed models across ref_model seeds if needed
                        if len(arr) != len(ref_arr) and len(ref_arr) % len(arr) == 0:
                            arr_cmp = np.tile(arr, len(ref_arr) // len(arr))
                        else:
                            arr_cmp = arr
                        if len(arr_cmp) == len(ref_arr):
                            st = paired_bootstrap_ci_and_wilcoxon(ref_arr, arr_cmp, n_resamples=1000, seed=42)
                            paired_stats[key_tag][m_name] = {k: round(v, 5) for k, v in st.items()}
                            row["delta_L3_minus_m"] = round(st["mean_diff"], 4)
                            row["wilcoxon_p"] = round(st["wilcoxon_p"], 6)
                    rows.append(row)

                l3_m = next((r["psnr_mean"] for r in rows[-len(bank):] if r["model"] == ref_model), float("nan"))
                das_m = next((r["psnr_mean"] for r in rows[-len(bank):] if r["model"] == "C1_DAS"), float("nan"))
                print(f"[{suite_name:14s}] {family:16s} lvl={lvl:16s} | L3={l3_m:.2f} vs DAS={das_m:.2f}", flush=True)

    return rows, paired_stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt_dir", default=os.environ.get("AOERL_CKPT_DIR", "checkpoints/formal_5seed"))
    ap.add_argument("--models", default=",".join(DEFAULT_STRESS_MODELS))
    ap.add_argument("--seeds", default="42,123,2025,2026,3407")
    ap.add_argument("--n_syn", type=int, default=24)
    ap.add_argument("--grid_n", type=int, default=64)
    ap.add_argument("--no_picmus", action="store_true")
    ap.add_argument("--out_dir", default="results/stage2_theta_stress")
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_names = [m.strip() for m in args.models.split(",") if m.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    bank = load_model_bank(model_names, seeds, args.ckpt_dir, device)
    print(f"THETA STRESS BENCHMARK | device={device} | models={list(bank.keys())}", flush=True)

    grid, suites = build_stress_datasets(args.n_syn, args.grid_n, device, include_picmus=not args.no_picmus)
    rows, paired_stats = run_stress_suite(bank, grid, suites, device)

    os.makedirs(args.out_dir, exist_ok=True)
    csv_path = os.path.join(args.out_dir, "theta_stress_summary.csv")
    json_path = os.path.join(args.out_dir, "theta_stress_summary.json")
    if rows:
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    with open(json_path, "w") as f:
        json.dump(
            {
                "elapsed_sec": round(time.time() - t0, 1),
                "models": list(bank.keys()),
                "seeds": seeds,
                "n_syn": args.n_syn,
                "suites": {k: len(v) for k, v in suites.items()},
                "rows": rows,
                "paired_stats_AOERL_L3_vs": paired_stats,
            },
            f,
            indent=2,
        )
    print(f"THETA_STRESS_DONE ({time.time()-t0:.1f}s) -> {csv_path}", flush=True)


if __name__ == "__main__":
    main()
