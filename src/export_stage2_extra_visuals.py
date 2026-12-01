#!/usr/bin/env python3
"""Export two additional visual comparison figures directly from locked seed=42 checkpoints on server.

Generates:
  1) fig_ood_clinical_bmode.{pdf,png}:
       Row 1: Real Curved Array (unc-liver abdominal wall)
       Row 2: Unseen Clinical Linear In-Vivo (waterloo-muscle bicep)
       Row 3: Unseen Clinical 2.72 MHz Phased Array (vanderbilt in-vivo)
       Columns: Ref (Dense TX), C1: DAS, B0a: Fixed U-Net, S1: FiLM-Obj-BF, S5: BINN, AOERL-L3, |Err| (L3)
  2) fig_stress_visual.{pdf,png}:
       Row 1: External PICMUS Cyst under 50% Receive-Element Dropout
       Row 2: External PICMUS In-Vivo Carotid under 50% Receive-Element Dropout
       Row 3: Held-Out Phased Array (syn_phased_fi) under +100 m/s Sound-Speed Mismatch
       Columns: Clean Target Ref, C1: DAS (Stressed), S1: FiLM (Stressed), S5: BINN (Stressed), AOERL-L3 (Stressed), |Err| (L3)
"""
from __future__ import annotations

import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.operator_schema import load_zea_hdf5_sample
from src.eval.metrics import complex_to_bmode_db
from src.eval_streaming import instantiate_model_from_ckpt
from src.eval_theta_stress import perturb_operator_and_iq as apply_perturbation
from src.physics.differentiable_us import (
    DifferentiableDAS,
    PairedOperatorSimulator,
    make_canonical_grid,
    make_probe_operator,
)
from src.run_phase1b_sota import (
    OPEN_H_RF_ROOT,
    PICMUS_ROOT,
    bf_metrics,
    load_real_pair_from_file,
)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.0,
    "axes.titlesize": 8.4,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


@torch.no_grad()
def export_ood_clinical_bmode(
    models: dict,
    das: DifferentiableDAS,
    grid: torch.Tensor,
    device: torch.device,
    out_dir: str,
) -> None:
    cases = [
        (
            "Real Curved\n(UNC Abdominal)",
            os.path.join(OPEN_H_RF_ROOT, "unc-liver/data/fullwave_abdominal_wall_1021_reg.hdf5"),
        ),
        (
            "Unseen Inst.\n(Waterloo Muscle)",
            os.path.join(OPEN_H_RF_ROOT, "waterloo-muscle/data/Acq_p13_Bicep_left_biceps_longitudinal_curled_minimal.hdf5"),
        ),
        (
            "Unseen 2.72 MHz\n(Vanderbilt Phased)",
            os.path.join(OPEN_H_RF_ROOT, "vanderbilt/data/Fundamental/118420_2_Focused_Uncoded_TX.hdf5"),
        ),
    ]
    cols = ["Reference", "C1_DAS", "B0a_PooledFixedRFUNet", "S1_FiLM2610", "S5_BINN25", "AOERL_L3", "|Err| (L3)"]
    col_titles = [
        "Dense-TX Ref.",
        "C1: DAS",
        "B0a: Fixed U-Net",
        "S1: FiLM-Obj-BF",
        "S5: BINN",
        "AOERL-L3 (Ours)",
        "Abs. Error (L3)",
    ]

    fig, axs = plt.subplots(len(cases), len(cols), figsize=(11.8, 5.15))
    extent = [-15, 15, 36, 8]

    for r_idx, (row_lbl, fp) in enumerate(cases):
        pair = load_real_pair_from_file(fp, src_tx=5, tgt_tx=15)
        assert pair is not None, f"Failed to load {fp}"
        y_s, th_s, y_t, th_t = pair
        bf_ref = das(y_t.to(device), th_t.to(device), grid)[0]
        db_ref = complex_to_bmode_db(bf_ref.cpu().numpy())

        y_sd, th_sd = y_s.to(device), th_s.to(device)
        preds = {}
        for k in ("C1_DAS", "B0a_PooledFixedRFUNet", "S1_FiLM2610", "S5_BINN25", "AOERL_L3"):
            pr = models[k](y_sd, th_sd, grid)[0]
            m = bf_metrics(pr, bf_ref.cpu())
            preds[k] = (complex_to_bmode_db(pr.cpu().numpy()), m["psnr_db"], m["complex_coh"])

        for c_idx, cname in enumerate(cols):
            ax = axs[r_idx, c_idx]
            if cname == "Reference":
                ax.imshow(db_ref, cmap="gray", vmin=-60, vmax=0, extent=extent, aspect="auto")
            elif cname == "|Err| (L3)":
                err = np.abs(preds["AOERL_L3"][0] - db_ref)
                ax.imshow(err, cmap="inferno", vmin=0, vmax=25, extent=extent, aspect="auto")
            else:
                db_p, psnr, coh = preds[cname]
                ax.imshow(db_p, cmap="gray", vmin=-60, vmax=0, extent=extent, aspect="auto")
                badge = f"{psnr:.1f} dB | c={coh:.2f}"
                ax.text(
                    0.03,
                    0.95,
                    badge,
                    transform=ax.transAxes,
                    color=("yellow" if cname == "AOERL_L3" else "white"),
                    fontsize=6.2,
                    fontweight="bold",
                    va="top",
                    bbox=dict(boxstyle="round,pad=0.14", facecolor="black", alpha=0.60, lw=0),
                )
            if r_idx == 0:
                ax.set_title(col_titles[c_idx], fontweight=("bold" if cname == "AOERL_L3" else "normal"))
            if c_idx == 0:
                ax.set_ylabel(row_lbl + "\nz (mm)", fontsize=7.2)
            else:
                ax.set_yticks([])
            if r_idx == len(cases) - 1:
                ax.set_xlabel("x (mm)")
            else:
                ax.set_xticks([])

    fig.tight_layout(w_pad=0.35, h_pad=0.4)
    fig.savefig(os.path.join(out_dir, "fig_ood_clinical_bmode.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(out_dir, "fig_ood_clinical_bmode.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def export_stress_visual(
    models: dict,
    das: DifferentiableDAS,
    grid: torch.Tensor,
    device: torch.device,
    out_dir: str,
) -> None:
    rng = np.random.default_rng(2026)

    # Case 1: PICMUS Simulated Cyst under 50% element dropout
    fp_cyst = os.path.join(
        PICMUS_ROOT,
        "database/simulation/contrast_speckle/contrast_speckle_simu_dataset_rf/contrast_speckle_simu_dataset_rf.hdf5",
    )
    y_c_s, th_c_s = load_zea_hdf5_sample(fp_cyst, frame_idx=0, tx_indices=np.linspace(0, 74, 7, dtype=int), max_ax=768)
    y_c_t, th_c_t = load_zea_hdf5_sample(fp_cyst, frame_idx=0, tx_indices=np.arange(0, 75, 2), max_ax=768)
    bf_c_ref = das(y_c_t.to(device), th_c_t.to(device), grid)[0]
    y_c_p, th_c_p = apply_perturbation(y_c_s, th_c_s, "elem_dropout", 0.50, rng)

    # Case 2: PICMUS Carotid under 50% element dropout
    fp_car = os.path.join(
        PICMUS_ROOT,
        "in_vivo/carotid_cross/carotid_cross_expe_dataset_rf/carotid_cross_expe_dataset_rf.hdf5",
    )
    y_v_s, th_v_s = load_zea_hdf5_sample(fp_car, frame_idx=0, tx_indices=np.linspace(0, 74, 7, dtype=int), max_ax=768)
    y_v_t, th_v_t = load_zea_hdf5_sample(fp_car, frame_idx=0, tx_indices=np.arange(0, 75, 2), max_ax=768)
    bf_v_ref = das(y_v_t.to(device), th_v_t.to(device), grid)[0]
    y_v_p, th_v_p = apply_perturbation(y_v_s, th_v_s, "elem_dropout", 0.50, rng)

    # Case 3: PICMUS In-Vivo Carotid Long under +100 m/s sound-speed mismatch (matched real FOV)
    fp_clong = os.path.join(
        PICMUS_ROOT,
        "in_vivo/carotid_long/carotid_long_expe_dataset_rf/carotid_long_expe_dataset_rf.hdf5",
    )
    y_l_s, th_l_s = load_zea_hdf5_sample(fp_clong, frame_idx=0, tx_indices=np.linspace(0, 74, 7, dtype=int), max_ax=768)
    y_l_t, th_l_t = load_zea_hdf5_sample(fp_clong, frame_idx=0, tx_indices=np.arange(0, 75, 2), max_ax=768)
    bf_l_ref = das(y_l_t.to(device), th_l_t.to(device), grid)[0]
    y_l_p, th_l_p = apply_perturbation(y_l_s, th_l_s, "sos_mismatch", "+100", rng)

    cases = [
        ("PICMUS Cyst\n(50% Elem. Drop)", y_c_p, th_c_p, bf_c_ref),
        ("PICMUS Carotid\n(50% Elem. Drop)", y_v_p, th_v_p, bf_v_ref),
        ("PICMUS Carotid\n($\\Delta c_0 = +100$ m/s)", y_l_p, th_l_p, bf_l_ref),
    ]

    cols = ["Reference", "C1_DAS", "S1_FiLM2610", "S5_BINN25", "AOERL_L3", "|Err| (L3)"]
    col_titles = [
        "Clean Target Ref.",
        "C1: DAS (Stressed)",
        "S1: FiLM (Stressed)",
        "S5: BINN (Stressed)",
        "AOERL-L3 (Ours)",
        "Abs. Error (L3)",
    ]

    fig, axs = plt.subplots(len(cases), len(cols), figsize=(10.6, 5.15))
    extent = [-15, 15, 36, 8]

    for r_idx, (row_lbl, y_p, th_p, bf_ref) in enumerate(cases):
        db_ref = complex_to_bmode_db(bf_ref.cpu().numpy())
        y_pd, th_pd = y_p.to(device), th_p.to(device)
        preds = {}
        for k in ("C1_DAS", "S1_FiLM2610", "S5_BINN25", "AOERL_L3"):
            pr = models[k](y_pd, th_pd, grid)[0]
            m = bf_metrics(pr, bf_ref.cpu())
            preds[k] = (complex_to_bmode_db(pr.cpu().numpy()), m["psnr_db"])

        for c_idx, cname in enumerate(cols):
            ax = axs[r_idx, c_idx]
            if cname == "Reference":
                ax.imshow(db_ref, cmap="gray", vmin=-60, vmax=0, extent=extent, aspect="auto")
            elif cname == "|Err| (L3)":
                err = np.abs(preds["AOERL_L3"][0] - db_ref)
                ax.imshow(err, cmap="inferno", vmin=0, vmax=25, extent=extent, aspect="auto")
            else:
                db_p, psnr = preds[cname]
                ax.imshow(db_p, cmap="gray", vmin=-60, vmax=0, extent=extent, aspect="auto")
                ax.text(
                    0.04,
                    0.94,
                    f"{psnr:.2f} dB",
                    transform=ax.transAxes,
                    color=("yellow" if cname == "AOERL_L3" else "white"),
                    fontsize=6.8,
                    fontweight="bold",
                    va="top",
                    bbox=dict(boxstyle="round,pad=0.15", facecolor="black", alpha=0.60, lw=0),
                )
            ax.set_ylim(30.5, 8.0)
            if r_idx == 0:
                ax.set_title(col_titles[c_idx], fontweight=("bold" if cname == "AOERL_L3" else "normal"))
            if c_idx == 0:
                ax.set_ylabel(row_lbl + "\nz (mm)", fontsize=7.2)
            else:
                ax.set_yticks([])
            if r_idx == len(cases) - 1:
                ax.set_xlabel("x (mm)")
            else:
                ax.set_xticks([])

    fig.tight_layout(w_pad=0.35, h_pad=0.4)
    fig.savefig(os.path.join(out_dir, "fig_stress_visual.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(out_dir, "fig_stress_visual.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt_dir", default=os.environ.get("AOERL_CKPT_DIR", "checkpoints/formal_5seed"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_dir", default="results/stage2_visuals")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    das = DifferentiableDAS(f_number=1.5).to(device)
    grid = make_canonical_grid(x_lim=(-0.015, 0.015), z_lim=(0.008, 0.036), nx=64, nz=64, device=device)

    models = {}
    for k in ("C1_DAS", "B0a_PooledFixedRFUNet", "S1_FiLM2610", "S5_BINN25", "AOERL_L3"):
        ckpt = None if k == "C1_DAS" else os.path.join(args.ckpt_dir, f"{k}_seed{args.seed}.pt")
        models[k] = instantiate_model_from_ckpt(k, ckpt, device)

    export_ood_clinical_bmode(models, das, grid, device, args.out_dir)
    export_stress_visual(models, das, grid, device, args.out_dir)
    print(f"EXTRA_VISUAL_FIGURES_EXPORTED -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
