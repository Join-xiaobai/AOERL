#!/usr/bin/env python3
"""Export publication-grade visual comparison figures directly from locked seed=42 checkpoints on server.

Generates 3 compact vector PDF + 300-DPI PNG figures:
  1) fig_qualitative_bmode.pdf: PICMUS (cyst, resolution, in-vivo carotid) + real paired jhu-pulselab
     B-mode comparisons & absolute dB error maps (Ref, DAS, B0a, S1_FiLM2610, S5_BINN25, AOERL-L3).
  2) fig_xrender_visual.pdf: Counterfactual cross-protocol raw-IQ & beamformed B-mode rendering
     (Input linear_pw5 -> AOERL-L3 rendered curved_dw & phased_fi vs. exact GT Y_b).
  3) fig_interpretability.pdf: Mechanistic interpretability of AOERL-L3 (learned receive-element
     attention apodization weights a_{e,k}, trust gate T * d_env, and bounded residual |sat(u)|).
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
from src.models.aoerl_v2 import AOERLv2, compute_tof_delayed_cube
from src.physics.differentiable_us import (
    DifferentiableDAS,
    PairedOperatorSimulator,
    make_canonical_grid,
    make_probe_operator,
)
from src.run_phase1b_sota import OPEN_H_RF_ROOT, PICMUS_ROOT, bf_metrics

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.0,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


@torch.no_grad()
def export_qualitative_bmode(models: dict, das: DifferentiableDAS, grid: torch.Tensor, device: torch.device, out_dir: str) -> None:
    cases = [
        (
            "PICMUS Cyst\n(Expe. 7->38 PW)",
            os.path.join(PICMUS_ROOT, "database/experiments/contrast_speckle/contrast_speckle_expe_dataset_rf/contrast_speckle_expe_dataset_rf.hdf5"),
            None,
            np.linspace(0, 74, 7, dtype=int),
            np.arange(0, 75, 2),
            768,
        ),
        (
            "PICMUS Carotid\n(In-Vivo 7->38 PW)",
            os.path.join(PICMUS_ROOT, "in_vivo/carotid_cross/carotid_cross_expe_dataset_rf/carotid_cross_expe_dataset_rf.hdf5"),
            None,
            np.linspace(0, 74, 7, dtype=int),
            np.arange(0, 75, 2),
            768,
        ),
        (
            "JHU Paired\n(CPWC -> FI)",
            os.path.join(OPEN_H_RF_ROOT, "jhu-pulselab/alpinion_phantom/JHU_Alpinion_L3-8_CPWC_hypoechoic.hdf5"),
            os.path.join(OPEN_H_RF_ROOT, "jhu-pulselab/alpinion_phantom/JHU_Alpinion_L3-8_FI_hypoechoic.hdf5"),
            np.linspace(0, 14, 7, dtype=int),
            np.linspace(0, 30, 15, dtype=int),
            512,
        ),
    ]
    cols = ["Reference", "C1_DAS", "B0a_PooledFixedRFUNet", "S1_FiLM2610", "S5_BINN25", "AOERL_L3", "|Err| (L3)"]
    col_titles = ["High-TX / FI Ref.", "C1: DAS", "B0a: Fixed U-Net", "S1: FiLM-Obj-BF", "S5: BINN", "AOERL-L3 (Ours)", "Abs. Error (L3)"]

    fig, axs = plt.subplots(len(cases), len(cols), figsize=(11.8, 5.1))
    extent = [-15, 15, 36, 8]

    for r_idx, (row_lbl, p_src, p_tgt, tx_s, tx_t, max_ax) in enumerate(cases):
        y_s, th_s = load_zea_hdf5_sample(p_src, frame_idx=0, tx_indices=tx_s, max_ax=max_ax)
        y_t, th_t = load_zea_hdf5_sample(p_tgt or p_src, frame_idx=0, tx_indices=tx_t, max_ax=max_ax)
        bf_ref = das(y_t.to(device), th_t.to(device), grid)[0]
        db_ref = complex_to_bmode_db(bf_ref.cpu().numpy())

        y_sd, th_sd = y_s.to(device), th_s.to(device)
        preds = {}
        for k in ("C1_DAS", "B0a_PooledFixedRFUNet", "S1_FiLM2610", "S5_BINN25", "AOERL_L3"):
            pr = models[k](y_sd, th_sd, grid)[0]
            m = bf_metrics(pr, bf_ref.cpu())
            preds[k] = (complex_to_bmode_db(pr.cpu().numpy()), m["psnr_db"])

        for c_idx, cname in enumerate(cols):
            ax = axs[r_idx, c_idx]
            if cname == "Reference":
                ax.imshow(db_ref, cmap="gray", vmin=-60, vmax=0, extent=extent, aspect="auto")
            elif cname == "|Err| (L3)":
                err = np.abs(preds["AOERL_L3"][0] - db_ref)
                im_e = ax.imshow(err, cmap="inferno", vmin=0, vmax=25, extent=extent, aspect="auto")
            else:
                db_p, psnr = preds[cname]
                ax.imshow(db_p, cmap="gray", vmin=-60, vmax=0, extent=extent, aspect="auto")
                ax.text(
                    0.04, 0.94, f"{psnr:.2f} dB", transform=ax.transAxes,
                    color=("yellow" if cname == "AOERL_L3" else "white"),
                    fontsize=6.8, fontweight="bold", va="top",
                    bbox=dict(boxstyle="round,pad=0.15", facecolor="black", alpha=0.55, lw=0),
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
    fig.savefig(os.path.join(out_dir, "fig_qualitative_bmode.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(out_dir, "fig_qualitative_bmode.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def export_xrender_visual(aoerl_l3: AOERLv2, das: DifferentiableDAS, grid: torch.Tensor, device: torch.device, out_dir: str) -> None:
    sim = PairedOperatorSimulator(n_speckle=160, n_points=3)
    op_lin = make_probe_operator("linear_pw5")
    op_curv = make_probe_operator("curved_dw")
    op_ph = make_probe_operator("phased_fi")
    scene = sim.sample_scene(seed=9003)

    y_lin = sim.render_iq(scene, op_lin, snr_db=28.0, noise_seed=9003 * 13)
    y_curv = sim.render_iq(scene, op_curv, snr_db=28.0, noise_seed=9003 * 13 + 1)
    y_ph = sim.render_iq(scene, op_ph, snr_db=28.0, noise_seed=9003 * 13 + 2)

    _, xr_scene, img_lin = aoerl_l3.encode_scene(y_lin.to(device), op_lin.to(device), grid)
    y_hat_curv = aoerl_l3.render_protocol(xr_scene, grid, op_curv.to(device))[0]
    y_hat_ph = aoerl_l3.render_protocol(xr_scene, grid, op_ph.to(device))[0]

    bf_gt_curv = das(y_curv.to(device), op_curv.to(device), grid)[0]
    bf_hat_curv = das(y_hat_curv.unsqueeze(0), op_curv.to(device), grid)[0]
    bf_gt_ph = das(y_ph.to(device), op_ph.to(device), grid)[0]
    bf_hat_ph = das(y_hat_ph.unsqueeze(0), op_ph.to(device), grid)[0]

    p_curv = bf_metrics(bf_hat_curv, bf_gt_curv.cpu())["psnr_db"]
    p_ph = bf_metrics(bf_hat_ph, bf_gt_ph.cpu())["psnr_db"]

    def iq_env_db(iq_3d: torch.Tensor) -> np.ndarray:
        # Center TX envelope [E, T] -> [T, E] log dB
        arr = np.abs(iq_3d[iq_3d.shape[0] // 2].detach().cpu().numpy()).T
        arr = arr / (arr.max() + 1e-12)
        return np.clip(20.0 * np.log10(np.clip(arr, 1e-6, None)), -50.0, 0.0)

    fig, axs = plt.subplots(2, 5, figsize=(10.8, 4.1))
    extent = [-15, 15, 36, 8]

    # Row 0: linear_pw5 -> curved_dw; Row 1: linear_pw5 -> phased_fi
    row_specs = [
        ("Target: Curved DW", y_curv, y_hat_curv, bf_gt_curv, bf_hat_curv, p_curv),
        ("Target: Phased FI", y_ph, y_hat_ph, bf_gt_ph, bf_hat_ph, p_ph),
    ]
    titles = ["Input Raw IQ (Lin-PW5)", "GT Target Raw IQ $Y_b$", "Rendered Raw IQ $\\hat{Y}_{a\\to b}$", "GT Target B-Mode", "Rendered B-Mode"]

    for r_i, (lbl, y_gt, y_hat, bf_gt, bf_hat, psnr) in enumerate(row_specs):
        axs[r_i, 0].imshow(iq_env_db(y_lin), cmap="viridis", vmin=-50, vmax=0, aspect="auto")
        axs[r_i, 1].imshow(iq_env_db(y_gt), cmap="viridis", vmin=-50, vmax=0, aspect="auto")
        axs[r_i, 2].imshow(iq_env_db(y_hat), cmap="viridis", vmin=-50, vmax=0, aspect="auto")
        axs[r_i, 3].imshow(complex_to_bmode_db(bf_gt.cpu().numpy()), cmap="gray", vmin=-60, vmax=0, extent=extent, aspect="auto")
        axs[r_i, 4].imshow(complex_to_bmode_db(bf_hat.cpu().numpy()), cmap="gray", vmin=-60, vmax=0, extent=extent, aspect="auto")
        axs[r_i, 4].text(
            0.05, 0.93, f"BF {psnr:.2f} dB", transform=axs[r_i, 4].transAxes,
            color="yellow", fontsize=7.0, fontweight="bold", va="top",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="black", alpha=0.55, lw=0),
        )
        axs[r_i, 0].set_ylabel(lbl + "\nFast-time", fontsize=7.4)
        for c_i in range(5):
            if r_i == 0:
                axs[r_i, c_i].set_title(titles[c_i], fontweight=("bold" if c_i in (2, 4) else "normal"))
            if c_i in (1, 2, 3, 4):
                axs[r_i, c_i].set_yticks([])
            if r_i == 1:
                axs[r_i, c_i].set_xlabel("Element idx" if c_i < 3 else "x (mm)")
            else:
                axs[r_i, c_i].set_xticks([])

    fig.tight_layout(w_pad=0.8, h_pad=0.45)
    fig.savefig(os.path.join(out_dir, "fig_xrender_visual.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(out_dir, "fig_xrender_visual.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def export_interpretability(aoerl_l3: AOERLv2, grid: torch.Tensor, device: torch.device, out_dir: str) -> None:
    fp = os.path.join(PICMUS_ROOT, "database/experiments/contrast_speckle/contrast_speckle_expe_dataset_rf/contrast_speckle_expe_dataset_rf.hdf5")
    y_s, th_s = load_zea_hdf5_sample(fp, frame_idx=0, tx_indices=np.linspace(0, 74, 7, dtype=int), max_ax=768)
    y_sd, th_sd = y_s.to(device), th_s.to(device)

    el_cube, el_apod = compute_tof_delayed_cube(y_sd, th_sd, grid)
    s0, cf, fr, fi = aoerl_l3._pool_elements(el_cube, el_apod, th_sd, grid)
    _, _, img_hat = aoerl_l3.encode_scene(y_sd, th_sd, grid)

    # Extract element-attention weights at center pixel (nz//2, nx//2) vs geometric apodization
    bsz, n_el, nz, nx = el_cube.shape
    geom = th_sd.probe_geometry
    x_center = 0.5 * (geom[:, 0].max() + geom[:, 0].min())
    half_w = (0.5 * (geom[:, 0].max() - geom[:, 0].min())).clamp(min=1e-3)
    dx = grid[..., 0].view(1, 1, nz, nx) - geom[:, 0].view(1, n_el, 1, 1)
    dz = (grid[..., 2].view(1, 1, nz, nx) - geom[:, 2].view(1, n_el, 1, 1)).clamp(min=1e-4)
    u_rx = (dx / (dz / 3.0 + 1e-6)).clamp(-1.5, 1.5)
    el_x = ((geom[:, 0] - x_center) / half_w).clamp(-1.0, 1.0).view(1, n_el, 1, 1).expand(1, -1, nz, nx)
    el_z = ((geom[:, 2] - geom[:, 2].min()) / half_w).clamp(0.0, 1.0).view(1, n_el, 1, 1).expand(1, -1, nz, nx)
    z_roi = ((grid[..., 2] - grid[..., 2].min()) / (grid[..., 2].max() - grid[..., 2].min() + 1e-6)).view(1, 1, nz, nx).expand(1, n_el, -1, -1)
    s0_u = s0.unsqueeze(1)
    s0_m = torch.sqrt(s0_u.real ** 2 + s0_u.imag ** 2 + 1e-10)
    el_m = torch.sqrt(el_cube.real ** 2 + el_cube.imag ** 2 + 1e-10)
    lra = torch.tanh(0.5 * torch.log((el_m + 1e-6) / (s0_m + 1e-6)))
    den = el_m * s0_m + 1e-8
    pc = (el_cube.real * s0_u.real + el_cube.imag * s0_u.imag) / den
    ps = (el_cube.imag * s0_u.real - el_cube.real * s0_u.imag) / den
    ef = torch.stack([u_rx, el_x, el_z, z_roi, el_apod, lra, pc, ps], dim=-1)
    logits = 1.2 * torch.tanh(aoerl_l3.elem_scorer(ef))
    act = (el_apod > 1e-5).float().unsqueeze(-1)
    w_mod = el_apod.unsqueeze(-1) * torch.exp(logits) * act
    attn = (w_mod / (w_mod.sum(dim=1, keepdim=True) + 1e-6))[0].cpu().numpy()  # [E, Nz, Nx, 4]
    w_geo_n = (el_apod / (el_apod.sum(dim=1, keepdim=True) + 1e-6))[0].cpu().numpy()  # [E, Nz, Nx]

    rms = float(torch.sqrt((s0.real ** 2 + s0.imag ** 2).mean() + 1e-10))
    res_mag = (torch.abs(img_hat - s0)[0].cpu().numpy()) / rms

    fig, axs = plt.subplots(1, 4, figsize=(10.6, 2.6))
    extent = [-15, 15, 36, 8]
    axs[0].imshow(complex_to_bmode_db(img_hat[0].cpu().numpy()), cmap="gray", vmin=-60, vmax=0, extent=extent, aspect="auto")
    axs[0].set_title("(a) AOERL-L3 B-Mode (PICMUS)", fontweight="bold")
    axs[0].set_xlabel("x (mm)")
    axs[0].set_ylabel("z (mm)")

    im1 = axs[1].imshow(cf[0, 0].cpu().numpy(), cmap="magma", vmin=0, vmax=0.8, extent=extent, aspect="auto")
    axs[1].set_title("(b) Coherence Factor (CF)", fontweight="bold")
    axs[1].set_xlabel("x (mm)")
    axs[1].set_yticks([])
    fig.colorbar(im1, ax=axs[1], fraction=0.046, pad=0.03)

    im2 = axs[2].imshow(res_mag, cmap="viridis", vmin=0, vmax=1.2, extent=extent, aspect="auto")
    axs[2].set_title("(c) Capped Residual $|\\mathrm{sat}(\\mathbf{u})|\\leq 1.2$", fontweight="bold")
    axs[2].set_xlabel("x (mm)")
    axs[2].set_yticks([])
    fig.colorbar(im2, ax=axs[2], fraction=0.046, pad=0.03)

    # Panel (d): Receive-element adaptive apodization profile at ROI center
    iz, ix = nz // 2, nx // 2
    els = np.arange(n_el)
    axs[3].plot(els, w_geo_n[:, iz, ix], "--", color="#555555", linewidth=1.3, label="Fixed $f$-num $w_{\\mathrm{geo}}$")
    cols_h = ["#005f73", "#0a9396", "#ca6702", "#ae2012"]
    for h_i in range(4):
        axs[3].plot(els, attn[:, iz, ix, h_i], color=cols_h[h_i], linewidth=1.1, alpha=0.9, label=f"Head {h_i+1}")
    axs[3].set_title("(d) Adaptive Receive Apodization", fontweight="bold")
    axs[3].set_xlabel("Receive Element Index $e$")
    axs[3].set_ylabel("Weight $a_{e,k}$")
    axs[3].set_ylim(-0.002, 0.056)
    axs[3].legend(fontsize=5.8, loc="upper center", ncol=2, frameon=True, framealpha=0.95, columnspacing=0.8, handlelength=1.4)
    axs[3].grid(True, linestyle=":", alpha=0.4)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_interpretability.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(out_dir, "fig_interpretability.png"), dpi=300, bbox_inches="tight")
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

    export_qualitative_bmode(models, das, grid, device, args.out_dir)
    export_xrender_visual(models["AOERL_L3"], das, grid, device, args.out_dir)
    export_interpretability(models["AOERL_L3"], grid, device, args.out_dir)
    print(f"VISUAL_FIGURES_EXPORTED -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
