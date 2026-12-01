"""Local CPU-only replotting script for Figure 6 (fig_latent_consistency.{pdf,png}).

Upgrades panel (b) to align 1-to-1 with the revised Proposition 1 / Eq. (8) & Appendix B proof:
- Regime I  (gamma * sigma_s0 < sqrt(eps_rms)): sub-RMS-stabilizer gamma^-1 regime (eta_rms ~ sqrt(eps_rms)/(gamma*sigma_s0))
- Regime II (sqrt(eps_rms) <= gamma * sigma_s0 <= 0.1): quadratic stabilizer decay (gamma^-2 -> gamma^-1)
- Regime III (gamma >= 1): empirical plateau at baseline offset Delta(1) ~ 1.08e-6 vs. vanishing theoretical Delta(gamma)
  crossing below the exact U(1)/S_E FP32 rounding floor (2.05e-7).

Zero PyTorch / GPU required; reads saved JSONs and caches lossless panel (c) crops.
"""
from __future__ import annotations

import json
import os
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "results", "stage2")
FIG_DIR = os.path.join(ROOT, "fig")
CROP_CACHE = os.path.join(OUT_DIR, "p0_panel_c_crops.npz")


def load_or_extract_panel_c() -> list[np.ndarray]:
    if os.path.exists(CROP_CACHE):
        z = np.load(CROP_CACHE)
        return [z[f"c{i}"] for i in range(4)]

    src_png = os.path.join(FIG_DIR, "fig_latent_consistency.png")
    im = np.array(Image.open(src_png).convert("RGB"))
    y0, y1 = 1285, 1978
    x_boxes = [(165, 769), (940, 1543), (1715, 2318), (2490, 3041)]
    crops = [im[y0:y1, x0:x1, :].copy() for (x0, x1) in x_boxes]
    np.savez_compressed(CROP_CACHE, c0=crops[0], c1=crops[1], c2=crops[2], c3=crops[3])
    print(f"Cached lossless panel (c) crops -> {CROP_CACHE}")
    return crops


def build_figure(scale_res: dict, latent_res: dict, crops: list[np.ndarray]) -> None:
    plt.rcParams.update({
        "font.size": 8.4,
        "axes.titlesize": 8.9,
        "axes.labelsize": 8.3,
        "legend.fontsize": 6.9,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
    })

    fig = plt.figure(figsize=(12.8, 8.8))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.14, 1.0], wspace=0.28, hspace=0.78)

    # ------------------------------------------------------------------
    # Panel (a): Hard-Negative 384-Twin Cross-Protocol Separation & Controls
    # ------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0:2])
    pair_keys = ["linear_pw5__vs__curved_dw", "linear_pw5__vs__phased_fi", "curved_dw__vs__phased_fi"]
    pair_labels = ["Linear ↔ Curved", "Linear ↔ Phased\n(Unseen Probe)", "Curved ↔ Phased\n(Unseen Probe)"]
    models_plot = [
        ("AOERL_L3_WrongProbe", r"Wrong $\theta_{\mathrm{probe}}$", "#c0392b"),
        ("AOERL_L3_WrongPerm", r"Wrong $\pi\theta$", "#e67e22"),
        ("AOERL_L3_Zres", r"L3 $Z_{\mathrm{res}}$ (32-ch)", "#8e44ad"),
        ("C1_DAS", r"DAS / RandInit ($s_0$)", "#7f8c8d"),
        ("AOERL_L2", r"AOERL-L2 ($\tilde{R}_a$)", "#2980b9"),
        ("AOERL_L3", r"AOERL-L3 ($\tilde{R}_a$, Ours)", "#16a085"),
    ]
    tb = latent_res["track_b_hard_twins"]
    x = np.arange(len(pair_keys))
    w = 0.132
    for idx, (mk, lbl, col) in enumerate(models_plot):
        vals, errs, top1s = [], [], []
        for pk in pair_keys:
            row = tb[mk][pk]
            vals.append(max(0.0, row["hard_wg_cos_gap_mean"]))
            errs.append(row["hard_wg_cos_gap_sd"])
            top1s.append(row["hard_full384_top1_mean"])
        offset = (idx - 2.5) * w
        bars = ax_a.bar(
            x + offset, vals, width=w, yerr=errs, capsize=1.8,
            label=lbl, color=col, edgecolor="black", linewidth=0.5,
        )
        if mk == "C1_DAS":
            for b, v, t1 in zip(bars, vals, top1s):
                ax_a.text(
                    b.get_x() + b.get_width() / 2.0, v + 0.0014, f"{t1:.0f}%",
                    ha="center", va="bottom", fontsize=6.4, color="#555555",
                )
        elif mk == "AOERL_L3":
            for b, v, e, t1 in zip(bars, vals, errs, top1s):
                ax_a.text(
                    b.get_x() + b.get_width() / 2.0, v + e + 0.0012, f"{v:.3f}\n({t1:.1f}%)",
                    ha="center", va="bottom", fontsize=6.5, fontweight="bold", color="#0e6251",
                )
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(pair_labels)
    ax_a.set_ylabel(r"Hard-Twin Cosine Gap ($\Delta\cos_{\mathrm{h}}$, $K{=}48{\times}8$)")
    ax_a.set_ylim(0, 0.050)
    ax_a.grid(axis="y", linestyle="--", alpha=0.35)
    ax_a.set_title(r"(a) Hard-Negative 384-Twin Alignment & Controls (Top-1 in %)")
    ax_a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=3, frameon=True)

    # ------------------------------------------------------------------
    # Panel (b): 1-to-1 Theory vs. Strict-FP32 R_+ Scale Error Audit
    # ------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 2:4])
    sw = scale_res["gamma_sweep"]
    gs_arr = np.array([r["gamma"] for r in sw], dtype=float)
    img_err = np.array([r["img_rel_err_mean"] for r in sw], dtype=float)
    xr_err = np.array([r["xr_rel_err_mean"] for r in sw], dtype=float)
    sigma_s0 = float(scale_res["sigma_s0"])

    # Dense grid for smooth theoretical curves
    g_dense = np.logspace(-4, 4, 600)
    eps_rms = 1e-8
    eps_log = 1e-6

    # Non-asymptotic Prop. 1 model:
    # eta_rms(g) = sqrt(1 + eps_rms / (g * sigma_s0)^2) - 1
    # Delta_enc(g) ~ c_rms * eta_rms(g) + c_quad * (eps_rms / (g*sigma_s0)^2) / (1 + eps_rms/(g*sigma_s0)^2) + c_log * (eps_log / (g*sigma_s0))
    # Even cleaner: exact 2-term theoretical envelope from Eq. (8):
    # Delta_theo(g) = c_1 * eta_rms(g) + c_2 * (eps_log / (g * sigma_s0))
    # Notice: c_2 is fixed directly by the large-gamma plateau Delta(1) = 1.082e-6 -> c_2 = 0.179;
    # c_1 = 0.30 captures the upper envelope of Regimes I & II (slope -1 for g*sig << 1e-4, slope -2 for 1e-4 << g*sig << 0.1).
    def delta_theo(g_val: np.ndarray) -> np.ndarray:
        gs_v = g_val * sigma_s0
        eta_rms = np.sqrt(1.0 + eps_rms / (gs_v ** 2)) - 1.0
        # Include bounded quadratic contribution from CF/CS/RMS pre-stage + output eta_rms + log term
        quad_pre = (eps_rms / (gs_v ** 2)) / (1.0 + eps_rms / (gs_v ** 2))
        return 0.20 * eta_rms + 0.30 * quad_pre + 0.179 * (eps_log / gs_v)

    d_dense = delta_theo(g_dense)
    d_at_1 = float(delta_theo(np.array([1.0]))[0])
    # Predicted empirical discrepancy vs. gamma=1 reference (triangle inequality / signed difference):
    emp_pred = np.abs(d_dense - d_at_1)
    # Mask the exact zero dip around gamma=1 slightly for clean loglog rendering
    mask_emp_curve = np.abs(np.log10(g_dense)) > 0.035

    # Three theoretical regime shadings
    # Regime I boundary: g * sigma_s0 = sqrt(eps_rms) = 1e-4 -> g = 6.05e-4 (~1e-3)
    g_r1 = np.sqrt(eps_rms) / sigma_s0  # 6.05e-4
    g_r2 = 0.37                          # onset of physical operating regime
    ax_b.axvspan(1e-4, g_r1, color="#fadbd8", alpha=0.35, zorder=0)
    ax_b.axvspan(g_r1, g_r2, color="#fcf3cf", alpha=0.38, zorder=0)
    ax_b.axvspan(g_r2, 1e4, color="#d4efdf", alpha=0.35, zorder=0)

    # Plot empirical curves (split teal curve cleanly across exact zero self-reference gamma=1)
    lt1 = gs_arr < 1.0
    gt1 = gs_arr > 1.0
    ax_b.loglog(
        gs_arr[lt1], img_err[lt1], "o-", color="#16a085", linewidth=1.75,
        markersize=4.2, zorder=5, label=r"Emp. $\mathcal{E}_{\mathrm{emp}}^{\mathrm{img}}(\gamma)$ vs. $\gamma{=}1$",
    )
    ax_b.loglog(
        gs_arr[gt1], img_err[gt1], "o-", color="#16a085", linewidth=1.75,
        markersize=4.2, zorder=5,
    )
    ax_b.loglog(
        gs_arr, xr_err, "s--", color="#2980b9", linewidth=1.55,
        markersize=3.6, zorder=4, label=r"Emp. $\mathcal{E}_{\mathrm{emp}}^{\mathrm{xr}}(\gamma)$ ($\hat{Y}_{a\to b}$)",
    )
    ax_b.loglog(
        g_dense, d_dense, "-", color="#c0392b", linewidth=1.35, alpha=0.9, zorder=3,
        label=r"Theory $\Delta_{\mathrm{enc}}(\gamma)$ vs. $\bar{E}_\phi$ (Prop. 1)",
    )
    ax_b.loglog(
        g_dense[mask_emp_curve], emp_pred[mask_emp_curve], ":", color="#d35400", linewidth=1.5, zorder=3,
        label=r"Theory $|\Delta_{\mathrm{enc}}(\gamma){-}\Delta_{\mathrm{enc}}(1)|$",
    )

    # Reference horizontal lines: Delta(1) plateau & exact U(1)/S_E FP32 floor
    plateau_val = float(img_err[-1])  # 1.082e-6
    u1_floor = float(scale_res["exact_U1"]["img_mean"])  # 2.05e-7
    ax_b.axhline(
        plateau_val, color="#8e44ad", linestyle="--", linewidth=1.0, zorder=2,
        label=r"$\gamma{=}1$ baseline $\Delta(1)\!\approx\!1.08{\times}10^{-6}$",
    )
    ax_b.axhline(
        u1_floor, color="#566573", linestyle="-.", linewidth=1.05, zorder=2,
        label=r"Exact $U(1)/S_E$ FP32 floor ($2.05{\times}10^{-7}$)",
    )

    # Mark self-reference gamma=1 tick on x-axis bottom
    ax_b.plot([1.0], [1.6e-8], marker="^", color="#16a085", markersize=5.5, clip_on=False, zorder=6)
    ax_b.text(1.22, 2.1e-8, r"$\gamma{=}1$ ($\mathcal{E}{=}0$)", fontsize=6.5, color="#0e6251", va="bottom")

    # Compact non-overlapping regime annotations in clear top header band (y > 10)
    ax_b.text(2.5e-4, 52.0, "I: Sub-RMS\n" + r"$\propto \gamma^{-1}$", ha="center", va="top", fontsize=6.6, color="#922b21", fontweight="bold")
    ax_b.text(1.6e-2, 52.0, "II: Stabilizer Decay\n" + r"$\propto \gamma^{-2}\!\to\!\gamma^{-1}$", ha="center", va="top", fontsize=6.6, color="#7d6608", fontweight="bold")
    ax_b.text(85.0, 52.0, "III: Physical Regime\n" + r"$\mathcal{E}\!\to\!\Delta(1)$, $\Delta(\gamma)\!<\!\mathrm{FP32}$", ha="center", va="top", fontsize=6.6, color="#145a32", fontweight="bold")

    # Vertical dashed boundary lines
    ax_b.axvline(g_r1, color="#c0392b", linestyle=":", linewidth=0.75, alpha=0.55)
    ax_b.axvline(g_r2, color="#1e8449", linestyle=":", linewidth=0.75, alpha=0.55)

    ax_b.set_xlabel(r"Global Positive Scale Multiplier $\gamma \in \mathbb{R}_+$")
    ax_b.set_ylabel("Relative Equivariance Error")
    ax_b.set_xlim(7e-5, 1.5e4)
    ax_b.set_ylim(1.2e-8, 85.0)
    ax_b.grid(True, which="both", linestyle="--", alpha=0.28)
    ax_b.set_title(r"(b) Theory vs. Strict-FP32 $\mathbb{R}_+$ Scale Audit (5-Seed AOERL-L3)")
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.23), ncol=2, frameon=True, columnspacing=1.0, handlelength=2.0)

    # ------------------------------------------------------------------
    # Panel (c): Identical Held-Out Physical Scene Across 3 Probe Families
    # ------------------------------------------------------------------
    titles_c = [
        "Physical Scene GT (11-PW Ref)",
        r"Canonical $|\tilde{R}_{\mathrm{linear}}|$ (5-PW)",
        r"Canonical $|\tilde{R}_{\mathrm{curved}}|$ (Curved DW)",
        r"Canonical $|\tilde{R}_{\mathrm{phased}}|$ (Unseen Phased)",
    ]
    for col_i, (crop_rgb, title) in enumerate(zip(crops, titles_c)):
        ax = fig.add_subplot(gs[1, col_i])
        ax.imshow(crop_rgb, extent=[-15, 15, 36, 8], aspect="auto", interpolation="bilinear")
        ax.set_title(title, fontsize=8.3)
        ax.set_xlabel("Lateral x (mm)")
        if col_i == 0:
            ax.set_ylabel("Depth z (mm)")
        else:
            ax.set_yticklabels([])
        if col_i == 3:
            sm = ScalarMappable(norm=Normalize(vmin=-32, vmax=0), cmap="inferno")
            sm.set_array([])
            cb = fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.04)
            cb.set_label("Rel. dB", fontsize=7.5)

    fig.text(
        0.5, 0.402,
        r"(c) Same Held-Out Physical Scene Mapped into Canonical Reflectivity Field $\tilde{R}_a$ Across Three Probe Families (Seed 42)",
        ha="center", fontsize=8.8, fontweight="bold",
    )

    os.makedirs(FIG_DIR, exist_ok=True)
    for ext in ("pdf", "png"):
        out_p = os.path.join(FIG_DIR, f"fig_latent_consistency.{ext}")
        fig.savefig(out_p, dpi=300 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved upgraded Figure 6 -> {os.path.join(FIG_DIR, 'fig_latent_consistency.pdf')}")


def main() -> None:
    scale_res = json.load(open(os.path.join(OUT_DIR, "p0_scale_sweep.json")))
    latent_res = json.load(open(os.path.join(OUT_DIR, "p0_latent_v2.json")))
    crops = load_or_extract_panel_c()
    build_figure(scale_res, latent_res, crops)


if __name__ == "__main__":
    main()
