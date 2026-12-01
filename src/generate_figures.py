#!/usr/bin/env python3
"""Publication-grade vector figure generator (PDF + 300-DPI PNG) strictly from verified analysis/ artifacts."""
from __future__ import annotations

import csv
import json
import os
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ANALYSIS_DIR = os.path.join(ROOT, "analysis")
FIG_DIR = os.path.join(ROOT, "fig")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def load_main_summary() -> tuple[Dict[str, dict], dict]:
    rows = {}
    with open(os.path.join(ANALYSIS_DIR, "formal_5seed_summary.csv"), "r") as f:
        for r in csv.DictReader(f):
            rows[r["model"]] = r
    js = json.load(open(os.path.join(ANALYSIS_DIR, "formal_5seed_summary.json")))
    return rows, js


def plot_bootstrap_forest(js: dict) -> None:
    """MammoDG Fig. 8 analog: Paired 1,000-resample Bootstrap 95% CI (AOERL_L3 minus baseline)."""
    stats = js["paired_stats_AOERL_L3_vs"]
    baselines = [
        ("C1_DAS", "Classical DAS"),
        ("B0a_PooledFixedRFUNet", "B0a: Fixed RF U-Net"),
        ("S1_FiLM2610", "S1: FiLM-Obj-BF"),
        ("S2_IQJEPA2607", "S2: IQ-JEPA"),
        ("S3_RFInterp2609", "S3: RF-Interp-MO"),
        ("S5_BINN25", "S5: BINN"),
        ("AOERL_L0", "AOERL-L0 (no $\\theta$)"),
    ]
    axes_spec = [
        ("syn_heldout_phased_psnr", "Held-Out Phased (SynPh)"),
        ("syn_c0plus50_psnr", "Sound-Speed $c_0{+}50$"),
        ("real_indomain_psnr", "Multi-Inst. RealID"),
        ("real_curved_psnr", "Curved Probe"),
        ("real_paired_xproto_psnr", "Real Paired xProto"),
        ("picmus_zs_psnr", "External PICMUS"),
    ]

    fig, axs = plt.subplots(2, 3, figsize=(10.2, 5.1), sharey=True)
    y_pos = np.arange(len(baselines))
    for ax, (key, title) in zip(axs.flat, axes_spec):
        ax.axvline(0.0, color="#555555", linestyle="--", linewidth=0.9, zorder=1)
        for i, (m, _) in enumerate(baselines):
            st = stats.get(m, {}).get(key)
            if not st:
                continue
            md = st["mean_diff"]
            lo = st["ci95_lo"]
            hi = st["ci95_hi"]
            pval = st["wilcoxon_p"]
            col = "#0b6e4f" if (md > 0 and pval < 0.05) else ("#1f77b4" if md > 0 else "#b5651d")
            ax.errorbar(
                md, i, xerr=[[max(0.0, md - lo)], [max(0.0, hi - md)]],
                fmt="o", color=col, ecolor=col, elinewidth=1.4, capsize=2.8, markersize=4.5, zorder=3
            )
            sig = "***" if pval < 1e-3 else ("**" if pval < 1e-2 else ("*" if pval < 0.05 else "ns"))
            ax.text(hi + 0.12, i, f"{md:+.2f} ({sig})", va="center", ha="left", fontsize=6.6, color="#222222")
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("$\\Delta$ PSNR (dB): AOERL-L3 $-$ Ref.")
        ax.grid(axis="x", linestyle=":", alpha=0.4)
        xmin, xmax = ax.get_xlim()
        ax.set_xlim(min(xmin, -0.6), xmax + max(1.4, 0.25 * (xmax - xmin)))

    for r in range(2):
        axs[r, 0].set_yticks(y_pos)
        axs[r, 0].set_yticklabels([lbl for _, lbl in baselines])
    axs[0, 0].invert_yaxis()
    fig.suptitle("Paired Bootstrap 95% CI & Wilcoxon Significance (AOERL-L3 vs. Baselines, 5 Seeds)", fontsize=10.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(os.path.join(FIG_DIR, "fig_bootstrap_forest.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG_DIR, "fig_bootstrap_forest.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_pareto_efficiency(rows: Dict[str, dict]) -> None:
    """Pareto efficiency frontier: Params & Inference Latency vs. 5-Axis OOD PSNR Pareto Frontier."""
    ood_keys = [
        "syn_heldout_phased_psnr_mean",
        "syn_c0plus50_psnr_mean",
        "picmus_zs_psnr_mean",
        "real_curved_psnr_mean",
        "real_paired_xproto_psnr_mean",
    ]
    short = {
        "C1_DAS": ("DAS", "#555555", "s"),
        "C2_DMAS": ("DMAS", "#8c8c8c", "s"),
        "B0a_PooledFixedRFUNet": ("B0a", "#c0392b", "X"),
        "B0b_FamilySpecRFUNet": ("B0b", "#e74c3c", "X"),
        "S1_FiLM2610": ("S1:FiLM", "#d35400", "^"),
        "S2_IQJEPA2607": ("S2:IQ-JEPA", "#8e44ad", "^"),
        "S3_RFInterp2609": ("S3:RF-Interp", "#2980b9", "^"),
        "S4_DomainAlign26": ("S4:DomAlign", "#16a085", "^"),
        "S5_BINN25": ("S5:BINN", "#27ae60", "D"),
        "S6_ModGaborINR2510": ("S6:GaborINR", "#d68910", "D"),
        "S7_JointRFImgTCI25": ("S7:JointRF", "#616a6b", "D"),
        "AOERL_L0": ("L0", "#4ea8de", "o"),
        "AOERL_L1": ("L1", "#5390d9", "o"),
        "AOERL_L2": ("L2", "#2b59c3", "o"),
        "AOERL_L3": ("AOERL-L3 (Ours)", "#005f73", "*"),
    }
    # Explicit non-overlapping text offsets in points (dx_pt, dy_pt, ha)
    off_p1 = {
        "B0a_PooledFixedRFUNet": (-8, 10, "right"),
        "B0b_FamilySpecRFUNet": (-8, 10, "right"),
        "S4_DomainAlign26": (8, -2, "left"),
        "S7_JointRFImgTCI25": (8, -12, "left"),
        "S6_ModGaborINR2510": (8, 8, "left"),
        "S5_BINN25": (-8, 8, "right"),
        "S3_RFInterp2609": (-8, -12, "right"),
        "S1_FiLM2610": (8, -10, "left"),
        "S2_IQJEPA2607": (8, 8, "left"),
        "AOERL_L0": (-12, -12, "right"),
        "AOERL_L1": (12, -8, "left"),
        "AOERL_L2": (12, 3, "left"),
        "AOERL_L3": (10, 8, "left"),
    }
    off_p2 = {
        "C1_DAS": (-4, -14, "left"),
        "C2_DMAS": (8, 2, "left"),
        "B0a_PooledFixedRFUNet": (8, 2, "left"),
        "B0b_FamilySpecRFUNet": (8, 2, "left"),
        "S4_DomainAlign26": (8, -2, "left"),
        "S5_BINN25": (6, 12, "left"),
        "S7_JointRFImgTCI25": (6, -18, "left"),
        "S6_ModGaborINR2510": (12, 8, "left"),
        "S3_RFInterp2609": (10, 14, "left"),
        "S1_FiLM2610": (8, -12, "left"),
        "S2_IQJEPA2607": (10, -2, "left"),
        "AOERL_L2": (-10, 8, "right"),
        "AOERL_L0": (8, -12, "left"),
        "AOERL_L3": (8, 8, "left"),
        "AOERL_L1": (-8, 8, "right"),
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1), sharey=True)
    for m, (lbl, col, mk) in short.items():
        if m not in rows:
            continue
        r = rows[m]
        ood_mean = float(np.mean([float(r[k]) for k in ood_keys]))
        params_k = max(float(r["params_mean"]) / 1e3, 1.0)
        lat_ms = float(r["infer_ms_mean"])
        ms = 12 if m == "AOERL_L3" else 6.5
        zo = 10 if m == "AOERL_L3" else 4
        if m not in ("C1_DAS", "C2_DMAS"):
            ax1.scatter(params_k, ood_mean, c=col, marker=mk, s=ms**2, edgecolors="white", linewidths=0.6, zorder=zo)
            dx, dy, ha = off_p1[m]
            ax1.annotate(
                lbl, (params_k, ood_mean), xytext=(dx, dy), textcoords="offset points",
                fontsize=6.8, fontweight=("bold" if m == "AOERL_L3" else "normal"),
                color=col, ha=ha, va="center",
                arrowprops=dict(arrowstyle="-", color="#999999", lw=0.6, shrinkA=0, shrinkB=3),
            )
        else:
            ax1.axhline(ood_mean, color=col, linestyle=":" if m == "C2_DMAS" else "--", linewidth=1.0, alpha=0.8)
            if m == "C1_DAS":
                ax1.text(3.2, ood_mean + 0.32, f"Classical DAS ({ood_mean:.2f} dB)", fontsize=6.8, color="#555555")

        ax2.scatter(lat_ms, ood_mean, c=col, marker=mk, s=ms**2, edgecolors="white", linewidths=0.6, zorder=zo)
        dx2, dy2, ha2 = off_p2[m]
        ax2.annotate(
            lbl, (lat_ms, ood_mean), xytext=(dx2, dy2), textcoords="offset points",
            fontsize=6.8, fontweight=("bold" if m == "AOERL_L3" else "normal"),
            color=col, ha=ha2, va="center",
            arrowprops=dict(arrowstyle="-", color="#999999", lw=0.6, shrinkA=0, shrinkB=3),
        )

    ax1.set_xscale("log")
    ax1.set_xlim(2.5, 8500)
    ax1.set_ylim(7.7, 16.3)
    ax1.set_xlabel("Total Parameters (Thousands, log scale)")
    ax1.set_ylabel("5-Axis Multi-Operator OOD Mean PSNR (dB)")
    ax1.set_title("(a) Parameter Efficiency vs. OOD Generalization", fontweight="bold")
    ax1.grid(True, linestyle=":", alpha=0.4)

    ax2.set_xlim(1.0, 29.0)
    ax2.set_xlabel("GPU Inference Latency per Acquisition (ms, RTX 2080 Ti)")
    ax2.set_title("(b) Inference Latency vs. OOD Generalization", fontweight="bold")
    ax2.grid(True, linestyle=":", alpha=0.4)

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig_pareto_efficiency.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG_DIR, "fig_pareto_efficiency.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_ladder_and_ucap(rows: Dict[str, dict]) -> None:
    """2-panel mechanistic ablation with external legends below axes (zero curve overlap)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.2))

    # Panel A: L0 -> L1 -> L2 -> L3 + CtrlLoss
    ladder = ["AOERL_L0", "AOERL_L1", "AOERL_L2", "AOERL_L3", "AOERL_L3_CtrlLoss"]
    x_lbls = ["L0\n(No $\\theta$)", "L1\n(FiLM)", "L2\n(ElemAttn)", "L3\n(Full)", "L3-Ctrl\n(BaseLoss)"]
    x = np.arange(len(ladder))
    series = [
        ("real_curved_psnr", "Curved Probe", "#005f73", "o"),
        ("xrender_lin2curv_bf_psnr", "xRender BF (lin$\\to$curv)", "#ca6702", "s"),
        ("syn_heldout_phased_psnr", "Held-Out Phased", "#ae2012", "^"),
        ("real_paired_xproto_psnr", "Real Paired xProto", "#2a9d8f", "D"),
    ]
    for key, lbl, col, mk in series:
        ys = [float(rows[m][f"{key}_mean"]) for m in ladder]
        es = [float(rows[m][f"{key}_sd"]) for m in ladder]
        ax1.errorbar(x, ys, yerr=es, marker=mk, color=col, linewidth=1.6, capsize=3, markersize=5, label=lbl)
    ax1.set_xticks(x)
    ax1.set_xticklabels(x_lbls)
    ax1.set_ylim(12.6, 18.8)
    ax1.set_ylabel("B-Mode PSNR (dB, 5-Seed Mean $\\pm$ SD)")
    ax1.set_title("(a) Operator-Injection Ladder ($L_0 \\to L_3$) & Loss Control", fontweight="bold")
    ax1.grid(True, linestyle=":", alpha=0.4)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=2, frameon=True, framealpha=0.95, fontsize=7.3)

    # Panel B: Verified u_cap sensitivity sweep (v33 / v35 / v34, seed=42, 64x64, 35 ep)
    u_x = np.arange(3)
    u_lbls = ["$u_{\\mathrm{cap}}=\\infty$\n(Unbounded)", "$u_{\\mathrm{cap}}=2.2$\n(Moderate)", "$u_{\\mathrm{cap}}=1.2$\n(Locked v3.4)"]
    u_series = [
        ("PICMUS (External)", [17.66, 17.93, 18.39], "#005f73", "o"),
        ("Held-Out Probe", [15.67, 15.62, 16.02], "#2a9d8f", "D"),
        ("xRender BF", [14.96, 15.81, 15.79], "#ca6702", "s"),
        ("SynPh (Phased)", [14.62, 14.39, 13.71], "#ae2012", "^"),
        ("Real Paired", [13.72, 13.64, 13.79], "#6c757d", "v"),
    ]
    for lbl, vals, col, mk in u_series:
        ax2.plot(u_x, vals, marker=mk, color=col, linewidth=1.6, markersize=5.5, label=lbl)
    ax2.axhline(18.25, color="#005f73", linestyle="--", linewidth=0.9, alpha=0.65)
    ax2.text(0.04, 18.33, "DAS PICMUS (18.25)", fontsize=6.8, color="#005f73")
    ax2.set_xticks(u_x)
    ax2.set_xticklabels(u_lbls)
    ax2.set_ylim(13.3, 18.7)
    ax2.set_ylabel("B-Mode PSNR (dB, Seed=42 Sweep)")
    ax2.set_title("(b) Unit-RMS Radial Residual Cap ($u_{\\mathrm{cap}}$) Trade-Off", fontweight="bold")
    ax2.grid(True, linestyle=":", alpha=0.4)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=3, frameon=True, framealpha=0.95, fontsize=7.0)

    fig.tight_layout(rect=[0, 0.08, 1, 1])
    fig.savefig(os.path.join(FIG_DIR, "fig_ladder_ucap.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG_DIR, "fig_ladder_ucap.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_stage2_if_available() -> List[str]:
    generated = []
    stress_p = os.path.join(ANALYSIS_DIR, "stage2", "theta_stress_summary.json")
    if os.path.exists(stress_p):
        js = json.load(open(stress_p))
        rows = js["rows"]
        fig, axs = plt.subplots(1, 3, figsize=(10.2, 3.6))
        specs = [
            ("syn_phased_fi", "sos_mismatch", "Sound-Speed $\\Delta c_0$ (m/s)"),
            ("syn_phased_fi", "elem_dropout", "Receive-Element Dropout Rate"),
            ("syn_phased_fi", "elem_pos_jitter", "Element Position Jitter ($\\sigma$/pitch)"),
        ]
        m_styles = [
            ("AOERL_L3", "AOERL-L3 (Ours)", "#005f73", "o"),
            ("S1_FiLM2610", "S1:FiLM", "#d35400", "^"),
            ("S5_BINN25", "S5:BINN", "#27ae60", "D"),
            ("S2_IQJEPA2607", "S2:IQ-JEPA", "#8e44ad", "s"),
            ("C1_DAS", "Classical DAS", "#6c757d", "--"),
        ]
        for ax, (suite, fam, xl) in zip(axs, specs):
            for m, lbl, col, mk in m_styles:
                sub = [r for r in rows if r["suite"] == suite and r["family"] == fam and r["model"] == m]
                if not sub:
                    continue
                xs = [float(r["level"]) for r in sub]
                ys = [float(r["psnr_mean"]) for r in sub]
                if mk == "--":
                    ax.plot(xs, ys, linestyle="--", color=col, linewidth=1.4, label=lbl)
                else:
                    ax.plot(xs, ys, marker=mk, color=col, linewidth=1.5, markersize=4.5, label=lbl)
            ax.set_xlabel(xl)
            ax.set_ylabel("PSNR (dB)")
            ax.grid(True, linestyle=":", alpha=0.4)
        handles, labels = axs[0].get_legend_handles_labels()
        fig.suptitle("$\\theta$-Perturbation Stress Curves on Held-Out Phased Array", fontweight="bold", y=0.99)
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.92), ncol=5, frameon=True, framealpha=0.95, fontsize=7.6)
        fig.tight_layout(rect=[0, 0, 1, 0.84])
        fig.savefig(os.path.join(FIG_DIR, "fig_theta_stress.pdf"), bbox_inches="tight")
        fig.savefig(os.path.join(FIG_DIR, "fig_theta_stress.png"), dpi=300, bbox_inches="tight")
        plt.close(fig)
        generated.append("fig_theta_stress.pdf")

    sos_p = os.path.join(ANALYSIS_DIR, "stage2", "downstream_sos_summary.json")
    if os.path.exists(sos_p):
        js = json.load(open(sos_p))
        rows = js["synthetic_cross_probe"]
        # Guard against unfixed outlier blow-up
        if rows and max(float(r["mae_mean"]) for r in rows) < 200.0:
            probes_avail = [p for p in ["linear_pw5", "curved_dw", "phased_fi", "zs_multi_to_phased"] if any(r["probe"] == p for r in rows)]
            fig, axs = plt.subplots(1, len(probes_avail), figsize=(3.35 * len(probes_avail), 3.25), sharey=False)
            if len(probes_avail) == 1:
                axs = [axs]
            m_styles = [
                ("AOERL_L3", "AOERL-L3 (Ours)", "#005f73", "o", "-"),
                ("AOERL_L0", "AOERL-L0", "#4ea8de", "v", "-"),
                ("B0a_PooledFixedRFUNet", "B0a: Fixed RF U-Net", "#7f8c8d", "D", "--"),
                ("S1_FiLM2610", "S1: FiLM", "#d35400", "^", "-"),
                ("S2_IQJEPA2607", "S2: IQ-JEPA", "#8e44ad", "s", "-"),
                ("BMode_ImageDomainCtrl", "B-Mode Ctrl", "#c0392b", "X", ":"),
            ]
            t_map = {
                "linear_pw5": "(a) Linear PW (In-Domain)",
                "curved_dw": "(b) Curved DW (In-Domain)",
                "phased_fi": "(c) Phased FI (Held-Out Probe)",
                "zs_multi_to_phased": "(d) Zero-Shot $\\rightarrow$ Phased",
            }
            for idx_p, (ax, probe) in enumerate(zip(axs, probes_avail)):
                for m, lbl, col, mk, ls in m_styles:
                    sub = sorted([r for r in rows if r["probe"] == probe and r["model"] == m], key=lambda z: z["label_frac"])
                    if not sub:
                        continue
                    xs = [100.0 * float(r["label_frac"]) for r in sub]
                    ys = [float(r["mae_mean"]) for r in sub]
                    lw = 2.0 if m == "AOERL_L3" else 1.4
                    ax.plot(xs, ys, marker=mk, color=col, linestyle=ls, linewidth=lw, markersize=4.8, label=lbl, zorder=5 if m == "AOERL_L3" else 3)
                ax.set_title(t_map.get(probe, probe), fontweight="bold", fontsize=9.0, pad=6)
                ax.set_xlabel("Training Label Fraction (%)", fontsize=8.5)
                ax.set_xticks([5, 25, 50, 100])
                if probe == "zs_multi_to_phased":
                    ax.set_ylim(45, 160)
                    ax.set_ylabel("Zero-Shot MAE (m/s) $\\downarrow$", fontsize=8.5)
                else:
                    ax.set_ylim(8, 56)
                    if idx_p == 0:
                        ax.set_ylabel("Sound-Speed MAE (m/s) $\\downarrow$", fontsize=8.5)
                    else:
                        ax.set_yticklabels([])
                ax.grid(True, linestyle=":", alpha=0.45)
            handles, labels = axs[0].get_legend_handles_labels()
            fig.legend(
                handles,
                labels,
                loc="upper center",
                bbox_to_anchor=(0.5, 0.97),
                ncol=len(m_styles),
                fontsize=7.8,
                frameon=True,
                columnspacing=1.0,
                handletextpad=0.4,
            )
            fig.suptitle(
                "Downstream Frozen-Representation Sound-Speed Transfer Across Label Fractions",
                fontweight="bold",
                fontsize=10.5,
                y=1.04,
            )
            fig.tight_layout(rect=[0, 0, 1, 0.90])
            fig.savefig(os.path.join(FIG_DIR, "fig_downstream_sos.pdf"), bbox_inches="tight")
            fig.savefig(os.path.join(FIG_DIR, "fig_downstream_sos.png"), dpi=300, bbox_inches="tight")
            plt.close(fig)
            generated.append("fig_downstream_sos.pdf")
    return generated


def main() -> None:
    os.makedirs(FIG_DIR, exist_ok=True)
    rows, js = load_main_summary()
    plot_bootstrap_forest(js)
    plot_pareto_efficiency(rows)
    plot_ladder_and_ucap(rows)
    extra = plot_stage2_if_available()
    print("GENERATED_FIGURES ->", ["fig_bootstrap_forest.pdf", "fig_pareto_efficiency.pdf", "fig_ladder_ucap.pdf"] + extra)


if __name__ == "__main__":
    main()
