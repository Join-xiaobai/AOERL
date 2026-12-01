#!/usr/bin/env python3
"""Generate verified LaTeX tables for Item #2 (tab_latent_consistency.tex) and
Item #3 (tab_real_paired_iq.tex + tab_real_paired_iq_perpair.tex) in both paper_en and paper_zh
directly from analysis/stage2/p0_latent_v2.json and p0_real_paired_iq_v2.json.
"""
from __future__ import annotations

import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STAGE2 = os.path.join(ROOT, "results", "stage2")


def build_latent_tables() -> None:
    with open(os.path.join(STAGE2, "p0_latent_v2.json")) as f:
        d = json.load(f)

    ta = d["track_a_standard"]
    tb = d["track_b_hard_twins"]
    pairs = ["linear_pw5__vs__curved_dw", "linear_pw5__vs__phased_fi", "curved_dw__vs__phased_fi"]

    rows_en = [
        ("C1_DAS", r"\texttt{C1\_DAS} ($s_0$ anchor)", False),
        ("RandInit_AOERL", r"\texttt{RandInit\_AOERL} (untrained)", False),
        ("AOERL_L3_WrongPerm", r"\texttt{AOERL-L3} (Wrong $\pi\theta$)", False),
        ("AOERL_L3_WrongProbe", r"\texttt{AOERL-L3} (Wrong $\theta_{\mathrm{probe}}$)", False),
        ("MIDRULE", "", False),
        ("AOERL_L0", r"\texttt{AOERL-L0} ($\tilde{R}_a$)", False),
        ("AOERL_L1", r"\texttt{AOERL-L1} ($\tilde{R}_a$)", False),
        ("AOERL_L2", r"\texttt{AOERL-L2} ($\tilde{R}_a$)", False),
        ("AOERL_L3", r"\textbf{\texttt{AOERL-L3} ($\tilde{R}_a$, Ours)}", True),
        ("MIDRULE", "", False),
        ("AOERL_L3_Zres", r"\texttt{AOERL-L3} ($Z_{\mathrm{res}}$, 32-ch res.)", False),
    ]
    rows_zh = [
        ("C1_DAS", r"\texttt{C1\_DAS}（$s_0$ 锚点）", False),
        ("RandInit_AOERL", r"\texttt{RandInit\_AOERL}（未训练）", False),
        ("AOERL_L3_WrongPerm", r"\texttt{AOERL-L3}（错配置换 $\pi\theta$）", False),
        ("AOERL_L3_WrongProbe", r"\texttt{AOERL-L3}（错配探头族）", False),
        ("MIDRULE", "", False),
        ("AOERL_L0", r"\texttt{AOERL-L0}（$\tilde{R}_a$）", False),
        ("AOERL_L1", r"\texttt{AOERL-L1}（$\tilde{R}_a$）", False),
        ("AOERL_L2", r"\texttt{AOERL-L2}（$\tilde{R}_a$）", False),
        ("AOERL_L3", r"\textbf{\texttt{AOERL-L3}（$\tilde{R}_a$，本文）}", True),
        ("MIDRULE", "", False),
        ("AOERL_L3_Zres", r"\texttt{AOERL-L3}（$Z_{\mathrm{res}}$，32通道残差）", False),
    ]

    # Precompute best among all methods per column
    all_keys = [r[0] for r in rows_en if r[0] != "MIDRULE"]
    best = {}
    for pk in pairs:
        best[(pk, "dcos")] = max(ta[k][pk]["cos_gap_mean"] for k in all_keys)
        best[(pk, "cka")] = max(ta[k][pk]["cka_mean"] for k in all_keys)
        best[(pk, "l2")] = min(ta[k][pk]["l2_ratio_mean"] for k in all_keys)
        best[(pk, "htop1")] = max(tb[k][pk]["hard_full384_top1_mean"] for k in all_keys)
        best[(pk, "hdcos")] = max(tb[k][pk]["hard_wg_cos_gap_mean"] for k in all_keys)

    def fmt(val: float, is_best: bool, spec: str) -> str:
        s = format(val, spec)
        return rf"\textbf{{{s}}}" if is_best else s

    for lang, rows, hdr_label, pair_hdrs in [
        (
            "en",
            rows_en,
            "Model / Representation",
            [
                r"Linear $\leftrightarrow$ Curved",
                r"Linear $\leftrightarrow$ Phased (Unseen)",
                r"Curved $\leftrightarrow$ Phased (Unseen)",
            ],
        ),
        (
            "zh",
            rows_zh,
            "模型 / 表征层级",
            [
                r"线阵 $\leftrightarrow$ 凸阵",
                r"线阵 $\leftrightarrow$ 相控阵（未见）",
                r"凸阵 $\leftrightarrow$ 相控阵（未见）",
            ],
        ),
    ]:
        lines = [
            r"\begin{tabular}{@{}l|ccc|cc|ccc|cc|ccc|cc@{}}",
            r"\toprule",
            rf"\multirow{{2}}{{*}}{{{hdr_label}}} & \multicolumn{{5}}{{c|}}{{{pair_hdrs[0]}}} & \multicolumn{{5}}{{c|}}{{{pair_hdrs[1]}}} & \multicolumn{{5}}{{c}}{{{pair_hdrs[2]}}} \\",
            r" & \multicolumn{3}{c}{$N{=}256$} & \multicolumn{2}{c|}{Hard-384} & \multicolumn{3}{c}{$N{=}256$} & \multicolumn{2}{c|}{Hard-384} & \multicolumn{3}{c}{$N{=}256$} & \multicolumn{2}{c}{Hard-384} \\",
            r" & $\Delta\cos\uparrow$ & CKA$\uparrow$ & $L_2\downarrow$ & Top-1$\uparrow$ & $\Delta\cos_{\mathrm{h}}\uparrow$ & $\Delta\cos\uparrow$ & CKA$\uparrow$ & $L_2\downarrow$ & Top-1$\uparrow$ & $\Delta\cos_{\mathrm{h}}\uparrow$ & $\Delta\cos\uparrow$ & CKA$\uparrow$ & $L_2\downarrow$ & Top-1$\uparrow$ & $\Delta\cos_{\mathrm{h}}\uparrow$ \\",
            r"\midrule",
        ]
        for key, label, _ in rows:
            if key == "MIDRULE":
                lines.append(r"\midrule")
                continue
            cells = [label]
            for pk in pairs:
                a = ta[key][pk]
                b = tb[key][pk]
                cells.append(fmt(a["cos_gap_mean"], abs(a["cos_gap_mean"] - best[(pk, "dcos")]) < 5e-4, ".3f"))
                cells.append(fmt(a["cka_mean"], abs(a["cka_mean"] - best[(pk, "cka")]) < 5e-4, ".3f"))
                cells.append(fmt(a["l2_ratio_mean"], abs(a["l2_ratio_mean"] - best[(pk, "l2")]) < 5e-4, ".3f"))
                top1_s = fmt(b["hard_full384_top1_mean"], abs(b["hard_full384_top1_mean"] - best[(pk, "htop1")]) < 0.05, ".1f") + r"\%"
                cells.append(top1_s)
                cells.append(fmt(b["hard_wg_cos_gap_mean"], abs(b["hard_wg_cos_gap_mean"] - best[(pk, "hdcos")]) < 5e-4, ".3f"))
            lines.append(" & ".join(cells) + r" \\")
        lines.append(r"\bottomrule")
        lines.append(r"\end{tabular}")

        out_path = os.path.join(ROOT, f"paper_{lang}", "tables", "tab_latent_consistency.tex")
        with open(out_path, "w") as f:
            f.write("\n".join(lines) + "\n")
        print(f"Wrote {out_path}")


def build_real_paired_tables() -> None:
    with open(os.path.join(STAGE2, "p0_real_paired_iq_v2.json")) as f:
        d = json.load(f)

    # Table 10 (Aggregate summary separating Re-Beamformed vs. Direct Raw-IQ + WrongTX_Rev & WrongTX_Phys)
    m_rows_en = [
        ("DAS_AnalyticalFwd", r"\texttt{DAS\_AnalyticalFwd}"),
        ("AOERL_L0", r"\texttt{AOERL-L0} (No $\theta$)"),
        ("AOERL_L1", r"\texttt{AOERL-L1} (Global FiLM)"),
        ("AOERL_L2", r"\texttt{AOERL-L2} (No $\mathcal{L}_{\mathrm{xr}}$)"),
        ("MIDRULE", ""),
        ("AOERL_L3_WrongPerm", r"\texttt{AOERL-L3} (Wrong $\pi\theta_b$)"),
        ("AOERL_L3_WrongTX_Rev", r"\texttt{AOERL-L3} (Wrong TX-Rev)"),
        ("AOERL_L3_WrongTX_Phys", r"\texttt{AOERL-L3} (Wrong TX-Phys)"),
        ("AOERL_L3", r"\textbf{\texttt{AOERL-L3} (Matched $\theta_b$, Ours)}"),
    ]
    m_rows_zh = [
        ("DAS_AnalyticalFwd", r"\texttt{DAS\_AnalyticalFwd}（解析正演）"),
        ("AOERL_L0", r"\texttt{AOERL-L0}（无 $\theta$）"),
        ("AOERL_L1", r"\texttt{AOERL-L1}（全局 FiLM）"),
        ("AOERL_L2", r"\texttt{AOERL-L2}（无 $\mathcal{L}_{\mathrm{xr}}$）"),
        ("MIDRULE", ""),
        ("AOERL_L3_WrongPerm", r"\texttt{AOERL-L3}（错配置换 $\pi\theta_b$）"),
        ("AOERL_L3_WrongTX_Rev", r"\texttt{AOERL-L3}（反转 TX 对照）"),
        ("AOERL_L3_WrongTX_Phys", r"\texttt{AOERL-L3}（物理错配 TX）"),
        ("AOERL_L3", r"\textbf{\texttt{AOERL-L3}（匹配 $\theta_b$，本文）}"),
    ]

    for lang, rows, h1, h_rebf, h_raw, c_hdr in [
        (
            "en",
            m_rows_en,
            "Method / Target Control",
            r"Re-Beamformed Image Fidelity ($\mathrm{DAS}(\hat{Y}_{a\to b},\theta_b)$)",
            r"Direct Raw-IQ Channel Metrics (ROI Window)",
            r" & All-8 PSNR$\uparrow$ & SSIM$\uparrow$ & Fwd$\uparrow$ & Rev$\uparrow$ & Prof.\,$r\uparrow$ & Env.\,$r\uparrow$ & Act.\,$r\uparrow$ & Coh.\,$\uparrow$ & PerTX\,$\uparrow$ \\",
        ),
        (
            "zh",
            m_rows_zh,
            "方法 / 目标算子对照",
            r"重聚焦闭环图像保真度（$\mathrm{DAS}(\hat{Y}_{a\to b},\theta_b)$）",
            r"原始通道 IQ 直接指标（ROI 窗）",
            r" & 全8对 PSNR$\uparrow$ & SSIM$\uparrow$ & 正向$\uparrow$ & 反向$\uparrow$ & 轮廓$r\uparrow$ & 包络$r\uparrow$ & 激活$r\uparrow$ & 全局相干$\uparrow$ & 逐线相干$\uparrow$ \\",
        ),
    ]:
        lines = [
            r"\begin{tabular}{@{}l|cccc|ccccc@{}}",
            r"\toprule",
            rf"\multirow{{2}}{{*}}{{{h1}}} & \multicolumn{{4}}{{c|}}{{{h_rebf}}} & \multicolumn{{5}}{{c}}{{{h_raw}}} \\",
            c_hdr,
            r"\midrule",
        ]
        for mk, lbl in rows:
            if mk == "MIDRULE":
                lines.append(r"\midrule")
                continue
            a = d["methods"][mk]["all8"]
            f4 = d["methods"][mk]["forward4"]
            r4 = d["methods"][mk]["reverse4"]
            b = (mk == "AOERL_L3")
            def w(s: str) -> str:
                return rf"\textbf{{{s}}}" if b else s
            cells = [
                lbl,
                w(f"{a['rebf_psnr_db_mean']:.2f}$\\pm${a['rebf_psnr_db_sd']:.2f}"),
                w(f"{a['rebf_ssim_mean']:.3f}$\\pm${a['rebf_ssim_sd']:.3f}"),
                w(f"{f4['rebf_psnr_db_mean']:.2f}"),
                w(f"{r4['rebf_psnr_db_mean']:.2f}"),
                w(f"{a['iq_profile_corr_mean']:.3f}"),
                f"{a['iq_env_corr_aligned_mean']:.3f}",
                f"{a['iq_env_corr_active_mask_mean']:.3f}",
                f"{a['iq_coh_aligned_mean']:.4f}",
                f"{a['iq_coh_pertx_phase_mean']:.4f}",
            ]
            lines.append(" & ".join(cells) + r" \\")
        lines.append(r"\bottomrule")
        lines.append(r"\end{tabular}")
        out_path = os.path.join(ROOT, f"paper_{lang}", "tables", "tab_real_paired_iq.tex")
        with open(out_path, "w") as f:
            f.write("\n".join(lines) + "\n")
        print(f"Wrote {out_path}")

    # Table 10b (All 8 Individual Hardware Pairs Breakdown)
    pair_labels_en = [
        ("oslo_TheGB_CPWC2FI", r"Oslo L7-4 (\texttt{CPWC}$\to$\texttt{FI})"),
        ("oslo_TheGB_DW2FI", r"Oslo L7-4 (\texttt{DW}$\to$\texttt{FI})"),
        ("jhu_hyperechoic_CPWC2FI", r"JHU L3-8 Hyper (\texttt{CPWC}$\to$\texttt{FI})"),
        ("jhu_hypoechoic_CPWC2FI", r"JHU L3-8 Hypo (\texttt{CPWC}$\to$\texttt{FI})"),
        ("oslo_TheGB_FI2CPWC", r"Oslo L7-4 (\texttt{FI}$\to$\texttt{CPWC})"),
        ("oslo_TheGB_FI2DW", r"Oslo L7-4 (\texttt{FI}$\to$\texttt{DW})$^\dagger$"),
        ("jhu_hyperechoic_FI2CPWC", r"JHU L3-8 Hyper (\texttt{FI}$\to$\texttt{CPWC})"),
        ("jhu_hypoechoic_FI2CPWC", r"JHU L3-8 Hypo (\texttt{FI}$\to$\texttt{CPWC})"),
    ]
    pair_labels_zh = [
        ("oslo_TheGB_CPWC2FI", r"Oslo L7-4（\texttt{CPWC}$\to$\texttt{FI}）"),
        ("oslo_TheGB_DW2FI", r"Oslo L7-4（\texttt{DW}$\to$\texttt{FI}）"),
        ("jhu_hyperechoic_CPWC2FI", r"JHU L3-8 高回声（\texttt{CPWC}$\to$\texttt{FI}）"),
        ("jhu_hypoechoic_CPWC2FI", r"JHU L3-8 低回声（\texttt{CPWC}$\to$\texttt{FI}）"),
        ("oslo_TheGB_FI2CPWC", r"Oslo L7-4（\texttt{FI}$\to$\texttt{CPWC}）"),
        ("oslo_TheGB_FI2DW", r"Oslo L7-4（\texttt{FI}$\to$\texttt{DW}）$^\dagger$"),
        ("jhu_hyperechoic_FI2CPWC", r"JHU L3-8 高回声（\texttt{FI}$\to$\texttt{CPWC}）"),
        ("jhu_hypoechoic_FI2CPWC", r"JHU L3-8 低回声（\texttt{FI}$\to$\texttt{CPWC}）"),
    ]

    for lang, plabels, h_pair, h_rebf, h_raw, c_hdr in [
        (
            "en",
            pair_labels_en,
            "Real Hardware Pair",
            r"Re-Beamformed PSNR (dB)",
            r"AOERL-L3 Raw-IQ Diagnostics",
            r" & Act.\,Ap. & \textbf{L3} & DAS-Fwd & WTX-Rev & WTX-Phys & WPerm & Prof.\,$r$ & Env.\,$r$ (Act.) & Coh. (PerTX) \\",
        ),
        (
            "zh",
            pair_labels_zh,
            "真实硬件跨协议配对",
            r"重聚焦 PSNR (dB)",
            r"AOERL-L3 原始 IQ 诊断",
            r" & 激活孔径 & \textbf{L3} & 解析DAS & 反转TX & 物理错TX & 错置换 & 轮廓$r$ & 包络$r$（激活） & 相干（逐线） \\",
        ),
    ]:
        lines = [
            r"\begin{tabular}{@{}lc|ccccc|ccc@{}}",
            r"\toprule",
            rf"\multirow{{2}}{{*}}{{{h_pair}}} & & \multicolumn{{5}}{{c|}}{{{h_rebf}}} & \multicolumn{{3}}{{c}}{{{h_raw}}} \\",
            c_hdr,
            r"\midrule",
        ]
        for idx, (pk, lbl) in enumerate(plabels):
            if idx == 4:
                lines.append(r"\midrule")
            pp = d["per_pair"][pk]
            l3 = pp["AOERL_L3"]
            das = pp["DAS_AnalyticalFwd"]
            wtr = pp["AOERL_L3_WrongTX_Rev"]
            wtp = pp["AOERL_L3_WrongTX_Phys"]
            wp = pp["AOERL_L3_WrongPerm"]
            act_pct = f"{l3['scanner_active_aperture_frac_mean']*100:.1f}" + r"\%"
            cells = [
                lbl,
                act_pct,
                rf"\textbf{{{l3['rebf_psnr_db_mean']:.2f}}}",
                f"{das['rebf_psnr_db_mean']:.2f}",
                f"{wtr['rebf_psnr_db_mean']:.2f}",
                f"{wtp['rebf_psnr_db_mean']:.2f}",
                f"{wp['rebf_psnr_db_mean']:.2f}",
                f"{l3['iq_profile_corr_mean']:+.3f}",
                f"{l3['iq_env_corr_aligned_mean']:+.3f} ({l3['iq_env_corr_active_mask_mean']:+.3f})",
                f"{l3['iq_coh_aligned_mean']:.4f} ({l3['iq_coh_pertx_phase_mean']:.4f})",
            ]
            lines.append(" & ".join(cells) + r" \\")
        lines.append(r"\bottomrule")
        lines.append(r"\end{tabular}")
        out_path = os.path.join(ROOT, f"paper_{lang}", "tables", "tab_real_paired_iq_perpair.tex")
        with open(out_path, "w") as f:
            f.write("\n".join(lines) + "\n")
        print(f"Wrote {out_path}")


if __name__ == "__main__":
    build_latent_tables()
    build_real_paired_tables()
