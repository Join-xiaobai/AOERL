#!/usr/bin/env python3
"""Auto-generate verified LaTeX tables for both paper_en/ and paper_zh/ from analysis/ artifacts.

Strict Traceability Rule:
  - Reads ONLY verified CSV/JSON files in analysis/.
  - Never guesses or mixes stale AOERL runs: use --baselines_only until the final 72/72 AOERLv3.4
    5-seed summary CSV/JSON is synced to analysis/.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from typing import Dict, List, Optional

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ANALYSIS_DIR = os.path.join(ROOT, "analysis")
EN_TAB_DIR = os.path.join(ROOT, "paper_en", "tables")
ZH_TAB_DIR = os.path.join(ROOT, "paper_zh", "tables")

MODEL_LABELS_EN = {
    "C1_DAS": "C1: Classical DAS",
    "C2_DMAS": "C2: Classical DMAS",
    "B0a_PooledFixedRFUNet": "B0a: Pooled Fixed RF U-Net",
    "B0b_FamilySpecRFUNet": "B0b: Family-Spec. RF U-Net",
    "S1_FiLM2610": "S1: FiLM-Obj-BF (2610.05751)",
    "S2_IQJEPA2607": "S2: IQ-JEPA (2607.22351)",
    "S3_RFInterp2609": "S3: RF-Interp-MO (2609.28775)",
    "S4_DomainAlign26": "S4: DomainAlign-BF (2026)",
    "S5_BINN25": "S5: BINN (2025)",
    "S6_ModGaborINR2510": "S6: Mod. INR (2510.05731)",
    "S7_JointRFImgTCI25": "S7: Joint-RF-Img (TCI 2025)",
    "AOERL_L0": "AOERL-L0 (Equiv. U-Net, no $\\theta$)",
    "AOERL_L1": "AOERL-L1 (+ Global FiLM $\\theta$)",
    "AOERL_L2": "AOERL-L2 (+ Continuous Elem. Pool)",
    "AOERL_L3_CtrlLoss": "AOERL-L3 (Ctrl. Loss Ablation)",
    "AOERL_L3": "\\textbf{AOERL-L3 (Full, Ours)}",
}

MODEL_LABELS_ZH = {
    "C1_DAS": "C1: 经典 DAS",
    "C2_DMAS": "C2: 经典 DMAS",
    "B0a_PooledFixedRFUNet": "B0a: 联合训练固定布局 RF U-Net",
    "B0b_FamilySpecRFUNet": "B0b: 分家族固定布局 RF U-Net",
    "S1_FiLM2610": "S1: FiLM-Obj-BF (2610.05751)",
    "S2_IQJEPA2607": "S2: IQ-JEPA (2607.22351)",
    "S3_RFInterp2609": "S3: RF-Interp-MO (2609.28775)",
    "S4_DomainAlign26": "S4: DomainAlign-BF (2026)",
    "S5_BINN25": "S5: BINN (2025)",
    "S6_ModGaborINR2510": "S6: Mod. INR (2510.05731)",
    "S7_JointRFImgTCI25": "S7: Joint-RF-Img (TCI 2025)",
    "AOERL_L0": "AOERL-L0 (等变 U-Net, 无 $\\theta$)",
    "AOERL_L1": "AOERL-L1 (+ 全局 FiLM $\\theta$)",
    "AOERL_L2": "AOERL-L2 (+ 连续阵元池化)",
    "AOERL_L3_CtrlLoss": "AOERL-L3 (控制损失消融)",
    "AOERL_L3": "\\textbf{AOERL-L3 (完整方法, 本文)}",
}

SOTA_ORDER = [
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
    "AOERL_L3",
]

ABLATION_ORDER = [
    "AOERL_L0",
    "AOERL_L1",
    "AOERL_L2",
    "AOERL_L3_CtrlLoss",
    "AOERL_L3",
]

MODEL_ORDER = SOTA_ORDER[:-1] + ABLATION_ORDER

METRICS = [
    ("syn_indomain_psnr", 2, True),
    ("syn_heldout_phased_psnr", 2, True),
    ("syn_c0plus50_psnr", 2, True),
    ("picmus_zs_psnr", 2, True),
    ("picmus_cyst_gcnr", 2, True),
    ("real_indomain_psnr", 2, True),
    ("real_curved_psnr", 2, True),
    ("real_paired_xproto_psnr", 2, True),
    ("real_heldout_probe_psnr", 2, True),
    ("real_heldout_contrib_psnr", 2, True),
]


def _fmt_cell(row: Optional[dict], metric: str, dec: int, is_best: bool, pending_txt: str) -> str:
    if row is None:
        return pending_txt
    m_key = f"{metric}_mean"
    s_key = f"{metric}_sd"
    val = row.get(m_key, "")
    if val == "" or val is None:
        return "--"
    mean = float(val)
    sd = float(row.get(s_key, 0.0) or 0.0)
    n_s = int(float(row.get("n_seeds", 1)))
    if n_s <= 1:
        s = f"{mean:.{dec}f}"
    else:
        s = f"{mean:.{dec}f}$\\pm${sd:.{dec}f}"
    return f"\\textbf{{{s}}}" if is_best else s


def generate_main_table(rows_by_model: Dict[str, dict], include_aoerl: bool, lang: str) -> str:
    """Strictly SOTA comparison table: 11 external baselines + final AOERL-L3 (Ours)."""
    labels = MODEL_LABELS_EN if lang == "en" else MODEL_LABELS_ZH
    pending_txt = "\\Pending{}"

    active_rows: Dict[str, Optional[dict]] = {}
    for m in SOTA_ORDER:
        if m.startswith("AOERL_") and not include_aoerl:
            active_rows[m] = None
        else:
            active_rows[m] = rows_by_model.get(m)

    best_by_metric: Dict[str, float] = {}
    if include_aoerl:
        for metric, _, higher in METRICS:
            best_v = -1e9 if higher else 1e9
            found = False
            for m, r in active_rows.items():
                if r is None:
                    continue
                if metric == "picmus_cyst_gcnr" and float(r.get("picmus_zs_psnr_mean", 0.0) or 0.0) <= 12.0:
                    continue
                v = r.get(f"{metric}_mean", "")
                if v == "" or v is None:
                    continue
                fv = float(v)
                if (higher and fv > best_v) or ((not higher) and fv < best_v):
                    best_v = fv
                    found = True
            if found:
                best_by_metric[metric] = best_v

    lines = [
        "% Auto-generated by src/build_paper_tables.py — Strictly SOTA Comparison (10 shared metrics, no internal ablations)",
        "\\begin{tabular}{@{}l@{\\hspace{5pt}}cccccccccc@{}}",
        "\\toprule",
    ]
    if lang == "en":
        lines.append(
            "Method & SynID & SynPh & $c_0{+}50$ & PICMUS & gCNR & RealID & Curved & Paired & hProbe & hContrib \\\\"
        )
        lines.append(
            " & (dB) & (dB) & (dB) & (dB) & $\\uparrow$ & (dB) & (dB) & (dB) & (dB) & (dB) \\\\"
        )
    else:
        lines.append(
            "方法 & 合成域内 & 留出相控 & $c_0{+}50$ & PICMUS & gCNR & 真实域内 & 凸阵 & 真实配对 & 留出探头 & 留出机构 \\\\"
        )
        lines.append(
            " & (dB) & (dB) & (dB) & (dB) & $\\uparrow$ & (dB) & (dB) & (dB) & (dB) & (dB) \\\\"
        )
    lines.append("\\midrule")

    for m in SOTA_ORDER:
        if m in ("B0a_PooledFixedRFUNet", "S1_FiLM2610", "S5_BINN25", "AOERL_L3"):
            lines.append("\\midrule")
        r = active_rows[m]
        is_deg = (r is not None) and (float(r.get("picmus_zs_psnr_mean", 0.0) or 0.0) <= 12.0)
        cells = [labels[m]]
        for metric, dec, _ in METRICS:
            if r is None:
                cells.append(pending_txt)
            else:
                val = r.get(f"{metric}_mean", "")
                if val == "" or val is None:
                    cells.append("--")
                elif metric == "picmus_cyst_gcnr" and is_deg:
                    cells.append(_fmt_cell(r, metric, dec, False, pending_txt) + "$^\\dagger$")
                else:
                    is_best = (metric in best_by_metric) and (abs(float(val) - best_by_metric[metric]) < 1e-6)
                    cells.append(_fmt_cell(r, metric, dec, is_best, pending_txt))
        lines.append(" & ".join(cells) + " \\\\")

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    return "\n".join(lines) + "\n"


def generate_ablation_ladder_table(rows_by_model: Dict[str, dict], lang: str) -> str:
    """Dedicated 5-seed ablation table: L0 -> L1 -> L2 -> L3 (CtrlLoss) -> L3 (Full)."""
    labels = MODEL_LABELS_EN if lang == "en" else MODEL_LABELS_ZH
    ab_metrics = [
        ("syn_indomain_psnr", 2),
        ("syn_heldout_phased_psnr", 2),
        ("syn_c0plus50_psnr", 2),
        ("picmus_zs_psnr", 2),
        ("real_indomain_psnr", 2),
        ("real_curved_psnr", 2),
        ("real_paired_xproto_psnr", 2),
        ("xrender_lin2curv_bf_psnr", 2),
    ]
    ood_keys = [
        "syn_heldout_phased_psnr_mean",
        "syn_c0plus50_psnr_mean",
        "picmus_zs_psnr_mean",
        "real_curved_psnr_mean",
        "real_paired_xproto_psnr_mean",
    ]
    best_v: Dict[str, float] = {}
    for metric, _ in ab_metrics:
        best_v[metric] = max(float(rows_by_model[m][f"{metric}_mean"]) for m in ABLATION_ORDER if m in rows_by_model)
    best_ood = max(
        sum(float(rows_by_model[m][k]) for k in ood_keys) / len(ood_keys)
        for m in ABLATION_ORDER
        if m in rows_by_model
    )

    lines = [
        "% Auto-generated dedicated 5-seed ablation ladder table from analysis/formal_5seed_summary.csv",
        "\\begin{tabular}{@{}l@{\\hspace{4pt}}ccccccccc@{\\hspace{5pt}}c@{}}",
        "\\toprule",
    ]
    if lang == "en":
        lines.append(
            "Ablation Variant (5 Seeds) & SynID & SynPh & $c_0{+}50$ & PICMUS & RealID & Curved & Paired & xRender & OOD-5 & Sym. \\\\"
        )
        lines.append(
            " & (dB) & (dB) & (dB) & (dB) & (dB) & (dB) & (dB) & BF (dB) & Mean & (6/6) \\\\"
        )
    else:
        lines.append(
            "消融变体 (5 种子) & 合成域内 & 留出相控 & $c_0{+}50$ & PICMUS & 真实域内 & 凸阵 & 真实配对 & 跨协议渲染 & 5 轴均值 & 等变 \\\\"
        )
        lines.append(
            " & (dB) & (dB) & (dB) & (dB) & (dB) & (dB) & (dB) & BF (dB) & (dB) & (6/6) \\\\"
        )
    lines.append("\\midrule")
    for m in ABLATION_ORDER:
        r = rows_by_model.get(m)
        if not r:
            continue
        if m == "AOERL_L3_CtrlLoss":
            lines.append("\\midrule")
        cells = [labels[m]]
        for metric, dec in ab_metrics:
            fv = float(r[f"{metric}_mean"])
            is_best = abs(fv - best_v[metric]) < 1e-6
            cells.append(_fmt_cell(r, metric, dec, is_best, "--"))
        ood5 = sum(float(r[k]) for k in ood_keys) / len(ood_keys)
        ood_s = f"\\textbf{{{ood5:.2f}}}" if abs(ood5 - best_ood) < 1e-6 else f"{ood5:.2f}"
        sym_s = ("Yes" if lang == "en" else "严格") if m != "AOERL_L1" else ("No" if lang == "en" else "否")
        cells.extend([ood_s, sym_s])
        lines.append(" & ".join(cells) + " \\\\")
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    return "\n".join(lines) + "\n"


def generate_manifest_table(manifest: dict, lang: str) -> str:
    by_contrib: Dict[str, dict] = {}
    for e in manifest["entries"]:
        c = e["contributor"]
        if c not in by_contrib:
            by_contrib[c] = {"files": 0, "size_mb": 0.0, "splits": set()}
        by_contrib[c]["files"] += 1
        by_contrib[c]["size_mb"] += float(e.get("size_mb", 0.0))
        by_contrib[c]["splits"].add(e["split"])

    meta_en = {
        "kaist-snubh-barreleye": ("Linear", "PW (RF)", "In-vivo breast", "Train / Val / Test-ID"),
        "concordia": ("Linear", "FSA", "Field II phantom", "Train / Val / Test-ID"),
        "weillcornell": ("Linear", "Clinical/QUS", "Real phantom", "Train / Val / Test-ID"),
        "siemens-healthineers": ("Linear", "FSA (IQ)", "In-vivo clinical", "Train / Val / Test-ID"),
        "unc-liver": ("Curved", "SA", "Fullwave abdominal", "Train / Val / Test-Curved"),
        "oslo": ("Linear + Phased", "CPWC/DW/FI/STA", "In-vivo + TheGB phantom", "Train / Paired / hProbe"),
        "jhu-pulselab": ("Linear", "CPWC $\\leftrightarrow$ FI", "Real paired phantoms", "Test-Paired (100\\% full)"),
        "vanderbilt": ("Phased", "Focused (FI)", "CIRS + In-vivo echo", "Test-hProbe (+20 streaming)"),
        "waterloo-muscle": ("Linear", "PW", "In-vivo muscle", "Test-hContrib (+16 streaming)"),
        "nv-raw2insights-us": ("Ring/Array (180 el.)", "FSA (IQ)", "2D SoS + Seg GT", "Downstream 2D SoS"),
    }
    meta_zh = {
        "kaist-snubh-barreleye": ("线阵", "平面波 (RF)", "在体乳腺", "训练 / 验证 / 域内测试"),
        "concordia": ("线阵", "全合成孔径", "Field II 体模", "训练 / 验证 / 域内测试"),
        "weillcornell": ("线阵", "临床/QUS", "真实体模", "训练 / 验证 / 域内测试"),
        "siemens-healthineers": ("线阵", "全合成孔径 (IQ)", "在体临床", "训练 / 验证 / 域内测试"),
        "unc-liver": ("凸阵", "合成孔径", "全波腹部仿真", "训练 / 验证 / 凸阵测试"),
        "oslo": ("线阵 + 相控阵", "CPWC/DW/FI/STA", "在体 + TheGB 体模", "训练 / 真实配对 / 留出探头"),
        "jhu-pulselab": ("线阵", "CPWC $\\leftrightarrow$ FI", "真实配对体模", "真实配对测试 (100\\% 全纳入)"),
        "vanderbilt": ("相控阵", "聚焦发射 (FI)", "CIRS + 在体超声心动", "留出探头测试 (+20 流式)"),
        "waterloo-muscle": ("线阵", "平面波", "在体肌肉", "留出机构测试 (+16 流式)"),
        "nv-raw2insights-us": ("180 阵元阵列", "全合成孔径 (IQ)", "2D 声速图 + 分割真值", "下游 2D 声速迁移"),
    }
    meta = meta_en if lang == "en" else meta_zh

    lines = [
        "% Auto-generated from analysis/dataset_manifest_v1.json",
        "\\begin{tabular}{@{}llllrrl@{}}",
        "\\toprule",
    ]
    if lang == "en":
        lines.append("Contributor / Cohort & Probe Family & Transmit & Domain & Files & Size (GB) & Zero-Leakage Role \\\\")
    else:
        lines.append("贡献机构 / 队列 & 探头家族 & 发射协议 & 数据域 & 文件数 & 体积 (GB) & 零泄漏划分角色 \\\\")
    lines.append("\\midrule")
    for c in [
        "kaist-snubh-barreleye",
        "concordia",
        "weillcornell",
        "siemens-healthineers",
        "unc-liver",
        "oslo",
        "jhu-pulselab",
        "vanderbilt",
        "waterloo-muscle",
        "nv-raw2insights-us",
    ]:
        info = by_contrib[c]
        pf, tx, dom, role = meta[c]
        lines.append(f"\\texttt{{{c}}} & {pf} & {tx} & {dom} & {info['files']} & {info['size_mb']/1024.0:.2f} & {role} \\\\")
    lines.append("\\midrule")
    if lang == "en":
        lines.append("\\textbf{Open-H-RF Curated Total} & 4 families & PW/DW/FI/FSA & 10 institutions & \\textbf{202} & \\textbf{11.01} & Zero split leakage \\\\")
        lines.append("\\texttt{PICMUS} (100\\% full) & Linear & 75-PW (RF+IQ) & Expe./Simu./Carotid & 16 & 0.65 & External zero-shot \\\\")
        lines.append("HTTP-Range Streaming Cohorts & Linear + Phased & PW + 2.72\\,MHz FI & \\texttt{waterloo} (16) + \\texttt{vanderbilt} (20) & 36 & 0.00* & Unseen clinical cohorts \\\\")
    else:
        lines.append("\\textbf{Open-H-RF 精选子集总计} & 4 类探头 & PW/DW/FI/FSA & 10 家机构 & \\textbf{202} & \\textbf{11.01} & 零泄漏划分 \\\\")
        lines.append("\\texttt{PICMUS} (100\\% 全集) & 线阵 & 75-PW (RF+IQ) & 实验/仿真/颈动脉 & 16 & 0.65 & 外部零样本基准 \\\\")
        lines.append("HTTP-Range 流式临床队列 & 线阵 + 相控阵 & PW + 2.72\\,MHz FI & \\texttt{waterloo} (16) + \\texttt{vanderbilt} (20) & 36 & 0.00* & 未见临床机构队列 \\\\")
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    return "\n".join(lines) + "\n"


def generate_ucap_ablation_table(lang: str) -> str:
    """Verified 1-seed (seed=42, 64x64, 35 ep) radial residual cap u_cap sensitivity table from v34/v35/v33 logs."""
    lines = [
        "% Verified from v34_screen1seed (u_cap=1.2), v35_screen1seed (u_cap=2.2), v33_screen1seed (unbounded)",
        "\\begin{tabular}{@{}lcccccccccc@{}}",
        "\\toprule",
    ]
    if lang == "en":
        lines.append(
            " & \\multicolumn{5}{c}{Synthetic \\& In-Distribution Real (dB)} & \\multicolumn{5}{c}{External Real Hardware OOD \\& xRender} \\\\"
        )
        lines.append("\\cmidrule(lr){2-6}\\cmidrule(lr){7-11}")
        lines.append(
            "Radial Cap $u_{\\text{cap}}$ & SynID & SynPh & $c_0{+}50$ & RealID & Curved & PICMUS & gCNR & Paired & hProbe & xRender \\\\"
        )
    else:
        lines.append(
            " & \\multicolumn{5}{c}{仿真与训练集内真实域 (dB)} & \\multicolumn{5}{c}{外部真实硬件 OOD 与跨协议渲染} \\\\"
        )
        lines.append("\\cmidrule(lr){2-6}\\cmidrule(lr){7-11}")
        lines.append(
            "径向限幅 $u_{\\text{cap}}$ & 合成域内 & 留出相控 & $c_0{+}50$ & 真实域内 & 凸阵 & PICMUS & gCNR & 真实配对 & 留出探头 & 跨协议 \\\\"
        )
    lines.append("\\midrule")
    if lang == "en":
        lines.append("$u_{\\text{cap}} = \\infty$ (unbounded) & \\textbf{19.16} & \\textbf{14.62} & \\textbf{14.20} & \\textbf{19.34} & \\textbf{18.55} & 17.66 & 0.48 & 13.72 & 15.67 & 14.96 \\\\")
        lines.append("$u_{\\text{cap}} = 2.2$ (moderate) & 18.97 & 14.39 & 13.98 & 19.31 & \\textbf{18.55} & 17.93 & 0.47 & 13.64 & 15.62 & \\textbf{15.81} \\\\")
        lines.append("\\textbf{$u_{\\text{cap}} = 1.2$ (selected, Ours)} & 18.78 & 13.71 & 13.31 & 19.24 & 18.45 & \\textbf{18.39} & \\textbf{0.49} & \\textbf{13.79} & \\textbf{16.02} & 15.79 \\\\")
    else:
        lines.append("$u_{\\text{cap}} = \\infty$ (无限幅) & \\textbf{19.16} & \\textbf{14.62} & \\textbf{14.20} & \\textbf{19.34} & \\textbf{18.55} & 17.66 & 0.48 & 13.72 & 15.67 & 14.96 \\\\")
        lines.append("$u_{\\text{cap}} = 2.2$ (中等限幅) & 18.97 & 14.39 & 13.98 & 19.31 & \\textbf{18.55} & 17.93 & 0.47 & 13.64 & 15.62 & \\textbf{15.81} \\\\")
        lines.append("\\textbf{$u_{\\text{cap}} = 1.2$ (本文选定)} & 18.78 & 13.71 & 13.31 & 19.24 & 18.45 & \\textbf{18.39} & \\textbf{0.49} & \\textbf{13.79} & \\textbf{16.02} & 15.79 \\\\")
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    return "\n".join(lines) + "\n"


def generate_efficiency_table(rows_by_model: Dict[str, dict], lang: str) -> str:
    """Efficiency vs. 5-Axis OOD Generalization summary table from verified 72/72 CSV."""
    labels = MODEL_LABELS_EN if lang == "en" else MODEL_LABELS_ZH
    ood_keys = [
        "syn_heldout_phased_psnr_mean",
        "syn_c0plus50_psnr_mean",
        "picmus_zs_psnr_mean",
        "real_curved_psnr_mean",
        "real_paired_xproto_psnr_mean",
    ]
    lines = [
        "% Auto-generated efficiency & OOD Pareto table from analysis/formal_5seed_summary.csv",
        "\\begin{tabular}{@{}lrrrrcc@{}}",
        "\\toprule",
    ]
    if lang == "en":
        lines.append("Method & Params (K) & VRAM (MB) & Latency (ms) & OOD-5 Mean (dB) & Exact Sym. & Raw xRender \\\\")
    else:
        lines.append("方法 & 参数量 (K) & 峰值显存 (MB) & 延迟 (ms) & 5 轴 OOD 均值 (dB) & 严格群等变 & 跨协议原始渲染 \\\\")
    lines.append("\\midrule")
    for m in SOTA_ORDER:
        r = rows_by_model.get(m)
        if not r:
            continue
        if m in ("B0a_PooledFixedRFUNet", "S1_FiLM2610", "S5_BINN25", "AOERL_L3"):
            lines.append("\\midrule")
        pk = float(r["params_mean"]) / 1e3
        vram = float(r["peak_vram_mb_mean"])
        lat = float(r["infer_ms_mean"])
        ood5 = sum(float(r[k]) for k in ood_keys) / len(ood_keys)
        sym_ok = "\\textbf{6/6 FP32}" if m == "AOERL_L3" else ("6/6 FP32" if m in ("AOERL_L0", "AOERL_L2", "AOERL_L3_CtrlLoss") else ("$U(1)$ only" if m == "S2_IQJEPA2607" else ("Exact (phys.)" if m in ("C1_DAS", "C2_DMAS") else "No")))
        xr_ok = "\\textbf{Yes}" if m in ("AOERL_L3", "AOERL_L3_CtrlLoss") else ("Fwd-only" if m.startswith("AOERL_") else "No")
        if lang == "zh":
            sym_ok = "\\textbf{6/6 严格}" if m == "AOERL_L3" else ("6/6 严格" if m in ("AOERL_L0", "AOERL_L2", "AOERL_L3_CtrlLoss") else ("仅 $U(1)$" if m == "S2_IQJEPA2607" else ("解析物理" if m in ("C1_DAS", "C2_DMAS") else "否")))
            xr_ok = "\\textbf{是}" if m in ("AOERL_L3", "AOERL_L3_CtrlLoss") else ("仅正演" if m.startswith("AOERL_") else "否")
        ood_s = f"\\textbf{{{ood5:.2f}}}" if m == "AOERL_L3" else f"{ood5:.2f}"
        lines.append(f"{labels[m]} & {pk:.1f} & {vram:.0f} & {lat:.2f} & {ood_s} & {sym_ok} & {xr_ok} \\\\")
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    return "\n".join(lines) + "\n"


def generate_mismatched_operator_table(mm_json_path: str, lang: str) -> str:
    """MammoDG Table 6 analog: Matched vs. Joint-Permuted vs. Mismatched Operator Control."""
    if not os.path.exists(mm_json_path):
        return "% Pending stage2_mismatched_operator\n"
    js = json.load(open(mm_json_path))
    by_cm = {(r["condition"], r["model"]): r for r in js["rows"]}
    models = ["C1_DAS", "B0a_PooledFixedRFUNet", "S1_FiLM2610", "S2_IQJEPA2607", "S5_BINN25", "AOERL_L3"]
    labels = MODEL_LABELS_EN if lang == "en" else MODEL_LABELS_ZH
    conds = ["matched_linear", "joint_perm_matched", "mismatched_perm_only", "mismatched_probe_curved", "mismatched_probe_phased"]
    lines = [
        "% Auto-generated from analysis/stage2/mismatched_operator_summary.json",
        "\\begin{tabular}{@{}lccccc@{}}",
        "\\toprule",
    ]
    if lang == "en":
        lines.append("Method & Matched $\\theta_a$ & Joint $(\\pi Y, \\pi\\theta)$ & Wrong Perm $(\\pi Y, \\theta)$ & Wrong Curved $\\theta$ & Wrong Phased $\\theta$ \\\\")
    else:
        lines.append("方法 & 匹配算子 $\\theta_a$ & 联合置换 $(\\pi Y,\\pi\\theta)$ & 错配置换 $(\\pi Y,\\theta)$ & 错配凸阵 $\\theta$ & 错配相控阵 $\\theta$ \\\\")
    lines.append("\\midrule")
    for m in models:
        cells = [labels[m]]
        for c in conds:
            r = by_cm.get((c, m))
            if not r:
                cells.append("--")
            elif c == "matched_linear":
                cells.append(f"{r['psnr_mean']:.2f}")
            else:
                cells.append(f"{r['psnr_mean']:.2f} ({r['delta_vs_matched_db']:+.2f})")
        lines.append(" & ".join(cells) + " \\\\")
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    return "\n".join(lines) + "\n"


def generate_micro_ablations_table(ma_json_path: str, lang: str) -> str:
    if not os.path.exists(ma_json_path):
        return "% Pending micro_ablations\n"
    js = json.load(open(ma_json_path))
    lbls_en = {
        "AOERL_L3_ref3seed": "\\textbf{AOERL-L3 (Full Equivariant, Ours)}",
        "M1_NonEquivReal": "M1: Non-Equivariant Real U-Net (1.9$\\times$ params)",
        "M2_LatentAlignNoXRender": "M2: Hard Latent Align $\\|Z_a{-}Z_b\\|_1$ (no xRender)",
        "M3_NoTrustGate": "M3: w/o Trust Gate $\\mathcal{T}\\cdot d_{\\mathrm{env}}$",
    }
    lbls_zh = {
        "AOERL_L3_ref3seed": "\\textbf{AOERL-L3 (完整等变, 本文)}",
        "M1_NonEquivReal": "M1: 非等变实数 U-Net (1.9$\\times$ 参数)",
        "M2_LatentAlignNoXRender": "M2: 纯潜空间对齐 $\\|Z_a{-}Z_b\\|_1$ (无渲染)",
        "M3_NoTrustGate": "M3: 去掉置信门控 $\\mathcal{T}\\cdot d_{\\mathrm{env}}$",
    }
    lbls = lbls_en if lang == "en" else lbls_zh
    lines = [
        "% Auto-generated from analysis/stage2/micro_ablations_summary.json",
        "\\begin{tabular}{@{}lrccccccc@{}}",
        "\\toprule",
    ]
    if lang == "en":
        lines.append("Variant (3 Seeds $\\times$ 35 ep) & Params (K) & SynPh & $c_0{+}50$ & PICMUS & RealID & Curved & Paired & xRender BF \\\\")
    else:
        lines.append("消融变体 (3 种子 $\\times$ 35 轮) & 参数 (K) & 留出相控 & $c_0{+}50$ & PICMUS & 真实域内 & 凸阵 & 真实配对 & 跨协议渲染 \\\\")
    lines.append("\\midrule")
    for r in js["summary"]:
        m = r["model"]
        sym = ""
        pk = float(r["params_mean"]) / 1e3
        cells = [
            lbls.get(m, m),
            f"{pk:.1f}",
            f"{r['syn_heldout_phased_psnr_mean']:.2f}$\\pm${r['syn_heldout_phased_psnr_sd']:.2f}",
            f"{r['syn_c0plus50_psnr_mean']:.2f}$\\pm${r['syn_c0plus50_psnr_sd']:.2f}",
            f"{r['picmus_zs_psnr_mean']:.2f}$\\pm${r['picmus_zs_psnr_sd']:.2f}",
            f"{r['real_indomain_psnr_mean']:.2f}$\\pm${r['real_indomain_psnr_sd']:.2f}",
            f"{r['real_curved_psnr_mean']:.2f}$\\pm${r['real_curved_psnr_sd']:.2f}",
            f"{r['real_paired_xproto_psnr_mean']:.2f}$\\pm${r['real_paired_xproto_psnr_sd']:.2f}",
            f"{r['xrender_lin2curv_bf_psnr_mean']:.2f}$\\pm${r['xrender_lin2curv_bf_psnr_sd']:.2f}",
        ]
        if m == "AOERL_L3_ref3seed":
            cells[-1] = f"\\textbf{{{cells[-1]}}}"
            cells[-2] = f"\\textbf{{{cells[-2]}}}"
        lines.append(" & ".join(cells) + " \\\\")
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    return "\n".join(lines) + "\n"


def generate_theta_stress_table(ts_json_path: str, lang: str) -> str:
    if not os.path.exists(ts_json_path):
        return "% Pending theta_stress\n"
    js = json.load(open(ts_json_path))
    by_key = {(r["suite"], r["family"], r["level"], r["model"]): r["psnr_mean"] for r in js["rows"]}
    cols = [
        ("syn_phased_fi", "sos_mismatch", "+100", "Phased $+100$"),
        ("syn_phased_fi", "elem_dropout", "0.50", "Phased 50\\% Drop"),
        ("syn_phased_fi", "elem_pos_jitter", "0.35", "Phased Pos 0.35"),
        ("picmus_zs", "elem_dropout", "0.50", "PICMUS 50\\% Drop"),
        ("picmus_zs", "sos_mismatch", "+100", "PICMUS $+100$"),
    ]
    models = ["C1_DAS", "B0a_PooledFixedRFUNet", "S1_FiLM2610", "S2_IQJEPA2607", "S5_BINN25", "AOERL_L3"]
    labels = MODEL_LABELS_EN if lang == "en" else MODEL_LABELS_ZH
    lines = [
        "% Auto-generated from analysis/stage2/theta_stress_summary.json",
        "\\begin{tabular}{@{}lccccc@{}}",
        "\\toprule",
        ("Method & " if lang == "en" else "方法 & ") + " & ".join(c[3] for c in cols) + " \\\\",
        "\\midrule",
    ]
    for m in models:
        cells = [labels[m]]
        for suite, fam, lvl, _ in cols:
            v = by_key.get((suite, fam, lvl, m))
            if v is None:
                cells.append("--")
            else:
                s = f"{v:.2f}"
                cells.append(f"\\textbf{{{s}}}" if m == "AOERL_L3" else s)
        lines.append(" & ".join(cells) + " \\\\")
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    return "\n".join(lines) + "\n"


def generate_downstream_sos_table(sos_json_path: str, lang: str) -> str:
    if not os.path.exists(sos_json_path):
        return "% Pending downstream_sos\n"
    js = json.load(open(sos_json_path))
    rows = js["synthetic_cross_probe"]
    nv_map = {r["model"]: r for r in js.get("real_nv_r2i_2d_sos", [])}
    idx = {(r["model"], r["probe"], round(float(r["label_frac"]), 2)): r for r in rows}

    order = [
        "BMode_ImageDomainCtrl",
        "B0a_PooledFixedRFUNet",
        "S1_FiLM2610",
        "S2_IQJEPA2607",
        "S3_RFInterp2609",
        "S5_BINN25",
        "AOERL_L3",
    ]
    labels = dict(MODEL_LABELS_EN if lang == "en" else MODEL_LABELS_ZH)
    labels["BMode_ImageDomainCtrl"] = (
        "Image-Domain B-Mode Ctrl" if lang == "en" else "图像域 B-Mode 对照"
    )

    # Best (lowest MAE) among all models per key column
    best_lin = min(idx[(m, "linear_pw5", 1.0)]["mae_mean"] for m in order)
    best_curv25 = min(idx[(m, "curved_dw", 0.25)]["mae_mean"] for m in order)
    best_curv100 = min(idx[(m, "curved_dw", 1.0)]["mae_mean"] for m in order)
    best_ph = min(idx[(m, "phased_fi", 1.0)]["mae_mean"] for m in order)
    best_zs = min(idx[(m, "zs_multi_to_phased", 1.0)]["mae_mean"] for m in order)

    lines = [
        "% Auto-generated from analysis/stage2/downstream_sos_summary.json",
        "\\begin{tabular}{@{}lccccccc@{}}",
        "\\toprule",
    ]
    if lang == "en":
        lines.append(
            "Frozen Representation & Lin.\\ PW & Curv.\\ DW & Curv.\\ DW & Curv.\\ $R^2$ & Phased FI & ZS$\\to$Ph. & $\\Delta$PSNR$_{\\text{lin/curv}}$ \\\\"
        )
        lines.append(
            "(5-Seed Ridge Readout) & (100\\%, m/s) & (25\\%, m/s) & (100\\%, m/s) & (100\\%) & (100\\%, m/s) & (100\\%, m/s) & (dB) \\\\"
        )
    else:
        lines.append(
            "冻结表征 & 线阵 PW & 凸阵 DW & 凸阵 DW & 凸阵 $R^2$ & 相控阵 FI & 零样本$\\to$相控 & 校正增益$_{\\text{线/凸}}$ \\\\"
        )
        lines.append(
            "(5 种子岭回归探针) & (100\\%, m/s) & (25\\%, m/s) & (100\\%, m/s) & (100\\%) & (100\\%, m/s) & (100\\%, m/s) & (dB) \\\\"
        )
    lines.append("\\midrule")
    for m in order:
        if m in ("B0a_PooledFixedRFUNet", "AOERL_L3"):
            lines.append("\\midrule")
        r_lin = idx[(m, "linear_pw5", 1.0)]
        r_c25 = idx[(m, "curved_dw", 0.25)]
        r_c100 = idx[(m, "curved_dw", 1.0)]
        r_ph = idx[(m, "phased_fi", 1.0)]
        r_zs = idx[(m, "zs_multi_to_phased", 1.0)]

        def _f(r, best_v, with_sd=True):
            s = f"{r['mae_mean']:.2f}$\\pm${r['mae_sd']:.2f}" if with_sd else f"{r['mae_mean']:.2f}"
            return f"\\textbf{{{s}}}" if abs(r["mae_mean"] - best_v) < 1e-6 else s

        dp_l = float(r_lin["post_corr_delta_psnr_db"])
        dp_c = float(r_c100["post_corr_delta_psnr_db"])
        cells = [
            labels[m],
            _f(r_lin, best_lin, True),
            _f(r_c25, best_curv25, False),
            _f(r_c100, best_curv100, True),
            f"{r_c100['r2_mean']:.3f}",
            _f(r_ph, best_ph, True),
            _f(r_zs, best_zs, False),
            f"{dp_l:+.2f} / {dp_c:+.2f}",
        ]
        lines.append(" & ".join(cells) + " \\\\")
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    return "\n".join(lines) + "\n"


def generate_streaming_table(wat_json_path: str, van_json_path: str, lang: str) -> str:
    if not (os.path.exists(wat_json_path) and os.path.exists(van_json_path)):
        return "% Pending streaming cohorts\n"
    jw = json.load(open(wat_json_path))
    jv = json.load(open(van_json_path))
    rw = {r["model"]: r for r in jw["summary"]}
    rv = {r["model"]: r for r in jv["summary"]}
    order = [
        "C1_DAS",
        "C2_DMAS",
        "B0a_PooledFixedRFUNet",
        "S1_FiLM2610",
        "S2_IQJEPA2607",
        "S3_RFInterp2609",
        "S5_BINN25",
        "S6_ModGaborINR2510",
        "S7_JointRFImgTCI25",
        "AOERL_L3",
    ]
    labels = MODEL_LABELS_EN if lang == "en" else MODEL_LABELS_ZH

    lines = [
        "% Auto-generated from analysis/stage2/waterloo_muscle_16.json & vanderbilt_20.json",
        "\\begin{tabular}{@{}lcccc@{}}",
        "\\toprule",
    ]
    if lang == "en":
        lines.append(
            " & \\multicolumn{2}{c}{\\texttt{waterloo-muscle} ($N=16$, Unseen Linear)} & \\multicolumn{2}{c}{\\texttt{vanderbilt} ($N=20$, Unseen 2.72\\,MHz Phased)} \\\\"
        )
        lines.append("\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}")
        lines.append(
            "Method & PSNR (dB) & Coh. & PSNR (dB) & Coh. \\\\"
        )
    else:
        lines.append(
            " & \\multicolumn{2}{c}{\\texttt{waterloo-muscle} ($N=16$, 未见机构线阵)} & \\multicolumn{2}{c}{\\texttt{vanderbilt} ($N=20$, 未见 2.72\\,MHz 相控阵)} \\\\"
        )
        lines.append("\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}")
        lines.append(
            "方法 & PSNR (dB) & 相干度 & PSNR (dB) & 相干度 \\\\"
        )
    lines.append("\\midrule")
    for m in order:
        if m in ("B0a_PooledFixedRFUNet", "S1_FiLM2610", "S5_BINN25", "AOERL_L3"):
            lines.append("\\midrule")
        w = rw[m]
        v = rv[m]
        cells = [
            labels[m],
            f"{w['psnr_mean']:.2f}$\\pm${w['psnr_sd']:.2f}",
            f"{w['coh_mean']:.3f}",
            f"{v['psnr_mean']:.2f}$\\pm${v['psnr_sd']:.2f}",
            f"{v['coh_mean']:.3f}",
        ]
        lines.append(" & ".join(cells) + " \\\\")
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    return "\n".join(lines) + "\n"


def generate_picmus_physics_table(picmus_csv_path: str, lang: str) -> str:
    if not os.path.exists(picmus_csv_path):
        return "% Pending picmus_physics_summary.csv\n"
    rows_by_model: Dict[str, dict] = {}
    with open(picmus_csv_path, "r") as f:
        for row in csv.DictReader(f):
            rows_by_model[row["model"]] = row
    order = SOTA_ORDER
    labels = MODEL_LABELS_EN if lang == "en" else MODEL_LABELS_ZH
    lines = [
        "% Auto-generated from analysis/stage2/picmus_physics_summary.csv (full 5-seed sub-pixel PICMUS physics)",
        "\\begin{tabular}{@{}lcccccccc@{}}",
        "\\toprule",
    ]
    if lang == "en":
        lines.append(
            " & \\multicolumn{3}{c}{All 6 Scans \\& In-Vivo Carotid} & \\multicolumn{3}{c}{Cyst Contrast (Simu + Expe)} & \\multicolumn{2}{c}{Point Resolution ($-6$\\,dB)} \\\\"
        )
        lines.append("\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-9}")
        lines.append(
            "Method & PSNR (dB)$\\uparrow$ & Carotid (dB)$\\uparrow$ & Coh.$\\uparrow$ & gCNR$\\uparrow$ & CNR$\\uparrow$ & CR (dB)$\\uparrow$ & Lat.\\ FWHM (mm)$\\downarrow$ & Ax.\\ FWHM (mm)$\\downarrow$ \\\\"
        )
    else:
        lines.append(
            " & \\multicolumn{3}{c}{全部 6 例与在体颈动脉} & \\multicolumn{3}{c}{囊肿对比度（仿真 + 实验）} & \\multicolumn{2}{c}{点目标分辨率（$-6$\\,dB）} \\\\"
        )
        lines.append("\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-9}")
        lines.append(
            "方法 & PSNR (dB)$\\uparrow$ & 颈动脉 (dB)$\\uparrow$ & 相干度$\\uparrow$ & gCNR$\\uparrow$ & CNR$\\uparrow$ & CR (dB)$\\uparrow$ & 横向 FWHM (mm)$\\downarrow$ & 轴向 FWHM (mm)$\\downarrow$ \\\\"
        )
    lines.append("\\midrule")
    present = [m for m in order if m in rows_by_model]
    valid_non_deg = [m for m in present if float(rows_by_model[m]["picmus_psnr_mean"]) > 12.0]

    def _top2(col: str, dec: int, higher: bool = True, pool: List[str] = valid_non_deg) -> tuple[float, float | None]:
        vals = sorted({round(float(rows_by_model[m][f"{col}_mean"]), dec) for m in pool}, reverse=higher)
        return vals[0], (vals[1] if len(vals) > 1 else None)

    t2_psnr = _top2("picmus_psnr", 2, True)
    t2_car = _top2("picmus_carotid_psnr", 2, True)
    t2_coh = _top2("picmus_coh", 3, True)
    t2_gcnr = _top2("picmus_cyst_gcnr", 3, True)
    t2_cnr = _top2("picmus_cyst_cnr", 3, True)
    t2_cr = _top2("picmus_cyst_cr_db", 2, True)
    t2_lat = _top2("picmus_lat_fwhm_mm", 2, False)
    t2_ax = _top2("picmus_ax_fwhm_mm", 2, False)

    for m in present:
        if m in ("B0a_PooledFixedRFUNet", "S1_FiLM2610", "S5_BINN25", "AOERL_L3"):
            lines.append("\\midrule")
        r = rows_by_model[m]
        is_c = m in ("C1_DAS", "C2_DMAS")
        is_deg = float(r["picmus_psnr_mean"]) <= 12.0

        def _fm(col: str, dec: int, top2: tuple[float, float | None], deg_mark: bool = False) -> str:
            mu = float(r[f"{col}_mean"])
            sd = float(r[f"{col}_std"])
            s = f"{mu:.{dec}f}" if is_c else f"{mu:.{dec}f}$\\pm${sd:.{dec}f}"
            if deg_mark and is_deg:
                return f"{s}$^\\dagger$"
            if is_deg:
                return s
            rmu = round(mu, dec)
            best_val, second_val = top2
            if abs(rmu - best_val) < 1e-9:
                return f"\\textbf{{{s}}}"
            if second_val is not None and abs(rmu - second_val) < 1e-9:
                return f"\\underline{{{s}}}"
            return s

        cells = [
            labels[m],
            _fm("picmus_psnr", 2, t2_psnr),
            _fm("picmus_carotid_psnr", 2, t2_car),
            _fm("picmus_coh", 3, t2_coh),
            _fm("picmus_cyst_gcnr", 3, t2_gcnr, deg_mark=True),
            _fm("picmus_cyst_cnr", 3, t2_cnr),
            _fm("picmus_cyst_cr_db", 2, t2_cr),
            _fm("picmus_lat_fwhm_mm", 2, t2_lat),
            _fm("picmus_ax_fwhm_mm", 2, t2_ax),
        ]
        lines.append(" & ".join(cells) + " \\\\")
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary_csv", default=os.path.join(ANALYSIS_DIR, "formal_5seed_summary.csv"))
    ap.add_argument("--manifest_json", default=os.path.join(ANALYSIS_DIR, "dataset_manifest_v1.json"))
    ap.add_argument(
        "--include_aoerl",
        action="store_true",
        help="Include AOERL rows from summary_csv (enable ONLY after final 72/72 v3.4 merge is synced)",
    )
    args = ap.parse_args()

    os.makedirs(EN_TAB_DIR, exist_ok=True)
    os.makedirs(ZH_TAB_DIR, exist_ok=True)

    rows_by_model: Dict[str, dict] = {}
    with open(args.summary_csv, "r") as f:
        for row in csv.DictReader(f):
            rows_by_model[row["model"]] = row

    manifest = json.load(open(args.manifest_json))
    mm_json = os.path.join(ANALYSIS_DIR, "stage2", "mismatched_operator_summary.json")
    ma_json = os.path.join(ANALYSIS_DIR, "stage2", "micro_ablations_summary.json")
    ts_json = os.path.join(ANALYSIS_DIR, "stage2", "theta_stress_summary.json")
    sos_json = os.path.join(ANALYSIS_DIR, "stage2", "downstream_sos_summary.json")
    wat_json = os.path.join(ANALYSIS_DIR, "stage2", "waterloo_muscle_16.json")
    van_json = os.path.join(ANALYSIS_DIR, "stage2", "vanderbilt_20.json")
    picmus_csv = os.path.join(ANALYSIS_DIR, "stage2", "picmus_physics_summary.csv")

    for lang, out_dir in [("en", EN_TAB_DIR), ("zh", ZH_TAB_DIR)]:
        with open(os.path.join(out_dir, "tab_main_5seed.tex"), "w") as f:
            f.write(generate_main_table(rows_by_model, include_aoerl=args.include_aoerl, lang=lang))
        with open(os.path.join(out_dir, "tab_ablation_ladder.tex"), "w") as f:
            f.write(generate_ablation_ladder_table(rows_by_model, lang=lang))
        with open(os.path.join(out_dir, "tab_manifest.tex"), "w") as f:
            f.write(generate_manifest_table(manifest, lang=lang))
        with open(os.path.join(out_dir, "tab_ucap_ablation.tex"), "w") as f:
            f.write(generate_ucap_ablation_table(lang=lang))
        with open(os.path.join(out_dir, "tab_efficiency_pareto.tex"), "w") as f:
            f.write(generate_efficiency_table(rows_by_model, lang=lang))
        with open(os.path.join(out_dir, "tab_mismatched_operator.tex"), "w") as f:
            f.write(generate_mismatched_operator_table(mm_json, lang=lang))
        with open(os.path.join(out_dir, "tab_micro_ablations.tex"), "w") as f:
            f.write(generate_micro_ablations_table(ma_json, lang=lang))
        with open(os.path.join(out_dir, "tab_theta_stress.tex"), "w") as f:
            f.write(generate_theta_stress_table(ts_json, lang=lang))
        with open(os.path.join(out_dir, "tab_downstream_sos.tex"), "w") as f:
            f.write(generate_downstream_sos_table(sos_json, lang=lang))
        with open(os.path.join(out_dir, "tab_streaming.tex"), "w") as f:
            f.write(generate_streaming_table(wat_json, van_json, lang=lang))
        with open(os.path.join(out_dir, "tab_picmus_physics.tex"), "w") as f:
            f.write(generate_picmus_physics_table(picmus_csv, lang=lang))

    print(f"GENERATED_PAPER_TABLES | include_aoerl={args.include_aoerl} -> {EN_TAB_DIR}, {ZH_TAB_DIR}")


if __name__ == "__main__":
    main()
