#!/usr/bin/env python3
"""Merge 3-way parallel 5-seed worker outputs and rebuild master summary + paired statistics."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from collections import defaultdict
from typing import Dict, List

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.run_formal_5seed import ALL_FORMAL_MODELS, rebuild_master_outputs
from src.run_phase2_aoerl import verify_aoerlv2_symmetries


def collect_and_merge_runs(target_dir: str, extra_dirs: List[str], dry_run: bool = False) -> Dict[str, List[int]]:
    dst_runs = os.path.join(target_dir, "runs")
    os.makedirs(dst_runs, exist_ok=True)
    copied = 0
    for src_dir in extra_dirs:
        src_runs = os.path.join(src_dir, "runs")
        if not os.path.isdir(src_runs):
            continue
        for fn in sorted(os.listdir(src_runs)):
            if not fn.endswith(".json"):
                continue
            src_p = os.path.join(src_runs, fn)
            dst_p = os.path.join(dst_runs, fn)
            # Validate JSON integrity before copying
            with open(src_p, "r") as f:
                rec = json.load(f)
            if "model" not in rec or "seed" not in rec:
                raise ValueError(f"Malformed run JSON: {src_p}")
            if not dry_run:
                shutil.copy2(src_p, dst_p)
            copied += 1
    print(f"Merged/validated {copied} run JSONs from {len(extra_dirs)} worker dirs into {dst_runs}")

    found: Dict[str, List[int]] = defaultdict(list)
    for fn in sorted(os.listdir(dst_runs)):
        if fn.endswith(".json"):
            with open(os.path.join(dst_runs, fn), "r") as f:
                rec = json.load(f)
            found[rec["model"]].append(int(rec["seed"]))
    return {k: sorted(v) for k, v in found.items()}


def print_leaderboard_audit(summary_json_path: str) -> None:
    data = json.load(open(summary_json_path))
    rows = data.get("summary", [])
    stats = data.get("paired_stats_AOERL_L3_vs", {})
    cols = [
        ("SynID", "syn_indomain_psnr_mean"),
        ("SynPh", "syn_heldout_phased_psnr_mean"),
        ("c0+50", "syn_c0plus50_psnr_mean"),
        ("PICMUS", "picmus_zs_psnr_mean"),
        ("gCNR", "picmus_cyst_gcnr_mean"),
        ("RealID", "real_indomain_psnr_mean"),
        ("Curv", "real_curved_psnr_mean"),
        ("Paired", "real_paired_xproto_psnr_mean"),
        ("hProbe", "real_heldout_probe_psnr_mean"),
        ("hContrib", "real_heldout_contrib_psnr_mean"),
        ("xR_BF", "xrender_lin2curv_bf_psnr_mean"),
    ]
    header = "| Model | n | " + " | ".join(c[0] for c in cols) + " |"
    sep = "|---|---:|" + "|".join("---:" for _ in cols) + "|"
    print("\n" + header)
    print(sep)
    for r in rows:
        vals = []
        for _, key in cols:
            v = r.get(key, "")
            vals.append(f"{v:.2f}" if isinstance(v, (int, float)) else "-")
        print(f"| {r['model']} | {r['n_seeds']} | " + " | ".join(vals) + " |")

    if stats:
        print("\n=== Paired Wilcoxon / Bootstrap Summary (AOERL_L3 vs Key Baselines) ===")
        for other in ("C1_DAS", "B0a_PooledFixedRFUNet", "S1_FiLM2610", "S2_IQJEPA2607", "S3_RFInterp2609", "S5_BINN25", "AOERL_L0", "AOERL_L3_CtrlLoss"):
            if other not in stats:
                continue
            parts = []
            for sk in ("picmus_zs_psnr", "real_indomain_psnr", "real_paired_xproto_psnr", "syn_heldout_phased_psnr", "syn_c0plus50_psnr"):
                st = stats[other].get(sk)
                if st:
                    parts.append(f"{sk}={st['mean_diff']:+.2f}(p={st['wilcoxon_p']:.4g})")
            print(f"  vs {other:22s}: " + ", ".join(parts))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target_dir", default="results/formal_5seed")
    ap.add_argument(
        "--extra_dirs",
        default="results/formal_5seed_pB,results/formal_5seed_pC",
        help="Comma-separated parallel worker output directories to merge",
    )
    ap.add_argument("--seeds", default="42,123,2025,2026,3407")
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--grid_n", type=int, default=64)
    ap.add_argument("--require_complete", action="store_true", help="Exit non-zero if any of the 72 expected runs is missing")
    args = ap.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    extra_dirs = [d.strip() for d in args.extra_dirs.split(",") if d.strip()]
    found = collect_and_merge_runs(args.target_dir, extra_dirs)

    total_runs = 0
    missing = []
    for m in ALL_FORMAL_MODELS:
        expected = [seeds[0]] if m in ("C1_DAS", "C2_DMAS") else seeds
        got = set(found.get(m, []))
        total_runs += len(got)
        for sd in expected:
            if sd not in got:
                missing.append(f"{m}_seed{sd}")

    print(f"Run inventory: {total_runs}/72 present | missing={len(missing)}")
    if missing:
        print("Missing runs:", ", ".join(missing[:20]) + (" ..." if len(missing) > 20 else ""))
        if args.require_complete:
            sys.exit(2)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sym = verify_aoerlv2_symmetries(device)
    rebuild_master_outputs(args.target_dir, sym, seeds, args.epochs, args.grid_n)
    summary_json = os.path.join(args.target_dir, "formal_5seed_summary.json")
    print_leaderboard_audit(summary_json)
    print(f"\nMERGE_COMPLETE -> {os.path.join(args.target_dir, 'formal_5seed_summary.csv')}")


if __name__ == "__main__":
    main()
