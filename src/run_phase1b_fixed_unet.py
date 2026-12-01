#!/usr/bin/env python3
"""Phase 1B Batch 2: Fixed-Layout RF U-Net Controls (B0a Pooled + B0b Family-Specific).

Uses the EXACT same zero-leakage splits, seeds (42, 123, 2026), epochs (18), loss, and evaluation
protocol as src/run_phase1b_sota.py, then merges B0a and B0b cleanly into sota_leaderboard.{csv,json}.
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import os
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.baselines.fixed_rf_unet import FixedLayoutRFUNet
from src.eval.metrics import compute_gcnr
from src.run_phase1b_sota import (
    bf_metrics,
    complex_img_loss,
    evaluate_one_model,
    prepare_benchmarks,
    train_one_model,
)


def _real_family(contrib: str) -> str:
    if contrib in ("kaist-snubh-barreleye", "weillcornell", "oslo"):
        return "linear_pw"
    if contrib in ("siemens-healthineers", "concordia"):
        return "linear_fsa"
    if contrib == "unc-liver":
        return "curved_sa"
    return "linear_pw"


def train_family_specialist(
    family: str,
    model: FixedLayoutRFUNet,
    data: dict,
    epochs: int,
    seed: int,
    device: torch.device,
) -> float:
    """Train one dedicated Fixed-Layout RF U-Net strictly on samples belonging to a single acquisition family."""
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    rng = np.random.default_rng(seed)
    grid = data["grid"]
    op_dev = {k: v.to(device) for k, v in data["op_map"].items()}

    syn_op_for_fam = {"linear_pw": "linear_pw5", "linear_fsa": "linear_fsa", "curved_sa": "curved_dw"}[family]
    real_fam = [it for it in data["real_train"] if _real_family(it["contributor"]) == family]

    for ep in range(1, epochs + 1):
        model.train()
        n_steps = len(data["syn_train"]) + len(real_fam)
        order = rng.permutation(n_steps)
        ep_loss = []
        for idx in order:
            opt.zero_grad(set_to_none=True)
            if idx < len(data["syn_train"]):
                it = data["syn_train"][idx]
                y_in = it["views"][syn_op_for_fam].to(device)
                th_in = op_dev[syn_op_for_fam]
                bf_gt = it["bf_ref"].unsqueeze(0).to(device)
            else:
                it = real_fam[idx - len(data["syn_train"])]
                y_in = it["y_src"].to(device)
                th_in = it["th_src"].to(device)
                bf_gt = it["bf_tgt"].unsqueeze(0).to(device)
            pred = model(y_in, th_in, grid)
            loss = complex_img_loss(pred, bf_gt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss.append(float(loss.item()))
        sched.step()
        if ep == 1 or ep == epochs:
            print(f"    [B0b:{family} seed={seed} ep {ep:02d}/{epochs}] n_real={len(real_fam)} loss={np.mean(ep_loss):.4f}", flush=True)

    return round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2) if torch.cuda.is_available() else 0.0


class FamilyRoutedWrapper(torch.nn.Module):
    """Routes in-family evaluations to their dedicated specialist and held-out probes to the linear_pw specialist."""

    def __init__(self, specialists: Dict[str, FixedLayoutRFUNet]):
        super().__init__()
        self.specialists = torch.nn.ModuleDict(specialists)

    def forward(self, iq, theta, grid_xyz):
        if theta.probe_family_id == 1:
            key = "curved_sa"
        elif theta.tx_type_id == 3:
            key = "linear_fsa"
        else:
            # linear PW/FI & held-out phased probes fall back to linear_pw specialist
            key = "linear_pw"
        return self.specialists[key](iq, theta, grid_xyz)


def merge_into_leaderboard(out_dir: str, new_rows: List[dict], new_runs: List[dict]):
    json_path = os.path.join(out_dir, "sota_leaderboard.json")
    csv_path = os.path.join(out_dir, "sota_leaderboard.csv")
    if os.path.exists(json_path):
        existing = json.load(open(json_path))
        new_names = {r["model"] for r in new_rows}
        summary = [r for r in existing.get("summary", []) if r["model"] not in new_names]
        runs = [r for r in existing.get("runs", []) if r["model"] not in new_names]
        # Place C1, C2, B0a, B0b, S1..S7 in logical order
        order_key = lambda r: (
            0 if r["model"].startswith("C") else (1 if r["model"].startswith("B0") else 2),
            r["model"],
        )
        summary = sorted(summary + new_rows, key=order_key)
        runs = runs + new_runs
        existing["summary"] = summary
        existing["runs"] = runs
        with open(json_path, "w") as f:
            json.dump(existing, f, indent=2)
    else:
        summary = new_rows
        with open(json_path, "w") as f:
            json.dump({"summary": summary, "runs": new_runs}, f, indent=2)

    fieldnames = list(summary[0].keys())
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(summary)
    print(f"MERGED_11_BASELINE_LEADERBOARD -> {csv_path} ({len(summary)} models)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=str, default="42,123,2026")
    ap.add_argument("--epochs", type=int, default=18)
    ap.add_argument("--n_syn_train", type=int, default=48)
    ap.add_argument("--n_syn_test", type=int, default=24)
    ap.add_argument("--max_real_per_contrib", type=int, default=6)
    ap.add_argument("--out_dir", type=str, default="results/phase1b_sota")
    ap.add_argument("--ckpt_dir", type=str, default="checkpoints/phase1b_sota")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    data = prepare_benchmarks(args.n_syn_train, args.n_syn_test, args.max_real_per_contrib, device)

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.ckpt_dir, exist_ok=True)
    new_rows, new_runs = [], []

    # 1. B0a: Pooled Fixed-Layout RF U-Net
    per_seed_a = []
    t0 = time.time()
    for sd in seeds:
        torch.manual_seed(sd)
        np.random.seed(sd)
        m_a = FixedLayoutRFUNet(fixed_h=64, fixed_w=64, base_ch=32).to(device)
        n_p = sum(p.numel() for p in m_a.parameters())
        vram = train_one_model("B0a_PooledFixedRFUNet", m_a, data, epochs=args.epochs, seed=sd, device=device)
        met = evaluate_one_model("B0a_PooledFixedRFUNet", m_a, data, device=device)
        torch.save({"model": "B0a_PooledFixedRFUNet", "seed": sd, "state_dict": {k: v.cpu() for k, v in m_a.state_dict().items()}}, os.path.join(args.ckpt_dir, f"B0a_PooledFixedRFUNet_seed{sd}.pt"))
        rec = {"model": "B0a_PooledFixedRFUNet", "seed": sd, "params": n_p, "trainable_params": n_p, "peak_vram_mb": vram, **met}
        per_seed_a.append(rec)
        new_runs.append(rec)
    agg_a = {"model": "B0a_PooledFixedRFUNet", "n_seeds": len(per_seed_a), "elapsed_sec": round(time.time() - t0, 1)}
    for k in [k for k in per_seed_a[0].keys() if k not in ("model", "seed")]:
        vals = [r[k] for r in per_seed_a]
        agg_a[f"{k}_mean"] = round(float(np.mean(vals)), 4)
        agg_a[f"{k}_sd"] = round(float(np.std(vals)), 4)
    agg_a["can_xrender_raw_iq"] = "no"
    new_rows.append(agg_a)
    print(f"[DONE] B0a_PooledFixedRFUNet | params={agg_a['params_mean']:.0f} | synID={agg_a['syn_indomain_psnr_mean']:.2f} synPhased={agg_a['syn_heldout_phased_psnr_mean']:.2f} PICMUS={agg_a['picmus_zs_psnr_mean']:.2f} paired={agg_a['real_paired_xproto_psnr_mean']:.2f} hProbe={agg_a['real_heldout_probe_psnr_mean']:.2f} hContrib={agg_a['real_heldout_contrib_psnr_mean']:.2f}", flush=True)

    # 2. B0b: Family-Specific Fixed-Layout RF U-Net (3 dedicated specialists: linear_pw, linear_fsa, curved_sa)
    per_seed_b = []
    t1 = time.time()
    for sd in seeds:
        torch.manual_seed(sd)
        np.random.seed(sd)
        specs = {}
        peak_v = 0.0
        for fam in ("linear_pw", "linear_fsa", "curved_sa"):
            sp_m = FixedLayoutRFUNet(fixed_h=64, fixed_w=64, base_ch=32).to(device)
            v = train_family_specialist(fam, sp_m, data, epochs=args.epochs, seed=sd, device=device)
            peak_v = max(peak_v, v)
            specs[fam] = sp_m
        wrapper = FamilyRoutedWrapper(specs).to(device)
        n_p_total = sum(p.numel() for p in wrapper.parameters())
        met = evaluate_one_model("B0b_FamilySpecRFUNet", wrapper, data, device=device)
        torch.save({"model": "B0b_FamilySpecRFUNet", "seed": sd, "state_dict": {k: v.cpu() for k, v in wrapper.state_dict().items()}}, os.path.join(args.ckpt_dir, f"B0b_FamilySpecRFUNet_seed{sd}.pt"))
        rec = {"model": "B0b_FamilySpecRFUNet", "seed": sd, "params": n_p_total, "trainable_params": n_p_total, "peak_vram_mb": peak_v, **met}
        per_seed_b.append(rec)
        new_runs.append(rec)
    agg_b = {"model": "B0b_FamilySpecRFUNet", "n_seeds": len(per_seed_b), "elapsed_sec": round(time.time() - t1, 1)}
    for k in [k for k in per_seed_b[0].keys() if k not in ("model", "seed")]:
        vals = [r[k] for r in per_seed_b]
        agg_b[f"{k}_mean"] = round(float(np.mean(vals)), 4)
        agg_b[f"{k}_sd"] = round(float(np.std(vals)), 4)
    agg_b["can_xrender_raw_iq"] = "no"
    new_rows.append(agg_b)
    print(f"[DONE] B0b_FamilySpecRFUNet  | params={agg_b['params_mean']:.0f} (3x) | synID={agg_b['syn_indomain_psnr_mean']:.2f} synPhased={agg_b['syn_heldout_phased_psnr_mean']:.2f} PICMUS={agg_b['picmus_zs_psnr_mean']:.2f} paired={agg_b['real_paired_xproto_psnr_mean']:.2f} hProbe={agg_b['real_heldout_probe_psnr_mean']:.2f} hContrib={agg_b['real_heldout_contrib_psnr_mean']:.2f}", flush=True)

    merge_into_leaderboard(args.out_dir, new_rows, new_runs)
    print("PHASE1B_BATCH2_FIXED_UNET_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
