#!/usr/bin/env python3
"""Phase 2 Go/No-Go Pilot Runner: L0-L3 Operator-Injection Ablation & Cross-Protocol Rendering.

Trains AOERL (level in {L0, L1, L2, L3}) on paired heterogeneous synthetic operators
(linear_pw5, linear_pw11_wide, linear_fsa, curved_dw) with strict held-out probe-family
evaluation on phased_fi, non-collapse diagnostics, and theta sound-speed perturbation stress test.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.eval.metrics import compute_gcnr, compute_xrender_metrics
from src.models.aoerl import AOERLLoss, AOERLModel
from src.physics.differentiable_us import (
    DifferentiableDAS,
    PairedOperatorSimulator,
    make_canonical_grid,
    make_probe_operator,
)


def build_pilot_dataset(n_train: int, n_val: int, n_test: int, seed_offset: int = 0):
    sim = PairedOperatorSimulator(n_speckle=160, n_points=3)
    train_ops = ["linear_pw5", "linear_pw11_wide", "linear_fsa", "curved_dw"]
    op_map = {k: make_probe_operator(k) for k in train_ops + ["phased_fi"]}

    def gen_split(n: int, base_seed: int, ops: list[str]):
        items = []
        for i in range(n):
            scene = sim.sample_scene(seed=base_seed + i)
            views = {
                k: sim.render_iq(scene, op_map[k], snr_db=28.0, noise_seed=(base_seed + i) * 17 + j)
                for j, k in enumerate(ops)
            }
            items.append({"scene": scene, "views": views})
        return items

    train_data = gen_split(n_train, 1000 + seed_offset, train_ops)
    val_data = gen_split(n_val, 5000 + seed_offset, train_ops)
    test_data = gen_split(n_test, 9000 + seed_offset, train_ops + ["phased_fi"])
    return op_map, train_data, val_data, test_data


@torch.no_grad()
def evaluate_cross_protocol(
    model,
    items,
    op_map,
    src_op: str,
    tgt_op: str,
    device: torch.device,
    c0_perturb_mps: float = 0.0,
):
    model.eval()
    das = DifferentiableDAS(f_number=1.5).to(device)
    grid = make_canonical_grid(x_lim=(-0.015, 0.015), z_lim=(0.008, 0.036), nx=48, nz=48, device=device)
    theta_a = op_map[src_op].to(device)
    theta_b_gt = op_map[tgt_op].to(device)
    theta_b_in = (
        dataclasses.replace(theta_b_gt, sound_speed=theta_b_gt.sound_speed + c0_perturb_mps)
        if c0_perturb_mps != 0.0
        else theta_b_gt
    )
    g_np = grid.cpu().numpy()

    agg = {
        "iq_rel_l2": [],
        "iq_phase_cos": [],
        "iq_mag_coherence": [],
        "bmode_psnr_db": [],
        "gcnr_pred": [],
        "gcnr_gt": [],
        "z_same_scene_cos": [],
    }
    z_list = []
    t_inf0 = time.time()
    for it in items:
        y_a = it["views"][src_op].to(device)
        y_b = it["views"][tgt_op].to(device)
        out = model(y_a, theta_a, theta_b=theta_b_in)
        y_hat = out["y_hat_a2b"]
        z_a = out["z_a"]
        z_b = model.encode(y_b, theta_b_gt)
        z_list.append(z_a.reshape(-1))

        # Same-scene cross-operator latent phase-aware cosine similarity
        num = float((z_a.real * z_b.real + z_a.imag * z_b.imag).sum().item())
        den = float(torch.sqrt((z_a.abs() ** 2).sum() * (z_b.abs() ** 2).sum()).item() + 1e-8)
        agg["z_same_scene_cos"].append(num / den)

        bf_pred = das(y_hat, theta_b_gt, grid)
        bf_gt = das(y_b.unsqueeze(0), theta_b_gt, grid)
        xm = compute_xrender_metrics(y_hat, y_b.unsqueeze(0), bf_pred, bf_gt)
        for k, v in xm.items():
            agg[k].append(v)

        cx, cz, cr = it["scene"]["cyst_center_r"].numpy()
        dist = np.sqrt((g_np[..., 0] - cx) ** 2 + (g_np[..., 2] - cz) ** 2)
        roi_in = dist < cr * 0.85
        roi_out = (dist > cr * 1.3) & (dist < cr * 2.2)
        agg["gcnr_pred"].append(compute_gcnr(np.abs(bf_pred[0].cpu().numpy()), roi_in, roi_out))
        agg["gcnr_gt"].append(compute_gcnr(np.abs(bf_gt[0].cpu().numpy()), roi_in, roi_out))

    inf_ms = (time.time() - t_inf0) * 1000.0 / max(len(items), 1)
    # Anti-collapse diagnostic: different-scene cosine similarity should be lower than same-scene
    diff_cos = []
    for i in range(min(len(z_list) - 1, 16)):
        za, zb = z_list[i], z_list[i + 1]
        num = float((za.real * zb.real + za.imag * zb.imag).sum().item())
        den = float(torch.sqrt((za.abs() ** 2).sum() * (zb.abs() ** 2).sum()).item() + 1e-8)
        diff_cos.append(num / den)

    res = {k: round(float(np.nanmean(v)), 4) for k, v in agg.items()}
    res["z_diff_scene_cos"] = round(float(np.mean(diff_cos)) if diff_cos else 0.0, 4)
    res["infer_ms_per_sample"] = round(inf_ms, 2)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", choices=["L0", "L1", "L2", "L3"], required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--n_train", type=int, default=96)
    ap.add_argument("--n_val", type=int, default=24)
    ap.add_argument("--n_test", type=int, default=32)
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out_dir", type=str, default="results/pilot_l0_l3")
    ap.add_argument("--ckpt_dir", type=str, default="checkpoints/pilot_l0_l3")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    print(f"Running AOERL pilot level={args.level} seed={args.seed} device={device} epochs={args.epochs}", flush=True)

    t0 = time.time()
    op_map, train_data, val_data, test_data = build_pilot_dataset(args.n_train, args.n_val, args.n_test)
    train_ops = ["linear_pw5", "linear_pw11_wide", "linear_fsa", "curved_dw"]
    op_dev = {k: v.to(device) for k, v in op_map.items()}
    print(f"Synthetic paired dataset built in {time.time() - t0:.1f}s", flush=True)

    model = AOERLModel(level=args.level, dim=args.dim, num_heads=4, patch_t=16, scene_nz=10, scene_nx=10).to(device)
    crit = AOERLLoss(lambda_xrender=1.0, lambda_phys=0.5 if args.level == "L3" else 0.0, das_grid_size=32).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    rng = np.random.default_rng(args.seed)
    best_val_l2 = float("inf")
    best_state = None
    history = []

    for ep in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(len(train_data))
        ep_losses = []
        t_ep = time.time()
        for idx in order:
            src_op, tgt_op = rng.choice(train_ops, size=2, replace=False)
            y_a = train_data[idx]["views"][src_op].to(device)
            y_b = train_data[idx]["views"][tgt_op].to(device)
            opt.zero_grad(set_to_none=True)
            losses = crit(model, y_a, op_dev[src_op], y_b=y_b, theta_b=op_dev[tgt_op], mask_ratio=0.25)
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_losses.append(float(losses["total"].item()))
        sched.step()

        if ep == 1 or ep % 5 == 0 or ep == args.epochs:
            val_m = evaluate_cross_protocol(model, val_data, op_map, "linear_pw5", "curved_dw", device)
            mean_tr = float(np.mean(ep_losses))
            history.append({"epoch": ep, "train_loss": round(mean_tr, 4), "ep_sec": round(time.time() - t_ep, 2), "val_lin2curv": val_m})
            print(
                f"  [ep {ep:02d}/{args.epochs} | {time.time()-t_ep:.1f}s] train={mean_tr:.4f} "
                f"val(lin->curv) l2={val_m['iq_rel_l2']:.4f} cos={val_m['iq_phase_cos']:.4f} psnr={val_m['bmode_psnr_db']:.2f}",
                flush=True,
            )
            if val_m["iq_rel_l2"] < best_val_l2:
                best_val_l2 = val_m["iq_rel_l2"]
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
        os.makedirs(args.ckpt_dir, exist_ok=True)
        torch.save(
            {"level": args.level, "seed": args.seed, "dim": args.dim, "model_state_dict": best_state},
            os.path.join(args.ckpt_dir, f"pilot_{args.level}_seed{args.seed}.pt"),
        )

    eval_results = {
        "indomain_lin_pw5_to_pw11": evaluate_cross_protocol(model, test_data, op_map, "linear_pw5", "linear_pw11_wide", device),
        "cross_tx_lin_pw5_to_fsa": evaluate_cross_protocol(model, test_data, op_map, "linear_pw5", "linear_fsa", device),
        "cross_probe_lin_pw5_to_curved_dw": evaluate_cross_protocol(model, test_data, op_map, "linear_pw5", "curved_dw", device),
        "heldout_probe_lin_pw5_to_phased_fi": evaluate_cross_protocol(model, test_data, op_map, "linear_pw5", "phased_fi", device),
        "heldout_probe_phased_fi_to_lin_pw11": evaluate_cross_protocol(model, test_data, op_map, "phased_fi", "linear_pw11_wide", device),
        "theta_noise_c0_plus50_phased_fi": evaluate_cross_protocol(model, test_data, op_map, "linear_pw5", "phased_fi", device, c0_perturb_mps=50.0),
    }

    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2) if torch.cuda.is_available() else 0.0
    result = {
        "level": args.level,
        "seed": args.seed,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "params": sum(p.numel() for p in model.parameters()),
        "peak_vram_mb": peak_vram_mb,
        "elapsed_sec": round(time.time() - t0, 1),
        "history": history,
        "test_eval": eval_results,
    }
    os.makedirs(args.out_dir, exist_ok=True)
    out_file = os.path.join(args.out_dir, f"pilot_{args.level}_seed{args.seed}.json")
    with open(out_file, "w") as f:
        json.dump(result, f, indent=2)
    print(f"PILOT_DONE ({args.level}, peak_vram={peak_vram_mb} MB): {out_file}", flush=True)
    print(json.dumps(eval_results, indent=2), flush=True)


if __name__ == "__main__":
    main()
