#!/usr/bin/env python3
"""Phase 2 (v2.6) Unified AOERL (L0-L3) Screening Benchmark vs. All 11 Phase 1B Baselines.

Upgrades over v2.5:
  - Residual-only equivariant trust gate trust(cf, log|s_base|/rms, log|Z_a|/z_rms) in (0, 1):
    leaves s_base 100% untouched (eliminates p2r tissue distortion on hContrib & PICMUS) while solving the
    ComplexRMSNorm2d constant-norm residual bottleneck (low ringing in -55 dB black backgrounds, full
    refinement on degraded cross-protocol inputs).
  - Balanced L3 physics-closure regularizer (0.06*l_xrender + 0.08*l_phys syn, 0.06*l_phys real, moderate
    c0 jitter U(-25, 35) at p=0.25): AdamW keeps xrender_block & forward_renderer training at full speed
    while restoring 80/20 image-vs-xrender gradient balance inside shared canonical Z_a.
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import math
import os
import sys
import time
from typing import Dict

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.operator_schema import AcquisitionOperator
from src.eval.metrics import compute_xrender_metrics
from src.models.aoerl_v2 import AOERLv2
from src.physics.differentiable_us import DifferentiableDAS, make_canonical_grid, make_probe_operator
from src.run_phase1b_sota import (
    complex_img_loss,
    evaluate_one_model,
    prepare_benchmarks,
)


def scale_phase_invariant_bmode_loss(pred: torch.Tensor, target: torch.Tensor, dr_db: float = 60.0) -> torch.Tensor:
    """Outlier-robust RMS-anchored 60 dB B-mode L1 + MSE + gradient loss (strictly U(1)- & scale-invariant)."""
    env_p = torch.sqrt(pred.real ** 2 + pred.imag ** 2 + 1e-12)
    env_t = torch.sqrt(target.real ** 2 + target.imag ** 2 + 1e-12)
    ref_p = 4.0 * torch.sqrt((env_p ** 2).mean(dim=(-2, -1), keepdim=True) + 1e-12)
    ref_t = 4.0 * torch.sqrt((env_t ** 2).mean(dim=(-2, -1), keepdim=True) + 1e-12)
    db_p = (20.0 * torch.log10((env_p / ref_p).clamp(min=1e-3))).clamp(-55.0, 10.0) / dr_db
    db_t = (20.0 * torch.log10((env_t / ref_t).clamp(min=1e-3))).clamp(-55.0, 10.0) / dr_db
    l_db = (db_p - db_t).abs().mean() + 0.5 * ((db_p - db_t) ** 2).mean()
    l_gx = ((db_p[..., :, 1:] - db_p[..., :, :-1]) - (db_t[..., :, 1:] - db_t[..., :, :-1])).abs().mean()
    l_gz = ((db_p[..., 1:, :] - db_p[..., :-1, :]) - (db_t[..., 1:, :] - db_t[..., :-1, :])).abs().mean()
    return l_db + 0.20 * (l_gx + l_gz)


def complex_phase_coherence_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Strictly U(1)- & positive-scale-invariant complex wavefront phase-coherence loss: 1 - Re(<p, t>)/(||p|| ||t||)."""
    num = (pred.real * target.real + pred.imag * target.imag).sum(dim=(-2, -1))
    den = torch.sqrt(
        (pred.real ** 2 + pred.imag ** 2).sum(dim=(-2, -1)).clamp(min=1e-12)
        * (target.real ** 2 + target.imag ** 2).sum(dim=(-2, -1)).clamp(min=1e-12)
    )
    return (1.0 - (num / den).clamp(-1.0, 1.0)).mean()


def _rms_norm_complex(z: torch.Tensor) -> torch.Tensor:
    """Strictly U(1)-equivariant, positive-scale-invariant per-sample unit-RMS normalization."""
    rms = torch.sqrt((z.real ** 2 + z.imag ** 2).mean(dim=(-2, -1), keepdim=True) + 1e-8)
    return z / rms


def peak_bmode_loss(pred: torch.Tensor, target: torch.Tensor, dr_db: float = 60.0) -> torch.Tensor:
    """Strictly U(1)- & positive-scale-invariant peak-normalized 60 dB B-mode MSE + L1 + gradient loss.

    Directly aligns optimization with standard peak-normalized B-mode PSNR, preventing p2r peak drift
    that causes -4 to -10 dB global B-mode floor shifts on high-PSNR OOD acquisitions.
    """
    env_p = torch.sqrt(pred.real ** 2 + pred.imag ** 2 + 1e-12)
    env_t = torch.sqrt(target.real ** 2 + target.imag ** 2 + 1e-12)
    pk_p = env_p.amax(dim=(-2, -1), keepdim=True).clamp(min=1e-12)
    pk_t = env_t.amax(dim=(-2, -1), keepdim=True).clamp(min=1e-12)
    db_p = (20.0 * torch.log10((env_p / pk_p).clamp(min=1e-3))).clamp(-dr_db, 0.0) / dr_db
    db_t = (20.0 * torch.log10((env_t / pk_t).clamp(min=1e-3))).clamp(-dr_db, 0.0) / dr_db
    l_db = ((db_p - db_t) ** 2).mean() + 0.40 * (db_p - db_t).abs().mean()
    l_gx = ((db_p[..., :, 1:] - db_p[..., :, :-1]) - (db_t[..., :, 1:] - db_t[..., :, :-1])).abs().mean()
    l_gz = ((db_p[..., 1:, :] - db_p[..., :-1, :]) - (db_t[..., 1:, :] - db_t[..., :-1, :])).abs().mean()
    return l_db + 0.15 * (l_gx + l_gz)


def aoerl_image_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """100% strictly U(1)- & positive-scale-invariant image-formation loss (AOERLv3.3).

    Combines:
      1) Scale-normalized complex L1 + log-envelope L1 (canonical RMS=0.15, removes multi-TX RMS mismatch)
      2) Peak-normalized 60 dB B-mode MSE+L1 (directly aligns with B-mode PSNR & prevents p2r drift)
      3) RMS-anchored 60 dB B-mode L1+MSE (stabilizes dark-cyst gCNR under specular outliers)
      4) Wavefront complex phase-coherence loss (preserves RF/IQ carrier coherence)
    """
    pn = _rms_norm_complex(pred) * 0.15
    tn = _rms_norm_complex(target) * 0.15
    return (
        complex_img_loss(pn, tn)
        + 1.60 * peak_bmode_loss(pred, target)
        + 0.18 * scale_phase_invariant_bmode_loss(pred, target)
        + 0.25 * complex_phase_coherence_loss(pred, target)
    )


def permute_op(theta: AcquisitionOperator, perm: torch.Tensor) -> AcquisitionOperator:
    return AcquisitionOperator(
        probe_geometry=theta.probe_geometry[perm],
        tx_origins=theta.tx_origins,
        tx_angles=theta.tx_angles,
        t0_delays=theta.t0_delays[:, perm],
        focus_distances=theta.focus_distances,
        center_frequency=theta.center_frequency,
        sampling_frequency=theta.sampling_frequency,
        sound_speed=theta.sound_speed,
        initial_time=theta.initial_time,
        tx_type_id=theta.tx_type_id,
        probe_family_id=theta.probe_family_id,
        n_ax=theta.n_ax,
        is_iq=theta.is_iq,
    )


@torch.no_grad()
def verify_aoerlv2_symmetries(device: torch.device) -> Dict[str, float]:
    model = AOERLv2(level="L3", base_ch=32, n_pool_heads=4).to(device).eval()
    th_a = make_probe_operator("linear_pw5", device=device)
    th_b = make_probe_operator("phased_fi", device=device)
    grid = make_canonical_grid(x_lim=(-0.015, 0.015), z_lim=(0.008, 0.036), nx=32, nz=32, device=device)
    y = torch.complex(torch.randn(1, 5, 48, 256, device=device), torch.randn(1, 5, 48, 256, device=device))

    _, xr1, i1 = model.encode_scene(y, th_a, grid)
    y_ren1 = model.render_protocol(xr1, grid, th_b)

    alpha = 1.2345
    rot = torch.complex(torch.tensor(math.cos(alpha), device=device), torch.tensor(math.sin(alpha), device=device))
    _, xr2, i2 = model.encode_scene(y * rot, th_a, grid)
    y_ren2 = model.render_protocol(xr2, grid, th_b)
    u1_err_img = float((i2 - i1 * rot).abs().max().item() / (i1.abs().max().item() + 1e-8))
    u1_err_raw = float((y_ren2 - y_ren1 * rot).abs().max().item() / (y_ren1.abs().max().item() + 1e-8))

    sc = 3.7
    _, xr3, i3 = model.encode_scene(y * sc, th_a, grid)
    y_ren3 = model.render_protocol(xr3, grid, th_b)
    scale_err_img = float((i3 - i1 * sc).abs().max().item() / ((i1 * sc).abs().max().item() + 1e-8))
    scale_err_raw = float((y_ren3 - y_ren1 * sc).abs().max().item() / ((y_ren1 * sc).abs().max().item() + 1e-8))

    pa = torch.randperm(th_a.probe_geometry.shape[0], device=device)
    pb = torch.randperm(th_b.probe_geometry.shape[0], device=device)
    _, xrp, ip = model.encode_scene(y[:, :, pa, :], permute_op(th_a, pa), grid)
    y_renp = model.render_protocol(xrp, grid, permute_op(th_b, pb))
    perm_err_img = float((ip - i1).abs().max().item() / (i1.abs().max().item() + 1e-8))
    perm_err_raw = float((y_renp - y_ren1[:, :, pb, :]).abs().max().item() / (y_ren1.abs().max().item() + 1e-8))

    res = {
        "u1_rel_err_img": u1_err_img,
        "u1_rel_err_xrender": u1_err_raw,
        "scale_rel_err_img": scale_err_img,
        "scale_rel_err_xrender": scale_err_raw,
        "perm_rel_err_img": perm_err_img,
        "perm_rel_err_xrender": perm_err_raw,
    }
    assert max(res.values()) < 1e-4, f"Symmetry check failed: {res}"
    return res


def train_aoerl_level(
    level: str,
    model: AOERLv2,
    data: dict,
    epochs: int,
    seed: int,
    device: torch.device,
) -> float:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    das_phys = DifferentiableDAS(f_number=1.5).to(device)
    rng = np.random.default_rng(seed)
    grid = data["grid"]
    op_dev = {k: v.to(device) for k, v in data["op_map"].items()}
    train_ops = ["linear_pw5", "linear_fsa", "curved_dw"]

    for ep in range(1, epochs + 1):
        model.train()
        n_steps = len(data["syn_train"]) + len(data["real_train"])
        order = rng.permutation(n_steps)
        ep_loss = []
        for step_id in order:
            opt.zero_grad(set_to_none=True)
            if step_id < len(data["syn_train"]):
                it = data["syn_train"][step_id]
                src_k, tgt_k = rng.choice(train_ops, size=2, replace=False)
                y_a = it["views"][str(src_k)].to(device)
                th_a = op_dev[str(src_k)]
                if level == "L3" and rng.random() < 0.25:
                    th_a_in = dataclasses.replace(th_a, sound_speed=th_a.sound_speed + float(rng.uniform(-25.0, 35.0)))
                else:
                    th_a_in = th_a
                bf_gt = it["bf_ref"].unsqueeze(0).to(device)
                _, xr_scene, img_hat = model.encode_scene(y_a, th_a_in, grid)
                loss = aoerl_image_loss(img_hat, bf_gt)

                if level == "L3":
                    y_b = it["views"][str(tgt_k)].unsqueeze(0).to(device)
                    th_b = op_dev[str(tgt_k)]
                    y_hat_b = model.render_protocol(xr_scene, grid, th_b)
                    # Scale-invariant complex IQ L1 + phase-coherence rendering loss on (fc, fs)-matched IQ
                    rms_p = torch.sqrt((y_hat_b.real ** 2 + y_hat_b.imag ** 2).mean() + 1e-8)
                    rms_t = torch.sqrt((y_b.real ** 2 + y_b.imag ** 2).mean() + 1e-8)
                    yp_n = y_hat_b / rms_p
                    yt_n = y_b / rms_t
                    diff_r = yp_n - yt_n
                    l_iq_l1 = torch.sqrt(diff_r.real ** 2 + diff_r.imag ** 2 + 1e-8).mean()
                    inner_r = (yp_n.real * yt_n.real + yp_n.imag * yt_n.imag).mean()
                    l_xrender = l_iq_l1 + 1.0 * (1.0 - inner_r)
                    bf_ren = das_phys(y_hat_b, th_b, grid)
                    bf_b_gt = das_phys(y_b, th_b, grid).detach()
                    l_phys = aoerl_image_loss(bf_ren, bf_b_gt)
                    loss = loss + 0.06 * l_xrender + 0.08 * l_phys
            else:
                it = data["real_train"][step_id - len(data["syn_train"])]
                y_a = it["y_src"].to(device)
                th_a = it["th_src"].to(device)
                bf_gt = it["bf_tgt"].unsqueeze(0).to(device)
                _, xr_scene, img_hat = model.encode_scene(y_a, th_a, grid)
                loss = aoerl_image_loss(img_hat, bf_gt)

                if level == "L3":
                    th_b = it["th_tgt"].to(device)
                    y_hat_b = model.render_protocol(xr_scene, grid, th_b)
                    bf_ren = das_phys(y_hat_b, th_b, grid)
                    loss = loss + 0.06 * aoerl_image_loss(bf_ren, bf_gt)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss.append(float(loss.item()))
        sched.step()
        if ep == 1 or ep == epochs or ep % max(1, epochs // 3) == 0:
            print(f"    [AOERL_{level} seed={seed} ep {ep:02d}/{epochs}] loss={np.mean(ep_loss):.4f}", flush=True)

    return round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2) if torch.cuda.is_available() else 0.0


@torch.no_grad()
def evaluate_xrender_flagship(model: AOERLv2, data: dict, device: torch.device) -> Dict[str, float]:
    model.eval()
    das = DifferentiableDAS(f_number=1.5).to(device)
    grid = data["grid"]
    op_dev = {k: v.to(device) for k, v in data["op_map"].items()}

    def eval_pair(src_k: str, tgt_k: str):
        th_a, th_b = op_dev[src_k], op_dev[tgt_k]
        l2s, cohs, psnrs = [], [], []
        for it in data["syn_test"]:
            y_a = it["views"][src_k].to(device)
            y_b = it["views"][tgt_k].unsqueeze(0).to(device)
            _, xr_scene, _ = model.encode_scene(y_a, th_a, grid)
            y_hat_b = model.render_protocol(xr_scene, grid, th_b)
            bf_pred = das(y_hat_b, th_b, grid)
            bf_gt = das(y_b, th_b, grid)
            xm = compute_xrender_metrics(y_hat_b, y_b, bf_pred, bf_gt)
            l2s.append(xm["iq_rel_l2"])
            cohs.append(xm["iq_mag_coherence"])
            psnrs.append(xm["bmode_psnr_db"])
        return round(float(np.mean(l2s)), 4), round(float(np.mean(cohs)), 4), round(float(np.mean(psnrs)), 3)

    c_l2, c_coh, c_psnr = eval_pair("linear_pw5", "curved_dw")
    p_l2, p_coh, p_psnr = eval_pair("linear_pw5", "phased_fi")
    return {
        "xrender_lin2curv_l2": c_l2,
        "xrender_lin2curv_coh": c_coh,
        "xrender_lin2curv_bf_psnr": c_psnr,
        "xrender_lin2phased_l2": p_l2,
        "xrender_lin2phased_coh": p_coh,
        "xrender_lin2phased_bf_psnr": p_psnr,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seeds", type=str, default="42,123,2026")
    ap.add_argument("--epochs", type=int, default=18)
    ap.add_argument("--n_syn_train", type=int, default=48)
    ap.add_argument("--n_syn_test", type=int, default=24)
    ap.add_argument("--max_real_per_contrib", type=int, default=6)
    ap.add_argument("--out_dir", type=str, default="results/phase2_aoerl")
    ap.add_argument("--ckpt_dir", type=str, default="checkpoints/phase2_aoerl")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sym = verify_aoerlv2_symmetries(device)
    print(f"AOERLv2.6 EXACT SYMMETRY CHECK PASSED: {sym}", flush=True)

    if args.smoke:
        seeds, epochs = [42], 1
        data = prepare_benchmarks(4, 4, 1, device)
    else:
        seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
        epochs = args.epochs
        data = prepare_benchmarks(args.n_syn_train, args.n_syn_test, args.max_real_per_contrib, device)

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.ckpt_dir, exist_ok=True)
    summary_rows, raw_runs = [], []

    for lvl in ("L0", "L1", "L2", "L3"):
        name = f"AOERL_{lvl}"
        per_seed = []
        t0 = time.time()
        for sd in seeds:
            torch.manual_seed(sd)
            np.random.seed(sd)
            model = AOERLv2(level=lvl, base_ch=32, n_pool_heads=4).to(device)
            n_p = sum(p.numel() for p in model.parameters())
            vram = train_aoerl_level(lvl, model, data, epochs=epochs, seed=sd, device=device)
            met = evaluate_one_model(name, model, data, device=device)
            xr = evaluate_xrender_flagship(model, data, device=device)
            if not args.smoke:
                torch.save(
                    {"model": name, "level": lvl, "seed": sd, "state_dict": {k: v.cpu() for k, v in model.state_dict().items()}},
                    os.path.join(args.ckpt_dir, f"{name}_v26_seed{sd}.pt"),
                )
            rec = {"model": name, "seed": sd, "params": n_p, "trainable_params": n_p, "peak_vram_mb": vram, **met, **xr}
            per_seed.append(rec)
            raw_runs.append(rec)

        agg = {"model": name, "n_seeds": len(per_seed), "elapsed_sec": round(time.time() - t0, 1)}
        for k in [k for k in per_seed[0].keys() if k not in ("model", "seed")]:
            vals = [r[k] for r in per_seed]
            agg[f"{k}_mean"] = round(float(np.mean(vals)), 4)
            agg[f"{k}_sd"] = round(float(np.std(vals)), 4)
        agg["can_xrender_raw_iq"] = "yes" if lvl == "L3" else "forward_only"
        summary_rows.append(agg)
        print(
            f"[DONE] {name:12s} | params={agg['params_mean']:.0f} vram={agg['peak_vram_mb_mean']:.0f}MB | "
            f"SynID={agg['syn_indomain_psnr_mean']:.2f} SynPh={agg['syn_heldout_phased_psnr_mean']:.2f} "
            f"(gCNR={agg['syn_heldout_phased_gcnr_mean']:.3f}) c0+50={agg['syn_c0plus50_psnr_mean']:.2f} | "
            f"PICMUS={agg['picmus_zs_psnr_mean']:.2f} Paired={agg['real_paired_xproto_psnr_mean']:.2f} "
            f"hProbe={agg['real_heldout_probe_psnr_mean']:.2f} hContrib={agg['real_heldout_contrib_psnr_mean']:.2f} | "
            f"xRender(phased) BF={agg['xrender_lin2phased_bf_psnr_mean']:.2f}dB Coh={agg['xrender_lin2phased_coh_mean']:.3f}",
            flush=True,
        )

    tag = "smoke" if args.smoke else "ablation_l0_l3"
    json_out = os.path.join(args.out_dir, f"aoerl_{tag}.json")
    csv_out = os.path.join(args.out_dir, f"aoerl_{tag}.csv")
    with open(json_out, "w") as f:
        json.dump({"version": "v2.6", "symmetries_L3": sym, "seeds": seeds, "epochs": epochs, "summary": summary_rows, "runs": raw_runs}, f, indent=2)
    with open(csv_out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)
    print(f"PHASE2_AOERL_V26_{tag.upper()}_COMPLETE -> {csv_out}", flush=True)


if __name__ == "__main__":
    main()
