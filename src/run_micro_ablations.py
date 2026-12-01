#!/usr/bin/env python3
"""Stage-2 Mechanistic Micro-Ablations (3 seeds x 35 ep, 100% identical 64x64 full-split protocol):

  1) M1_NonEquivReal: Replaces the bias-free complex equivariant 2-scale U-Net with a parameter-matched
     standard real 2-channel Conv2d + GroupNorm + SiLU U-Net (breaks strict U(1) phase & positive-scale
     equivariance while preserving ToF + continuous element pooling + radial cap + aoerl_image_loss).
  2) M2_LatentAlignNoXRender: Replaces physics-closed cross-protocol raw-IQ rendering D_psi(Z_a, theta_b)
     with naive hard canonical latent alignment lambda_align * ||Z_a - Z_b||_1 (anti-collapse control).
  3) M3_NoTrustGate: Disables trust_net * env_damp (sets gate = 1.0, isolating dark-margin/cyst anti-ringing).
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import gc
import json
import os
import sys
import time
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.operator_schema import AcquisitionOperator
from src.eval.metrics import paired_bootstrap_ci_and_wilcoxon
from src.models.aoerl_v2 import AOERLv2, compute_tof_delayed_cube
from src.physics.differentiable_us import DifferentiableDAS
from src.run_formal_5seed import (
    compute_val_score,
    evaluate_formal,
    prepare_full_benchmarks,
)
from src.run_phase2_aoerl import aoerl_image_loss


class RealResBlock2d(nn.Module):
    """Standard real-valued Conv2d + GroupNorm + SiLU block (explicitly breaks U(1) & scale equivariance)."""

    def __init__(self, in_ch: int, out_ch: int, dilation: int = 1):
        super().__init__()
        g = 8 if out_ch % 8 == 0 else 4
        self.c1 = nn.Conv2d(in_ch, out_ch, 3, padding=dilation, dilation=dilation, bias=True)
        self.n1 = nn.GroupNorm(g, out_ch)
        self.c2 = nn.Conv2d(out_ch, out_ch, 3, padding=dilation, dilation=dilation, bias=True)
        self.n2 = nn.GroupNorm(g, out_ch)
        self.skip = nn.Conv2d(in_ch, out_ch, 1, padding=0, bias=True) if in_ch != out_ch else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = self.skip(x) if self.skip is not None else x
        h = F.silu(self.n1(self.c1(x)))
        h = F.silu(self.n2(self.c2(h)))
        return s + h


class NonEquivRealAOERL(AOERLv2):
    """M1_NonEquivReal: identical ToF + elem_scorer + trust_net + u_cap=1.2 + renderer, but REAL non-equivariant U-Net."""

    def __init__(self, base_ch: int = 32, n_pool_heads: int = 4):
        super().__init__(level="L3", base_ch=base_ch, n_pool_heads=n_pool_heads)
        in_real = (2 + n_pool_heads) * 2
        ch = base_ch * 2  # real channels matching 2x complex channels
        self.r_enc1 = RealResBlock2d(in_real, ch, dilation=1)
        self.r_enc2 = RealResBlock2d(ch, ch * 2, dilation=1)
        self.r_bot = RealResBlock2d(ch * 2, ch * 2, dilation=2)
        self.r_dec1 = RealResBlock2d(ch * 3, ch, dilation=1)
        self.r_img_head = nn.Conv2d(ch, 2, kernel_size=1, bias=True)
        nn.init.zeros_(self.r_img_head.weight)
        nn.init.zeros_(self.r_img_head.bias)
        # Drop unused complex U-Net parameters so param count stays matched
        del self.enc1, self.enc2, self.bot, self.dec1, self.img_head

    def encode_scene(
        self,
        iq: torch.Tensor,
        theta: AcquisitionOperator,
        grid_xyz: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        el_cube, el_apod = compute_tof_delayed_cube(iq, theta, grid_xyz)
        s_base, cf, fr, fi = self._pool_elements(el_cube, el_apod, theta, grid_xyz)

        rms = torch.sqrt((s_base.real ** 2 + s_base.imag ** 2).mean(dim=(1, 2), keepdim=True).unsqueeze(1) + 1e-8)
        x_in = torch.cat([fr / rms, fi / rms], dim=1)
        h1 = self.r_enc1(x_in)
        p1 = F.avg_pool2d(h1, kernel_size=2, stride=2)
        h2 = self.r_enc2(p1)
        b = self.r_bot(h2)
        u = F.interpolate(b, size=h1.shape[-2:], mode="bilinear", align_corners=False)
        z = self.r_dec1(torch.cat([u, h1], dim=1))
        zr, zi = z.chunk(2, dim=1)

        rms_2d = rms[:, 0]
        s0_mag = torch.sqrt(s_base.real ** 2 + s_base.imag ** 2 + 1e-12).unsqueeze(1)
        log_s0 = torch.tanh(0.35 * torch.log((s0_mag + 1e-6 * rms) / (rms + 1e-8)))
        z_mag = torch.sqrt((zr ** 2 + zi ** 2).mean(dim=1, keepdim=True) + 1e-12)
        z_rms = torch.sqrt((z_mag ** 2).mean(dim=(2, 3), keepdim=True) + 1e-12)
        log_z = torch.tanh(0.5 * torch.log((z_mag + 1e-6 * z_rms) / (z_rms + 1e-8)))
        trust = torch.sigmoid(self.trust_net(torch.cat([cf, log_s0, log_z], dim=1)))[:, 0]
        env_damp = s0_mag[:, 0] / (s0_mag[:, 0] + 0.03 * rms_2d + 1e-12)

        d_ri = self.r_img_head(z)
        rg = 0.35 * torch.tanh(self.res_gate)
        gate_2d = trust * env_damp * rg
        u_r = gate_2d * d_ri[:, 0]
        u_i = gate_2d * d_ri[:, 1]
        u_mag = torch.sqrt(u_r ** 2 + u_i ** 2 + 1e-12)
        sat = (1.2 * torch.tanh(u_mag / 1.2)) / u_mag
        img_hat = torch.complex(s_base.real + (u_r * sat) * rms_2d, s_base.imag + (u_i * sat) * rms_2d)

        xbr, xbi = self.xrender_block(zr, zi)
        xr_dr, xr_di = self.xrender_scene_head(xbr, xbi)
        xrg = 0.45 * torch.tanh(self.xr_gate)
        xrender_scene = torch.complex(
            img_hat.real.detach() + xrg * (xr_dr[:, 0] * rms_2d),
            img_hat.imag.detach() + xrg * (xr_di[:, 0] * rms_2d),
        )
        return s_base, xrender_scene, img_hat


class NoTrustGateAOERL(AOERLv2):
    """M3_NoTrustGate: removes trust_net * env_damp while preserving exact symmetries & u_cap=1.2."""

    def __init__(self, base_ch: int = 32, n_pool_heads: int = 4):
        super().__init__(level="L3", base_ch=base_ch, n_pool_heads=n_pool_heads)

    def encode_scene(
        self,
        iq: torch.Tensor,
        theta: AcquisitionOperator,
        grid_xyz: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        el_cube, el_apod = compute_tof_delayed_cube(iq, theta, grid_xyz)
        s_base, cf, fr, fi = self._pool_elements(el_cube, el_apod, theta, grid_xyz)

        rms = torch.sqrt((s_base.real ** 2 + s_base.imag ** 2).mean(dim=(1, 2), keepdim=True).unsqueeze(1) + 1e-8)
        fr_n, fi_n = fr / rms, fi / rms
        h1r, h1i = self.enc1(fr_n, fi_n)
        h2r, h2i = self.enc2(F.avg_pool2d(h1r, 2, 2), F.avg_pool2d(h1i, 2, 2))
        br, bi = self.bot(h2r, h2i)
        ur = F.interpolate(br, size=h1r.shape[-2:], mode="bilinear", align_corners=False)
        ui = F.interpolate(bi, size=h1i.shape[-2:], mode="bilinear", align_corners=False)
        zr, zi = self.dec1(torch.cat([ur, h1r], dim=1), torch.cat([ui, h1i], dim=1))

        rms_2d = rms[:, 0]
        dr, di = self.img_head(zr, zi)
        rg = 0.35 * torch.tanh(self.res_gate)
        u_r = rg * dr[:, 0]
        u_i = rg * di[:, 0]
        u_mag = torch.sqrt(u_r ** 2 + u_i ** 2 + 1e-12)
        sat = (1.2 * torch.tanh(u_mag / 1.2)) / u_mag
        img_hat = torch.complex(s_base.real + (u_r * sat) * rms_2d, s_base.imag + (u_i * sat) * rms_2d)

        xbr, xbi = self.xrender_block(zr, zi)
        xr_dr, xr_di = self.xrender_scene_head(xbr, xbi)
        xrg = 0.45 * torch.tanh(self.xr_gate)
        xrender_scene = torch.complex(
            img_hat.real.detach() + xrg * (xr_dr[:, 0] * rms_2d),
            img_hat.imag.detach() + xrg * (xr_di[:, 0] * rms_2d),
        )
        return s_base, xrender_scene, img_hat


def train_variant(
    name: str,
    model: AOERLv2,
    data: dict,
    epochs: int,
    seed: int,
    device: torch.device,
    mode: str,
    val_every: int = 5,
) -> Tuple[float, float]:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=3e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    das_phys = DifferentiableDAS(f_number=1.5).to(device)
    rng = np.random.default_rng(seed)
    grid = data["grid"]
    op_dev = {k: v.to(device) for k, v in data["op_map"].items()}
    train_ops = ["linear_pw5", "linear_fsa", "curved_dw"]

    by_contrib: Dict[str, List[dict]] = defaultdict(list)
    for it in data["real_train"]:
        by_contrib[it["contributor"]].append(it)
    contribs = sorted(by_contrib.keys())
    per_contrib_steps = 20
    n_syn_ep = min(len(data["syn_train"]), max(100, per_contrib_steps * len(contribs)))

    best_val, best_state = -1e9, None
    for ep in range(1, epochs + 1):
        model.train()
        syn_ids = rng.choice(len(data["syn_train"]), size=n_syn_ep, replace=False)
        real_batch = []
        for c in contribs:
            pool = by_contrib[c]
            idxs = rng.choice(len(pool), size=per_contrib_steps, replace=(len(pool) < per_contrib_steps))
            for k in idxs:
                real_batch.append(pool[int(k)])
        steps = [("syn", int(i)) for i in syn_ids] + [("real", int(i)) for i in range(len(real_batch))]
        step_order = rng.permutation(len(steps))
        ep_loss = []
        for oi in step_order:
            kind, idx = steps[int(oi)]
            opt.zero_grad(set_to_none=True)
            if kind == "syn":
                it = data["syn_train"][idx]
                src_k, tgt_k = rng.choice(train_ops, size=2, replace=False)
                y_a = it["views"][str(src_k)].to(device)
                th_a = op_dev[str(src_k)]
                if rng.random() < 0.25:
                    th_a_in = dataclasses.replace(th_a, sound_speed=th_a.sound_speed + float(rng.uniform(-25.0, 35.0)))
                else:
                    th_a_in = th_a
                bf_gt = it["bf_ref"].unsqueeze(0).to(device)
                s_base, xr_scene, img_hat = model.encode_scene(y_a, th_a_in, grid)
                l_res = ((img_hat.real - s_base.real) ** 2 + (img_hat.imag - s_base.imag) ** 2).mean() / (
                    (s_base.real ** 2 + s_base.imag ** 2).mean() + 1e-8
                )
                loss = aoerl_image_loss(img_hat, bf_gt) + 0.01 * l_res

                y_b = it["views"][str(tgt_k)].unsqueeze(0).to(device)
                th_b = op_dev[str(tgt_k)]
                if mode == "latent_align":
                    # Hard latent alignment ||Z_a - Z_b||_1 WITHOUT cross-protocol rendering loss
                    _, xr_b, _ = model.encode_scene(y_b[0], th_b, grid)
                    rms_a = torch.sqrt((xr_scene.real ** 2 + xr_scene.imag ** 2).mean() + 1e-8)
                    rms_b = torch.sqrt((xr_b.real ** 2 + xr_b.imag ** 2).mean() + 1e-8)
                    diff_z = xr_scene / rms_a - xr_b / rms_b
                    l_align = torch.sqrt(diff_z.real ** 2 + diff_z.imag ** 2 + 1e-8).mean()
                    loss = loss + 0.20 * l_align
                else:
                    y_hat_b = model.render_protocol(xr_scene, grid, th_b)
                    rms_p = torch.sqrt((y_hat_b.real ** 2 + y_hat_b.imag ** 2).mean() + 1e-8)
                    rms_t = torch.sqrt((y_b.real ** 2 + y_b.imag ** 2).mean() + 1e-8)
                    yp_n, yt_n = y_hat_b / rms_p, y_b / rms_t
                    diff_r = yp_n - yt_n
                    l_iq_l1 = torch.sqrt(diff_r.real ** 2 + diff_r.imag ** 2 + 1e-8).mean()
                    inner_r = (yp_n.real * yt_n.real + yp_n.imag * yt_n.imag).mean()
                    l_xrender = l_iq_l1 + 1.0 * (1.0 - inner_r)
                    bf_ren = das_phys(y_hat_b, th_b, grid)
                    bf_b_gt = das_phys(y_b, th_b, grid).detach()
                    l_phys = aoerl_image_loss(bf_ren, bf_b_gt)
                    loss = loss + 0.06 * l_xrender + 0.10 * l_phys
            else:
                it = real_batch[idx]
                y_a = it["y_src"].to(device)
                th_a = it["th_src"].to(device)
                if rng.random() < 0.25:
                    th_a = dataclasses.replace(th_a, sound_speed=th_a.sound_speed + float(rng.uniform(-15.0, 15.0)))
                bf_gt = it["bf_tgt"].unsqueeze(0).to(device)
                s_base, xr_scene, img_hat = model.encode_scene(y_a, th_a, grid)
                l_res = ((img_hat.real - s_base.real) ** 2 + (img_hat.imag - s_base.imag) ** 2).mean() / (
                    (s_base.real ** 2 + s_base.imag ** 2).mean() + 1e-8
                )
                loss = aoerl_image_loss(img_hat, bf_gt) + 0.03 * l_res
                if mode != "latent_align":
                    th_b = it["th_tgt"].to(device)
                    y_hat_b = model.render_protocol(xr_scene, grid, th_b)
                    bf_ren = das_phys(y_hat_b, th_b, grid)
                    loss = loss + 0.08 * aoerl_image_loss(bf_ren, bf_gt)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss.append(float(loss.item()))
        sched.step()

        if ep % val_every == 0 or ep == epochs:
            vscore = compute_val_score(model, data, device)
            if vscore > best_val:
                best_val = vscore
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(f"    [{name} seed={seed} ep {ep:02d}/{epochs}] loss={np.mean(ep_loss):.4f} val={vscore:.2f} (best={best_val:.2f})", flush=True)

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    vram = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2) if torch.cuda.is_available() else 0.0
    return vram, round(best_val, 3)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="M1_NonEquivReal,M2_LatentAlignNoXRender,M3_NoTrustGate")
    ap.add_argument("--seeds", default="42,123,2025")
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--grid_n", type=int, default=64)
    ap.add_argument("--out_dir", default="results/stage2_micro_ablations")
    ap.add_argument("--ref_runs_dir", default="results/formal_5seed/runs")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    runs_dir = os.path.join(args.out_dir, "runs")
    os.makedirs(runs_dir, exist_ok=True)

    data = prepare_full_benchmarks(128, 32, 48, args.grid_n, device)
    by_var: Dict[str, List[dict]] = defaultdict(list)

    for vname in variants:
        print(f"\n==================== [{vname}] ({len(seeds)} seeds x {args.epochs} ep) ====================", flush=True)
        for sd in seeds:
            rf = os.path.join(runs_dir, f"{vname}_seed{sd}.json")
            if os.path.exists(rf):
                rec = json.load(open(rf))
                by_var[vname].append(rec)
                print(f"  [SKIP-CACHED] {vname} seed={sd}", flush=True)
                continue

            torch.manual_seed(sd)
            np.random.seed(sd)
            t_sd = time.time()
            if vname == "M1_NonEquivReal":
                mdl = NonEquivRealAOERL(base_ch=32, n_pool_heads=4).to(device)
                mode = "full"
            elif vname == "M2_LatentAlignNoXRender":
                mdl = AOERLv2(level="L3", base_ch=32, n_pool_heads=4).to(device)
                mode = "latent_align"
            elif vname == "M3_NoTrustGate":
                mdl = NoTrustGateAOERL(base_ch=32, n_pool_heads=4).to(device)
                mode = "full"
            else:
                raise ValueError(f"Unknown variant: {vname}")

            vram, best_val = train_variant(vname, mdl, data, args.epochs, sd, device, mode=mode)
            n_p = sum(p.numel() for p in mdl.parameters())
            met, per_sample = evaluate_formal(vname, mdl, data, device)
            rec = {
                "model": vname,
                "seed": sd,
                "elapsed_sec": round(time.time() - t_sd, 1),
                "params": n_p,
                "peak_vram_mb": vram,
                "best_val_psnr": best_val,
                **met,
                "per_sample": per_sample,
            }
            with open(rf, "w") as f:
                json.dump(rec, f)
            by_var[vname].append(rec)
            print(
                f"  [SAVED] {vname} seed={sd} ({rec['elapsed_sec']}s) | SynPh={met['syn_heldout_phased_psnr']:.2f} "
                f"c0+50={met['syn_c0plus50_psnr']:.2f} PICMUS={met['picmus_zs_psnr']:.2f} RealID={met['real_indomain_psnr']:.2f} "
                f"Curv={met['real_curved_psnr']:.2f} Paired={met['real_paired_xproto_psnr']:.2f} xR={met['xrender_lin2curv_bf_psnr']:.2f}",
                flush=True,
            )
            del mdl
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # Aggregate summary alongside matched-seed AOERL_L3 reference
    ref_recs = []
    for sd in seeds:
        rp = os.path.join(args.ref_runs_dir, f"AOERL_L3_seed{sd}.json")
        if os.path.exists(rp):
            ref_recs.append(json.load(open(rp)))
    if ref_recs:
        by_var["AOERL_L3_ref3seed"] = ref_recs

    keys = [
        "params", "syn_indomain_psnr", "syn_heldout_phased_psnr", "syn_c0plus50_psnr",
        "picmus_zs_psnr", "picmus_cyst_gcnr", "real_indomain_psnr", "real_curved_psnr",
        "real_paired_xproto_psnr", "real_heldout_probe_psnr", "real_heldout_contrib_psnr",
        "xrender_lin2curv_bf_psnr",
    ]
    rows = []
    for name in ["AOERL_L3_ref3seed"] + variants:
        if name not in by_var:
            continue
        recs = by_var[name]
        r = {"model": name, "n_seeds": len(recs)}
        for k in keys:
            vals = [float(x[k]) for x in recs if k in x and not np.isnan(float(x[k]))]
            r[f"{k}_mean"] = round(float(np.mean(vals)), 4) if vals else ""
            r[f"{k}_sd"] = round(float(np.std(vals)), 4) if vals else ""
        rows.append(r)

    csv_path = os.path.join(args.out_dir, "micro_ablations_summary.csv")
    json_path = os.path.join(args.out_dir, "micro_ablations_summary.json")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(json_path, "w") as f:
        json.dump({"seeds": seeds, "summary": rows}, f, indent=2)
    print(f"MICRO_ABLATIONS_DONE -> {csv_path}", flush=True)


if __name__ == "__main__":
    main()
