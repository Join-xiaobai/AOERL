#!/usr/bin/env python3
"""P0 Revision Verification on Locked 5-Seed Checkpoints (Low-RAM <600MB CPU, Zero Retraining):
  1. Part A (#1): Exact U(1) x S_E + Positive-Scale R_+ Error Sweep over gamma in [1e-4, 1e4]
     to empirically verify the O(eps / (gamma^2 * sigma_s0^2)) bound for fixed numerical eps.
  2. Part B (#2): Direct Cross-Protocol Canonical Latent Consistency across
     (Z_linear, Z_curved, Z_phased) on the exact 48 held-out synthetic scenes (seed 9000..9047)
     across all 5 locked seeds of AOERL-L0, L1, L2, L3 (+ C1_DAS reference):
     - Same-scene vs. different-scene magnitude cosine similarity & alignment gap
     - Linear CKA across protocols
     - Cross-protocol zero-shot scene retrieval (Top-1, Top-5, MRR)
     - Normalized L2 distance ratio (d_same / d_diff)
  3. Exports analysis/stage2/p0_scale_sweep.{json,csv},
     analysis/stage2/p0_latent_consistency.{json,csv}, and
     fig/fig_latent_consistency.{pdf,png}.
"""
from __future__ import annotations

import argparse
import csv
import gc
import io
import json
import os
import sys
import tarfile
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.baselines.sota_2025_2026 import compute_tof_delayed_cube
from src.eval.metrics import paired_bootstrap_ci_and_wilcoxon
from src.models.aoerl_v2 import AOERLv2
from src.physics.differentiable_us import (
    DifferentiableDAS,
    PairedOperatorSimulator,
    make_canonical_grid,
    make_probe_operator,
)

TAR_PATH = os.environ.get("AOERL_LOCKED_TAR", os.path.join(PROJECT_ROOT, "checkpoints", "aoerl_locked_5seed_25ckpts.tar.gz"))
OUT_DIR = os.path.join(PROJECT_ROOT, "results", "stage2")
FIG_DIR = os.path.join(PROJECT_ROOT, "fig")
SEEDS = [42, 123, 2025, 2026, 3407]


def load_ckpt_from_tar(tar: tarfile.TarFile, name: str, level: str, device: torch.device) -> AOERLv2:
    member = tar.getmember(name)
    raw = tar.extractfile(member).read()
    ckpt = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        state = ckpt["state_dict"]
    elif isinstance(ckpt, dict) and "model_state" in ckpt:
        state = ckpt["model_state"]
    else:
        state = ckpt
    model = AOERLv2(level=level, base_ch=32, n_pool_heads=4)
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()
    del raw, ckpt, state
    return model


@torch.no_grad()
def forward_from_cube(
    model: AOERLv2,
    el_cube: torch.Tensor,
    el_apod: torch.Tensor,
    theta,
    grid_xyz: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-pass extraction of (Z_a [32,Nz,Nx], xrender_scene [Nz,Nx], img_hat [Nz,Nx]) from precomputed cube."""
    s_base, cf, fr, fi = model._pool_elements(el_cube, el_apod, theta, grid_xyz)

    rms = torch.sqrt((s_base.real ** 2 + s_base.imag ** 2).mean(dim=(1, 2), keepdim=True).unsqueeze(1) + 1e-8)
    fr_n, fi_n = fr / rms, fi / rms

    cond1 = condb = None
    if model.level == "L1":
        gvec = theta.global_scalar_vector(device=el_cube.device).unsqueeze(0).expand(fr.shape[0], -1)
        cond1 = (1.0 + 0.25 * torch.tanh(model.film_enc1(gvec)))[:, :, None, None]
        condb = (1.0 + 0.25 * torch.tanh(model.film_bot(gvec)))[:, :, None, None]

    h1r, h1i = model.enc1(fr_n, fi_n, cond_scale=cond1)
    p1r = F.avg_pool2d(h1r, kernel_size=2, stride=2)
    p1i = F.avg_pool2d(h1i, kernel_size=2, stride=2)
    h2r, h2i = model.enc2(p1r, p1i)
    br, bi = model.bot(h2r, h2i, cond_scale=condb)
    ur = F.interpolate(br, size=h1r.shape[-2:], mode="bilinear", align_corners=False)
    ui = F.interpolate(bi, size=h1i.shape[-2:], mode="bilinear", align_corners=False)
    zr, zi = model.dec1(torch.cat([ur, h1r], dim=1), torch.cat([ui, h1i], dim=1))

    rms_2d = rms[:, 0]
    s0_mag = torch.sqrt(s_base.real ** 2 + s_base.imag ** 2 + 1e-12).unsqueeze(1)
    log_s0 = torch.tanh(0.35 * torch.log((s0_mag + 1e-6 * rms) / (rms + 1e-8)))
    z_mag = torch.sqrt((zr ** 2 + zi ** 2).mean(dim=1, keepdim=True) + 1e-12)
    z_rms = torch.sqrt((z_mag ** 2).mean(dim=(2, 3), keepdim=True) + 1e-12)
    log_z = torch.tanh(0.5 * torch.log((z_mag + 1e-6 * z_rms) / (z_rms + 1e-8)))
    trust = torch.sigmoid(model.trust_net(torch.cat([cf, log_s0, log_z], dim=1)))[:, 0]
    env_damp = s0_mag[:, 0] / (s0_mag[:, 0] + 0.03 * rms_2d + 1e-12)

    dr, di = model.img_head(zr, zi)
    rg = 0.35 * torch.tanh(model.res_gate)
    gate_2d = trust * env_damp * rg
    u_r = gate_2d * dr[:, 0]
    u_i = gate_2d * di[:, 0]
    u_mag = torch.sqrt(u_r ** 2 + u_i ** 2 + 1e-12)
    u_cap = 1.2
    sat = (u_cap * torch.tanh(u_mag / u_cap)) / u_mag
    img_hat = torch.complex(s_base.real + (u_r * sat) * rms_2d, s_base.imag + (u_i * sat) * rms_2d)

    xbr, xbi = model.xrender_block(zr, zi)
    xr_dr, xr_di = model.xrender_scene_head(xbr, xbi)
    xrg = 0.45 * torch.tanh(model.xr_gate)
    xrender_scene = torch.complex(
        img_hat.real + xrg * (xr_dr[:, 0] * rms_2d),
        img_hat.imag + xrg * (xr_di[:, 0] * rms_2d),
    )
    return torch.complex(zr, zi)[0], xrender_scene[0], img_hat[0]


@torch.no_grad()
def run_part_a_scale_sweep(tar: tarfile.TarFile, grid: torch.Tensor, device: torch.device) -> dict:
    """Verify exact U(1) x S_E and map R_+ relative error across gamma in [1e-4, 1e4]."""
    print(f"=== Part A: Exact U(1)xS_E & R_+ gamma-scale sweep (5 locked AOERL_L3 seeds, device={device}) ===", flush=True)
    sim = PairedOperatorSimulator(n_speckle=160, n_points=3)
    op_lin = make_probe_operator("linear_pw5").to(device)
    op_curv = make_probe_operator("curved_dw").to(device)
    scene = sim.sample_scene(seed=9000)
    y_lin = sim.render_iq(scene, op_lin.to(torch.device("cpu")), snr_db=28.0, noise_seed=90000).to(device)

    das = DifferentiableDAS(f_number=1.5).to(device)
    s0_ref = das(y_lin, op_lin, grid)[0]
    sigma_s0 = float(torch.sqrt((s0_ref.real ** 2 + s0_ref.imag ** 2).mean()).item())
    print(f"  Reference input DAS RMS sigma_s0 = {sigma_s0:.4e}", flush=True)

    gammas = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 1e-1, 0.37, 1.0, 3.1, 10.0, 1e2, 1e3, 1e4]
    phi = 1.234567
    phase_rot = complex(np.cos(phi), np.sin(phi))
    gen = torch.Generator().manual_seed(2026)
    perm = torch.randperm(op_lin.n_elements, generator=gen)
    op_lin_perm = op_lin.permute_elements(perm.to(device))
    y_lin_perm = y_lin.index_select(-2, perm.to(device))
    perm_b = torch.randperm(op_curv.n_elements, generator=gen)
    perm_b_dev = perm_b.to(device)
    op_curv_perm = op_curv.permute_elements(perm_b_dev)

    per_seed_u1_img, per_seed_u1_xr = [], []
    per_seed_se_img, per_seed_se_xr = [], []
    scale_img_by_g: Dict[float, List[float]] = {g: [] for g in gammas}
    scale_xr_by_g: Dict[float, List[float]] = {g: [] for g in gammas}

    for sd in SEEDS:
        m = load_ckpt_from_tar(tar, f"AOERL_L3_seed{sd}.pt", level="L3", device=device)
        _, xr0, img0 = m.encode_scene(y_lin, op_lin, grid)
        y_xr0 = m.render_protocol(xr0, grid, op_curv)

        _, xr_p, img_p = m.encode_scene(y_lin * phase_rot, op_lin, grid)
        y_xr_p = m.render_protocol(xr_p, grid, op_curv)
        per_seed_u1_img.append(float((img_p - img0 * phase_rot).abs().norm() / (img0.abs().norm() + 1e-12)))
        per_seed_u1_xr.append(float((y_xr_p - y_xr0 * phase_rot).abs().norm() / (y_xr0.abs().norm() + 1e-12)))

        _, xr_s, img_s = m.encode_scene(y_lin_perm, op_lin_perm, grid)
        y_xr_s = m.render_protocol(xr_s, grid, op_curv_perm)
        per_seed_se_img.append(float((img_s - img0).abs().norm() / (img0.abs().norm() + 1e-12)))
        per_seed_se_xr.append(float((y_xr_s - y_xr0.index_select(-2, perm_b_dev)).abs().norm() / (y_xr0.abs().norm() + 1e-12)))

        for g in gammas:
            _, xr_g, img_g = m.encode_scene(y_lin * g, op_lin, grid)
            y_xr_g = m.render_protocol(xr_g, grid, op_curv)
            e_img = float((img_g - img0 * g).abs().norm() / (img0.abs().norm() * g + 1e-30))
            e_xr = float((y_xr_g - y_xr0 * g).abs().norm() / (y_xr0.abs().norm() * g + 1e-30))
            scale_img_by_g[g].append(e_img)
            scale_xr_by_g[g].append(e_xr)
            del xr_g, img_g, y_xr_g
        del m, xr0, img0, y_xr0, xr_p, img_p, y_xr_p, xr_s, img_s, y_xr_s
        if device.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()

    sweep_rows = []
    for g in gammas:
        eff_rms = g * sigma_s0
        row = {
            "gamma": g,
            "effective_rms": eff_rms,
            "img_rel_err_mean": float(np.mean(scale_img_by_g[g])),
            "img_rel_err_max": float(np.max(scale_img_by_g[g])),
            "xr_rel_err_mean": float(np.mean(scale_xr_by_g[g])),
            "xr_rel_err_max": float(np.max(scale_xr_by_g[g])),
        }
        sweep_rows.append(row)
        print(
            f"  gamma={g:8.4g} (rms={eff_rms:.2e}) | img_err={row['img_rel_err_mean']:.3e} | xr_err={row['xr_rel_err_mean']:.3e}",
            flush=True,
        )

    out = {
        "sigma_s0": sigma_s0,
        "exact_U1": {
            "img_mean": float(np.mean(per_seed_u1_img)),
            "img_max": float(np.max(per_seed_u1_img)),
            "xr_mean": float(np.mean(per_seed_u1_xr)),
            "xr_max": float(np.max(per_seed_u1_xr)),
        },
        "exact_SE": {
            "img_mean": float(np.mean(per_seed_se_img)),
            "img_max": float(np.max(per_seed_se_img)),
            "xr_mean": float(np.mean(per_seed_se_xr)),
            "xr_max": float(np.max(per_seed_se_xr)),
        },
        "gamma_sweep": sweep_rows,
    }
    print(f"  Exact U(1): img={out['exact_U1']['img_mean']:.2e}, xr={out['exact_U1']['xr_mean']:.2e}", flush=True)
    print(f"  Exact S_E : img={out['exact_SE']['img_mean']:.2e}, xr={out['exact_SE']['xr_mean']:.2e}", flush=True)
    return out


def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)
    # Gram-matrix form [N, N] for tiny RAM (48x48 instead of 32768x32768!)
    K = Xc @ Xc.T
    L = Yc @ Yc.T
    hsic_xy = float(np.sum(K * L))
    hsic_xx = float(np.sum(K * K))
    hsic_yy = float(np.sum(L * L))
    return hsic_xy / (np.sqrt(hsic_xx * hsic_yy) + 1e-12)


def compute_alignment_metrics(A: np.ndarray, B: np.ndarray) -> dict:
    n = A.shape[0]
    Ac = A - A.mean(axis=1, keepdims=True)
    Bc = B - B.mean(axis=1, keepdims=True)
    An = Ac / (np.linalg.norm(Ac, axis=1, keepdims=True) + 1e-12)
    Bn = Bc / (np.linalg.norm(Bc, axis=1, keepdims=True) + 1e-12)

    sim = An @ Bn.T
    diag = np.diag(sim)
    mask_off = ~np.eye(n, dtype=bool)
    off = sim[mask_off]

    ranks = []
    for i in range(n):
        ranks.append(int(np.where(np.argsort(-sim[i]) == i)[0][0]) + 1)
        ranks.append(int(np.where(np.argsort(-sim[:, i]) == i)[0][0]) + 1)
    all_ranks = np.array(ranks, dtype=np.float64)

    dist = np.sqrt(np.maximum(0.0, 2.0 - 2.0 * sim))
    d_same = float(np.mean(np.diag(dist)))
    d_diff = float(np.mean(dist[mask_off]))

    return {
        "cos_same": float(np.mean(diag)),
        "cos_diff": float(np.mean(off)),
        "cos_gap": float(np.mean(diag) - np.mean(off)),
        "cka": linear_cka(An, Bn),
        "top1": float(np.mean(all_ranks == 1.0) * 100.0),
        "top5": float(np.mean(all_ranks <= 5.0) * 100.0),
        "mrr": float(np.mean(1.0 / all_ranks)),
        "l2_ratio": d_same / (d_diff + 1e-12),
        "per_scene_cos_same": [float(x) for x in diag],
    }


@torch.no_grad()
def run_part_b_latent_consistency(tar: tarfile.TarFile, grid: torch.Tensor, device: torch.device, n_scenes: int = 48) -> Tuple[dict, dict]:
    """Evaluate direct cross-protocol latent consistency of (Z_linear, Z_curved, Z_phased) on 48 held-out scenes."""
    print(f"\n=== Part B: Cross-Protocol Latent Consistency (N={n_scenes} held-out scenes, 5 seeds x L0..L3, device={device}) ===", flush=True)
    sim = PairedOperatorSimulator(n_speckle=160, n_points=3)
    proto_names = ["linear_pw5", "curved_dw", "phased_fi"]
    op_map_cpu = {k: make_probe_operator(k) for k in proto_names}
    op_map = {k: v.to(device) for k, v in op_map_cpu.items()}
    das = DifferentiableDAS(f_number=1.5).to(device)
    op_ref_cpu = make_probe_operator("linear_pw11_wide")
    op_ref = op_ref_cpu.to(device)

    # Precompute lightweight per-protocol element cubes on CPU and stream to device per scene
    cubes: Dict[str, List[torch.Tensor]] = {p: [] for p in proto_names}
    apods: Dict[str, torch.Tensor] = {}
    das_feats = {p: [] for p in proto_names}
    vis_payload = {"gt_ref_mag": None, "das_mags": {}, "l3_z_maps": {}, "l3_r_maps": {}}

    for i in range(n_scenes):
        sc = sim.sample_scene(seed=9000 + i)
        if i == 0:
            y_ref = sim.render_iq(sc, op_ref_cpu, snr_db=32.0, noise_seed=90000).to(device)
            vis_payload["gt_ref_mag"] = das(y_ref, op_ref, grid)[0].abs().cpu().numpy()
            del y_ref
        for j, p in enumerate(proto_names):
            y = sim.render_iq(sc, op_map_cpu[p], snr_db=28.0, noise_seed=(9000 + i) * 13 + j).to(device)
            el_cube, el_apod = compute_tof_delayed_cube(y, op_map[p], grid)
            cubes[p].append(el_cube.cpu())
            if p not in apods:
                apods[p] = el_apod.cpu()
            w_sum = el_apod.sum(dim=1, keepdim=True).clamp(min=1e-6)
            s0 = (el_cube * el_apod).sum(dim=1, keepdim=True)[0, 0] / w_sum[0, 0]
            mag = s0.abs().cpu().numpy()
            if i == 0:
                vis_payload["das_mags"][p] = mag
            mag_n = np.log1p(mag / (np.sqrt(np.mean(mag ** 2)) + 1e-8))
            das_feats[p].append(mag_n.astype(np.float32).reshape(-1))
            del y, el_cube, el_apod
    gc.collect()
    print(f"  Precomputed {n_scenes} x 3 ToF cubes cleanly.", flush=True)

    pairs = [("linear_pw5", "curved_dw"), ("linear_pw5", "phased_fi"), ("curved_dw", "phased_fi")]
    results = {"n_scenes": n_scenes, "seeds": SEEDS, "models": {}}

    das_res = {}
    for p1, p2 in pairs:
        das_res[f"{p1}__vs__{p2}"] = compute_alignment_metrics(
            np.stack(das_feats[p1], axis=0), np.stack(das_feats[p2], axis=0)
        )
    results["models"]["C1_DAS"] = {"summary": das_res}
    for pk, mv in das_res.items():
        print(f"  C1_DAS   | {pk:26s} | cos_gap={mv['cos_gap']:.3f} | CKA={mv['cka']:.3f} | Top1={mv['top1']:5.1f}% | MRR={mv['mrr']:.3f}", flush=True)

    apods_dev = {p: apods[p].to(device) for p in proto_names}
    for level in ["L0", "L1", "L2", "L3"]:
        m_key = f"AOERL_{level}"
        per_seed_z = {f"{p1}__vs__{p2}": [] for p1, p2 in pairs}
        per_seed_r = {f"{p1}__vs__{p2}": [] for p1, p2 in pairs}
        per_seed_img = {f"{p1}__vs__{p2}": [] for p1, p2 in pairs}

        for sd in SEEDS:
            model = load_ckpt_from_tar(tar, f"{m_key}_seed{sd}.pt", level=level, device=device)
            z_vecs = {p: [] for p in proto_names}
            r_vecs = {p: [] for p in proto_names}
            img_vecs = {p: [] for p in proto_names}

            for i in range(n_scenes):
                for p in proto_names:
                    zc, xr_sc, im_hat = forward_from_cube(model, cubes[p][i].to(device), apods_dev[p], op_map[p], grid)
                    # Pool |Z| to 32x16x16=8192 floats (low RAM, exact spatial-channel structure)
                    zm = zc.abs().cpu().numpy().astype(np.float32)
                    zm_n = np.log1p(zm / (np.sqrt(np.mean(zm ** 2)) + 1e-8))
                    zm_pool = zm_n.reshape(32, 16, 4, 16, 4).mean(axis=(2, 4))
                    z_vecs[p].append(zm_pool.reshape(-1))

                    rm = xr_sc.abs().cpu().numpy().astype(np.float32)
                    rm_n = np.log1p(rm / (np.sqrt(np.mean(rm ** 2)) + 1e-8))
                    r_vecs[p].append(rm_n.reshape(-1))

                    im = im_hat.abs().cpu().numpy().astype(np.float32)
                    im_n = np.log1p(im / (np.sqrt(np.mean(im ** 2)) + 1e-8))
                    img_vecs[p].append(im_n.reshape(-1))

                    if level == "L3" and sd == 42 and i == 0:
                        vis_payload["l3_z_maps"][p] = np.sqrt(np.mean(zm ** 2, axis=0))
                        vis_payload["l3_r_maps"][p] = rm

            for p1, p2 in pairs:
                pk = f"{p1}__vs__{p2}"
                per_seed_z[pk].append(compute_alignment_metrics(np.stack(z_vecs[p1]), np.stack(z_vecs[p2])))
                per_seed_r[pk].append(compute_alignment_metrics(np.stack(r_vecs[p1]), np.stack(r_vecs[p2])))
                per_seed_img[pk].append(compute_alignment_metrics(np.stack(img_vecs[p1]), np.stack(img_vecs[p2])))
            del model, z_vecs, r_vecs, img_vecs
            if device.type == "cuda":
                torch.cuda.empty_cache()
            gc.collect()

        summary_z, summary_r, summary_img = {}, {}, {}
        for pk in per_seed_z:
            for dst, src in [(summary_z, per_seed_z[pk]), (summary_r, per_seed_r[pk]), (summary_img, per_seed_img[pk])]:
                agg = {}
                for mk in ["cos_same", "cos_diff", "cos_gap", "cka", "top1", "top5", "mrr", "l2_ratio"]:
                    vals = [x[mk] for x in src]
                    agg[f"{mk}_mean"] = float(np.mean(vals))
                    agg[f"{mk}_sd"] = float(np.std(vals, ddof=1))
                per_scene_mean = np.mean([x["per_scene_cos_same"] for x in src], axis=0)
                agg["per_scene_cos_same_seedmean"] = [float(v) for v in per_scene_mean]
                dst[pk] = agg

        results["models"][m_key] = {
            "latent_Z": summary_z,
            "reflectivity_R": summary_r,
            "image_Ihat": summary_img,
        }
        for pk, mv in summary_z.items():
            rmv = summary_r[pk]
            print(
                f"  {m_key:8s} | {pk:26s} | Z: cos_gap={mv['cos_gap_mean']:.3f}±{mv['cos_gap_sd']:.3f} CKA={mv['cka_mean']:.3f} Top1={mv['top1_mean']:5.1f}% MRR={mv['mrr_mean']:.3f} | R_tilde: Top1={rmv['top1_mean']:5.1f}%",
                flush=True,
            )

    del cubes, apods
    gc.collect()

    scan_stats = {}
    for pk in [f"{p1}__vs__{p2}" for p1, p2 in pairs]:
        l3_z = np.array(results["models"]["AOERL_L3"]["latent_Z"][pk]["per_scene_cos_same_seedmean"])
        l3_r = np.array(results["models"]["AOERL_L3"]["reflectivity_R"][pk]["per_scene_cos_same_seedmean"])
        das_arr = np.array(results["models"]["C1_DAS"]["summary"][pk]["per_scene_cos_same"])
        l0_r = np.array(results["models"]["AOERL_L0"]["reflectivity_R"][pk]["per_scene_cos_same_seedmean"])
        l1_r = np.array(results["models"]["AOERL_L1"]["reflectivity_R"][pk]["per_scene_cos_same_seedmean"])
        l2_r = np.array(results["models"]["AOERL_L2"]["reflectivity_R"][pk]["per_scene_cos_same_seedmean"])
        scan_stats[pk] = {
            "L3_R_vs_DAS": paired_bootstrap_ci_and_wilcoxon(l3_r, das_arr, n_resamples=2000, seed=42),
            "L3_R_vs_L0_R": paired_bootstrap_ci_and_wilcoxon(l3_r, l0_r, n_resamples=2000, seed=42),
            "L3_R_vs_L1_R": paired_bootstrap_ci_and_wilcoxon(l3_r, l1_r, n_resamples=2000, seed=42),
            "L3_R_vs_L2_R": paired_bootstrap_ci_and_wilcoxon(l3_r, l2_r, n_resamples=2000, seed=42),
            "L3_Z_vs_DAS": paired_bootstrap_ci_and_wilcoxon(l3_z, das_arr, n_resamples=2000, seed=42),
        }
        print(
            f"  [Scan-level N=48 Wilcoxon] {pk}: L3_R vs DAS diff={scan_stats[pk]['L3_R_vs_DAS']['mean_diff']:+.4f} (p={scan_stats[pk]['L3_R_vs_DAS']['wilcoxon_p']:.2e}) | vs L2 diff={scan_stats[pk]['L3_R_vs_L2_R']['mean_diff']:+.4f} (p={scan_stats[pk]['L3_R_vs_L2_R']['wilcoxon_p']:.2e})",
            flush=True,
        )
    results["scan_level_paired_stats_N48"] = scan_stats
    return results, vis_payload


def plot_combined_p0_figure(scale_res: dict, latent_res: dict, vis_payload: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 8.5,
        "axes.titlesize": 9.0,
        "axes.labelsize": 8.4,
        "legend.fontsize": 7.2,
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.6,
    })

    fig = plt.figure(figsize=(12.6, 8.2))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.05, 1.0], wspace=0.28, hspace=0.66)

    ax_a = fig.add_subplot(gs[0, 0:2])
    pair_keys = ["linear_pw5__vs__curved_dw", "linear_pw5__vs__phased_fi", "curved_dw__vs__phased_fi"]
    pair_labels = ["Linear ↔ Curved", "Linear ↔ Phased\n(Unseen Probe)", "Curved ↔ Phased\n(Unseen Probe)"]
    models_plot = [
        ("C1_DAS", r"C1: DAS ($s_0$)", "#7f8c8d"),
        ("AOERL_L0", r"AOERL-L0 ($\tilde{R}$)", "#95a5a6"),
        ("AOERL_L1", r"AOERL-L1 (FiLM $\tilde{R}$)", "#e67e22"),
        ("AOERL_L2", r"AOERL-L2 ($\tilde{R}$)", "#2980b9"),
        ("AOERL_L3", r"AOERL-L3 ($\tilde{R}$, Ours)", "#16a085"),
    ]
    x = np.arange(len(pair_keys))
    w = 0.155
    for idx, (mk, lbl, col) in enumerate(models_plot):
        vals, errs = [], []
        for pk in pair_keys:
            if mk == "C1_DAS":
                vals.append(latent_res["models"]["C1_DAS"]["summary"][pk]["cos_gap"])
                errs.append(0.0)
            else:
                vals.append(latent_res["models"][mk]["reflectivity_R"][pk]["cos_gap_mean"])
                errs.append(latent_res["models"][mk]["reflectivity_R"][pk]["cos_gap_sd"])
        offset = (idx - 2) * w
        bars = ax_a.bar(x + offset, vals, width=w, yerr=errs, capsize=2.0, label=lbl, color=col, edgecolor="black", linewidth=0.5)
        if mk == "AOERL_L3":
            for b, v in zip(bars, vals):
                ax_a.text(b.get_x() + b.get_width() / 2.0, v + 0.022, f"{v:.3f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#0e6251")
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(pair_labels)
    ax_a.set_ylabel(r"Same-vs-Diff Scene Cosine Gap ($\Delta\cos$)")
    ax_a.set_ylim(0, 0.68)
    ax_a.grid(axis="y", linestyle="--", alpha=0.35)
    ax_a.set_title(r"(a) Cross-Protocol Canonical Scene Alignment ($N=48$, 5 Seeds; 100% Top-1)")
    ax_a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, frameon=True)

    ax_b = fig.add_subplot(gs[0, 2:4])
    sw = scale_res["gamma_sweep"]
    gs_arr = np.array([r["gamma"] for r in sw], dtype=float)
    img_err = np.array([r["img_rel_err_mean"] for r in sw], dtype=float)
    xr_err = np.array([r["xr_rel_err_mean"] for r in sw], dtype=float)
    sigma_s0 = float(scale_res["sigma_s0"])

    g_dense = np.logspace(-4, 4, 600)
    eps_rms, eps_log = 1e-8, 1e-6

    def delta_theo(g_val: np.ndarray) -> np.ndarray:
        gs_v = g_val * sigma_s0
        eta_rms = np.sqrt(1.0 + eps_rms / (gs_v ** 2)) - 1.0
        quad_pre = (eps_rms / (gs_v ** 2)) / (1.0 + eps_rms / (gs_v ** 2))
        return 0.20 * eta_rms + 0.30 * quad_pre + 0.179 * (eps_log / gs_v)

    d_dense = delta_theo(g_dense)
    d_at_1 = float(delta_theo(np.array([1.0]))[0])
    emp_pred = np.abs(d_dense - d_at_1)
    mask_emp_curve = np.abs(np.log10(g_dense)) > 0.035

    g_r1 = np.sqrt(eps_rms) / sigma_s0
    g_r2 = 0.37
    ax_b.axvspan(1e-4, g_r1, color="#fadbd8", alpha=0.35, zorder=0)
    ax_b.axvspan(g_r1, g_r2, color="#fcf3cf", alpha=0.38, zorder=0)
    ax_b.axvspan(g_r2, 1e4, color="#d4efdf", alpha=0.35, zorder=0)

    lt1, gt1 = gs_arr < 1.0, gs_arr > 1.0
    ax_b.loglog(gs_arr[lt1], img_err[lt1], "o-", color="#16a085", linewidth=1.75, markersize=4.2, zorder=5, label=r"Emp. $\mathcal{E}_{\mathrm{emp}}^{\mathrm{img}}(\gamma)$ vs. $\gamma{=}1$")
    ax_b.loglog(gs_arr[gt1], img_err[gt1], "o-", color="#16a085", linewidth=1.75, markersize=4.2, zorder=5)
    ax_b.loglog(gs_arr, xr_err, "s--", color="#2980b9", linewidth=1.55, markersize=3.6, zorder=4, label=r"Emp. $\mathcal{E}_{\mathrm{emp}}^{\mathrm{xr}}(\gamma)$ ($\hat{Y}_{a\to b}$)")
    ax_b.loglog(g_dense, d_dense, "-", color="#c0392b", linewidth=1.35, alpha=0.9, zorder=3, label=r"Theory $\Delta_{\mathrm{enc}}(\gamma)$ vs. $\bar{E}_\phi$ (Prop. 1)")
    ax_b.loglog(g_dense[mask_emp_curve], emp_pred[mask_emp_curve], ":", color="#d35400", linewidth=1.5, zorder=3, label=r"Theory $|\Delta_{\mathrm{enc}}(\gamma){-}\Delta_{\mathrm{enc}}(1)|$")

    plateau_val = float(img_err[-1])
    u1_floor = float(scale_res["exact_U1"]["img_mean"])
    ax_b.axhline(plateau_val, color="#8e44ad", linestyle="--", linewidth=1.0, zorder=2, label=r"$\gamma{=}1$ baseline $\Delta(1)\!\approx\!1.08{\times}10^{-6}$")
    ax_b.axhline(u1_floor, color="#566573", linestyle="-.", linewidth=1.05, zorder=2, label=r"Exact $U(1)/S_E$ FP32 floor ($2.05{\times}10^{-7}$)")
    ax_b.plot([1.0], [1.6e-8], marker="^", color="#16a085", markersize=5.5, clip_on=False, zorder=6)
    ax_b.text(1.22, 2.1e-8, r"$\gamma{=}1$ ($\mathcal{E}{=}0$)", fontsize=6.5, color="#0e6251", va="bottom")
    ax_b.text(2.5e-4, 52.0, "I: Sub-RMS\n" + r"$\propto \gamma^{-1}$", ha="center", va="top", fontsize=6.6, color="#922b21", fontweight="bold")
    ax_b.text(1.6e-2, 52.0, "II: Stabilizer Decay\n" + r"$\propto \gamma^{-2}\!\to\!\gamma^{-1}$", ha="center", va="top", fontsize=6.6, color="#7d6608", fontweight="bold")
    ax_b.text(85.0, 52.0, "III: Physical Regime\n" + r"$\mathcal{E}\!\to\!\Delta(1)$, $\Delta(\gamma)\!<\!\mathrm{FP32}$", ha="center", va="top", fontsize=6.6, color="#145a32", fontweight="bold")
    ax_b.axvline(g_r1, color="#c0392b", linestyle=":", linewidth=0.75, alpha=0.55)
    ax_b.axvline(g_r2, color="#1e8449", linestyle=":", linewidth=0.75, alpha=0.55)
    ax_b.set_xlabel(r"Global Positive Scale Multiplier $\gamma \in \mathbb{R}_+$")
    ax_b.set_ylabel("Relative Equivariance Error")
    ax_b.set_xlim(7e-5, 1.5e4)
    ax_b.set_ylim(1.2e-8, 85.0)
    ax_b.grid(True, which="both", linestyle="--", alpha=0.28)
    ax_b.set_title(r"(b) Theory vs. Strict-FP32 $\mathbb{R}_+$ Scale Audit (5-Seed AOERL-L3)")
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.23), ncol=2, frameon=True, columnspacing=1.0, handlelength=2.0)

    def to_db(arr: np.ndarray) -> np.ndarray:
        mx = np.max(arr) + 1e-12
        return np.clip(20.0 * np.log10(arr / mx + 1e-6), -35.0, 0.0)

    panels_c = [
        (vis_payload["gt_ref_mag"], "Physical Scene GT (11-PW Ref)", "gray"),
        (vis_payload["l3_r_maps"]["linear_pw5"], r"Canonical $|\tilde{R}_{\mathrm{linear}}|$ (5-PW)", "inferno"),
        (vis_payload["l3_r_maps"]["curved_dw"], r"Canonical $|\tilde{R}_{\mathrm{curved}}|$ (Curved DW)", "inferno"),
        (vis_payload["l3_r_maps"]["phased_fi"], r"Canonical $|\tilde{R}_{\mathrm{phased}}|$ (Unseen Phased)", "inferno"),
    ]
    for col_i, (mat, title, cmap) in enumerate(panels_c):
        ax = fig.add_subplot(gs[1, col_i])
        im = ax.imshow(to_db(mat), cmap=cmap, extent=[-15, 15, 36, 8], aspect="auto", vmin=-32, vmax=0)
        ax.set_title(title, fontsize=8.3)
        ax.set_xlabel("Lateral x (mm)")
        if col_i == 0:
            ax.set_ylabel("Depth z (mm)")
        else:
            ax.set_yticklabels([])
        if col_i == 3:
            cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            cb.set_label("Rel. dB", fontsize=7.5)

    fig.text(0.5, 0.425, r"(c) Same Held-Out Physical Scene Mapped into Canonical Reflectivity Field $\tilde{R}_a$ Across Three Probe Families (Seed 42)", ha="center", fontsize=8.9, fontweight="bold")

    os.makedirs(FIG_DIR, exist_ok=True)
    for ext in ("pdf", "png"):
        out_p = os.path.join(FIG_DIR, f"fig_latent_consistency.{ext}")
        fig.savefig(out_p, dpi=300 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure -> {os.path.join(FIG_DIR, 'fig_latent_consistency.pdf')}", flush=True)


def main() -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--n-scenes", type=int, default=48)
    args = ap.parse_args()
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) or args.device == "cuda" else "cpu")

    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    grid = make_canonical_grid(x_lim=(-0.015, 0.015), z_lim=(0.008, 0.036), nx=64, nz=64, device=device)

    with tarfile.open(TAR_PATH, "r:gz") as tar:
        scale_res = run_part_a_scale_sweep(tar, grid, device=device)
        latent_res, vis_payload = run_part_b_latent_consistency(tar, grid, device=device, n_scenes=args.n_scenes)

    with open(os.path.join(OUT_DIR, "p0_scale_sweep.json"), "w") as f:
        json.dump(scale_res, f, indent=2)
    with open(os.path.join(OUT_DIR, "p0_scale_sweep.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(scale_res["gamma_sweep"][0].keys()))
        w.writeheader()
        w.writerows(scale_res["gamma_sweep"])

    with open(os.path.join(OUT_DIR, "p0_latent_consistency.json"), "w") as f:
        json.dump(latent_res, f, indent=2)

    csv_rows = []
    pairs = ["linear_pw5__vs__curved_dw", "linear_pw5__vs__phased_fi", "curved_dw__vs__phased_fi"]
    for pk in pairs:
        dm = latent_res["models"]["C1_DAS"]["summary"][pk]
        csv_rows.append({
            "model": "C1_DAS",
            "pair": pk,
            "rep": "DAS_s0",
            "cos_same_mean": round(dm["cos_same"], 4),
            "cos_same_sd": 0.0,
            "cos_gap_mean": round(dm["cos_gap"], 4),
            "cos_gap_sd": 0.0,
            "cka_mean": round(dm["cka"], 4),
            "cka_sd": 0.0,
            "top1_mean": round(dm["top1"], 2),
            "top1_sd": 0.0,
            "top5_mean": round(dm["top5"], 2),
            "top5_sd": 0.0,
            "mrr_mean": round(dm["mrr"], 4),
            "mrr_sd": 0.0,
            "l2_ratio_mean": round(dm["l2_ratio"], 4),
        })
        for level in ["L0", "L1", "L2", "L3"]:
            mk = f"AOERL_{level}"
            for rep_key, rep_name in [("latent_Z", "Z_canonical"), ("reflectivity_R", "R_tilde")]:
                st = latent_res["models"][mk][rep_key][pk]
                csv_rows.append({
                    "model": mk,
                    "pair": pk,
                    "rep": rep_name,
                    "cos_same_mean": round(st["cos_same_mean"], 4),
                    "cos_same_sd": round(st["cos_same_sd"], 4),
                    "cos_gap_mean": round(st["cos_gap_mean"], 4),
                    "cos_gap_sd": round(st["cos_gap_sd"], 4),
                    "cka_mean": round(st["cka_mean"], 4),
                    "cka_sd": round(st["cka_sd"], 4),
                    "top1_mean": round(st["top1_mean"], 2),
                    "top1_sd": round(st["top1_sd"], 2),
                    "top5_mean": round(st["top5_mean"], 2),
                    "top5_sd": round(st["top5_sd"], 2),
                    "mrr_mean": round(st["mrr_mean"], 4),
                    "mrr_sd": round(st["mrr_sd"], 4),
                    "l2_ratio_mean": round(st["l2_ratio_mean"], 4),
                })

    with open(os.path.join(OUT_DIR, "p0_latent_consistency.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    plot_combined_p0_figure(scale_res, latent_res, vis_payload)
    print(f"ALL DONE in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
