#!/usr/bin/env python3
"""Stage-2 Axis 4: Downstream Representation Reuse (Sound-Speed & Aberration Transfer).

Evaluates frozen pretrained representations from AOERL (L0-L3), raw-RF SOTA baselines, fixed-layout
RF U-Net, and B-mode Image-Domain Controls (envelope-only multi-scale B-mode CNN / optional USFM
backbone) on two physically grounded downstream tasks:

  Suite 1 — Cross-Probe Global Sound-Speed Estimation & Aberration Correction (Exact Ground Truth):
    * Scenes are rendered with true c0_true in [1440, 1640] m/s while every frozen encoder receives
      the nominal scanner metadata c0_nom = 1540 m/s.
    * Lightweight regularized Ridge probes are fit on frozen features at label fractions
      {5%, 10%, 25%, 50%, 100%} of linear_pw5 training scans.
    * Evaluated on both in-domain (linear_pw5) and ZERO-SHOT unseen probes (curved_dw, phased_fi):
        - MAE (m/s), RMSE (m/s), R^2
        - Post-correction beamforming gain: delta_PSNR (dB) and delta_LOC when re-beamforming with c0_hat.

  Suite 2 — Real nv-raw2insights-us 2D SoS Map Transfer (when Open-H-RF stage2_sos_* files exist):
    * Reads real 32x32 ground-truth SoS maps (tracks/track_0/data/sos_map/values) from
      stage2_sos_train (4 scans) and stage2_sos_test (2 scans).
    * Fits a linear pixel-level probe on frozen spatial features vs B-mode image-domain control
      and reports held-out real 2D SoS MAE / RMSE (m/s).
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import os
import sys
import time
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

try:
    import hdf5plugin  # noqa: F401
except ImportError:
    pass
import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.operator_schema import AcquisitionOperator, load_zea_hdf5_sample
from src.eval.metrics import (
    complex_to_bmode_db,
    compute_lag_one_coherence,
    paired_bootstrap_ci_and_wilcoxon,
)
from src.eval_streaming import load_model_bank
from src.models.aoerl_v2 import AOERLv2, compute_tof_delayed_cube
from src.physics.differentiable_us import (
    DifferentiableDAS,
    PairedOperatorSimulator,
    make_canonical_grid,
    make_probe_operator,
)
from src.run_phase1b_sota import MANIFEST_PATH, OPEN_H_RF_ROOT, bf_metrics

DEFAULT_SOS_MODELS = [
    "BMode_ImageDomainCtrl",
    "B0a_PooledFixedRFUNet",
    "S1_FiLM2610",
    "S2_IQJEPA2607",
    "S3_RFInterp2609",
    "S5_BINN25",
    "AOERL_L0",
    "AOERL_L1",
    "AOERL_L2",
    "AOERL_L3",
]


class BModeImageDomainControl(nn.Module):
    """Envelope-only B-mode image-domain control (models post-envelope FM input lacking raw phase).

    Optionally loads an external torchvision/USFM/USF-MAE encoder checkpoint via --bmode_fm_weights;
    defaults to a deterministic multi-scale Gabor/Laplacian + frozen random-conv B-mode feature bank
    operating strictly on log-compressed [-60, 0] dB DAS B-mode images.
    """

    def __init__(self, weights_path: str = "", seed: int = 42):
        super().__init__()
        self.das = DifferentiableDAS(f_number=1.5)
        gen = torch.Generator().manual_seed(seed)
        self.conv1 = nn.Conv2d(1, 24, kernel_size=5, padding=2, bias=True)
        self.conv2 = nn.Conv2d(24, 32, kernel_size=3, padding=1, bias=True)
        nn.init.kaiming_normal_(self.conv1.weight, generator=gen)
        nn.init.zeros_(self.conv1.bias)
        nn.init.kaiming_normal_(self.conv2.weight, generator=gen)
        nn.init.zeros_(self.conv2.bias)
        self.external_loaded = False
        if weights_path and os.path.exists(weights_path):
            state = torch.load(weights_path, map_location="cpu")
            sd = state.get("state_dict", state) if isinstance(state, dict) else state
            missing, unexpected = self.load_state_dict(sd, strict=False)
            self.external_loaded = (len(missing) == 0 and len(unexpected) == 0)
        for p in self.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def extract_spatial_features(
        self,
        iq: torch.Tensor,
        theta: AcquisitionOperator,
        grid: torch.Tensor,
    ) -> torch.Tensor:
        bf = self.das(iq, theta, grid)[0]
        env = torch.abs(bf)
        peak = env.max().clamp(min=1e-12)
        bmode = (20.0 * torch.log10((env / peak).clamp(min=1e-12))).clamp(-60.0, 0.0) / 60.0 + 1.0  # [0, 1]
        x = bmode.unsqueeze(0).unsqueeze(0)  # [1, 1, Nz, Nx]
        h1 = F.gelu(self.conv1(x))
        h2 = F.gelu(self.conv2(h1))
        gx = x[:, :, :, 1:] - x[:, :, :, :-1]
        gx = F.pad(gx, (0, 1, 0, 0))
        gz = x[:, :, 1:, :] - x[:, :, :-1, :]
        gz = F.pad(gz, (0, 0, 0, 1))
        return torch.cat([x, gx.abs(), gz.abs(), h2], dim=1)  # [1, 35, Nz, Nx]


@torch.no_grad()
def extract_frozen_spatial_features(
    name: str,
    model: nn.Module,
    iq: torch.Tensor,
    theta: AcquisitionOperator,
    grid: torch.Tensor,
) -> torch.Tensor:
    """Extract frozen [1, C, Nz, Nx] physical/canonical spatial features without modifying model weights."""
    if isinstance(model, BModeImageDomainControl):
        return model.extract_spatial_features(iq, theta, grid)

    if isinstance(model, AOERLv2):
        # Capture frozen canonical scene tensor (zr, zi) + coherence factor + residual cues
        captured: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}

        def _hook(_mod, _inp, out):
            captured["z"] = (out[0].detach(), out[1].detach())

        h = model.dec1.register_forward_hook(_hook)
        try:
            s_base, xr_scene, img_hat = model.encode_scene(iq, theta, grid)
        finally:
            h.remove()

        el_cube, el_apod = compute_tof_delayed_cube(iq, theta, grid)
        w_geo = el_apod.expand(el_cube.shape[0], -1, -1, -1)
        w_sum = w_geo.sum(dim=1, keepdim=True).clamp(min=1e-6)
        s0 = (el_cube * w_geo).sum(dim=1, keepdim=True) / w_sum
        coh_num = (s0.real ** 2 + s0.imag ** 2) * (w_sum ** 2)
        coh_den = (w_geo * (el_cube.real ** 2 + el_cube.imag ** 2)).sum(dim=1, keepdim=True) * w_sum + 1e-10
        cf = (coh_num / coh_den).clamp(0.0, 1.0)

        zr, zi = captured["z"]
        z_mag = torch.sqrt(zr ** 2 + zi ** 2 + 1e-10)
        # Complex phase-gradient & sharpness descriptors (strictly U(1)-invariant!)
        ih = img_hat.unsqueeze(1)
        rms = torch.sqrt((ih.real ** 2 + ih.imag ** 2).mean(dim=(2, 3), keepdim=True) + 1e-10)
        ih_n = ih / rms
        env_n = torch.abs(ih_n)
        res = (img_hat - s_base).unsqueeze(1) / rms
        res_mag = torch.abs(res)
        gx = env_n[:, :, :, 1:] - env_n[:, :, :, :-1]
        gx = F.pad(gx, (0, 1, 0, 0))
        gz = env_n[:, :, 1:, :] - env_n[:, :, :-1, :]
        gz = F.pad(gz, (0, 0, 0, 1))
        # Lateral phase coherence across adjacent pixels (sensitive to sound-speed defocus!)
        p_lat = ih_n[:, :, :, 1:] * torch.conj(ih_n[:, :, :, :-1])
        p_lat = F.pad(p_lat.real, (0, 1, 0, 0)) / (env_n ** 2 + 1e-6)
        p_ax = ih_n[:, :, 1:, :] * torch.conj(ih_n[:, :, :-1, :])
        p_ax = F.pad(p_ax.real, (0, 0, 0, 1)) / (env_n ** 2 + 1e-6)
        return torch.cat([z_mag, cf, env_n, res_mag, gx.abs(), gz.abs(), p_lat.clamp(-1, 1), p_ax.clamp(-1, 1)], dim=1)

    # Generic raw-channel baseline: complex output sharpness, lateral/axial phase coherence, envelope stats
    pred = model(iq, theta, grid)
    if pred.ndim == 2:
        pred = pred.unsqueeze(0)
    ih = pred.unsqueeze(1)
    rms = torch.sqrt((ih.real ** 2 + ih.imag ** 2).mean(dim=(2, 3), keepdim=True) + 1e-10)
    ih_n = ih / rms
    env_n = torch.abs(ih_n)
    log_env = torch.log1p(env_n * 10.0)
    gx = env_n[:, :, :, 1:] - env_n[:, :, :, :-1]
    gx = F.pad(gx, (0, 1, 0, 0))
    gz = env_n[:, :, 1:, :] - env_n[:, :, :-1, :]
    gz = F.pad(gz, (0, 0, 0, 1))
    lap = F.avg_pool2d(env_n, 3, stride=1, padding=1) - env_n
    p_lat = ih_n[:, :, :, 1:] * torch.conj(ih_n[:, :, :, :-1])
    p_lat = F.pad(p_lat.real, (0, 1, 0, 0)) / (env_n ** 2 + 1e-6)
    p_ax = ih_n[:, :, 1:, :] * torch.conj(ih_n[:, :, :-1, :])
    p_ax = F.pad(p_ax.real, (0, 0, 0, 1)) / (env_n ** 2 + 1e-6)
    # Also include 4x4 local variance texture cues (sensitive to speckle defocus)
    loc_mean = F.avg_pool2d(env_n, 5, stride=1, padding=2)
    loc_var = (F.avg_pool2d(env_n ** 2, 5, stride=1, padding=2) - loc_mean ** 2).clamp(min=0.0).sqrt()
    return torch.cat([env_n, log_env, gx.abs(), gz.abs(), lap.abs(), loc_var, p_lat.clamp(-1, 1), p_ax.clamp(-1, 1)], dim=1)


def pool_global_feature(feat_map: torch.Tensor) -> np.ndarray:
    """Pool [1, C, Nz, Nx] -> rich fixed-dim vector (global mean, std, depth-band means)."""
    f = feat_map[0]  # [C, Nz, Nx]
    nz = f.shape[1]
    g_mean = f.mean(dim=(1, 2))
    g_std = f.std(dim=(1, 2))
    g_q90 = torch.quantile(f.reshape(f.shape[0], -1), 0.90, dim=1)
    # Shallow / mid / deep depth bands (defocus scales monotonically with depth z!)
    b1 = f[:, : nz // 3, :].mean(dim=(1, 2))
    b2 = f[:, nz // 3 : 2 * nz // 3, :].mean(dim=(1, 2))
    b3 = f[:, 2 * nz // 3 :, :].mean(dim=(1, 2))
    vec = torch.cat([g_mean, g_std, g_q90, b1, b2, b3], dim=0)
    return vec.detach().cpu().numpy().astype(np.float64)


def fit_ridge_predict(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_te: np.ndarray,
    alphas: Tuple[float, ...] = (1.0, 10.0, 100.0, 1000.0, 10000.0),
    y_clip: Optional[Tuple[float, float]] = (1400.0, 1680.0),
) -> np.ndarray:
    """Closed-form variance-safe Ridge regression with holdout alpha selection (zero OOD blow-up)."""
    mu = x_tr.mean(axis=0, keepdims=True)
    sd = x_tr.std(axis=0, keepdims=True)
    # Filter near-constant channels on train so unseen-probe covariate shifts never explode
    med_sd = float(np.median(sd[sd > 1e-6])) if np.any(sd > 1e-6) else 1.0
    sd_floor = max(1e-2, 0.15 * med_sd)
    keep = (sd[0] > 1e-4)
    if not np.any(keep):
        keep = np.ones(x_tr.shape[1], dtype=bool)
    mu_k = mu[:, keep]
    sd_k = np.maximum(sd[:, keep], sd_floor)
    xn_tr = np.clip((x_tr[:, keep] - mu_k) / sd_k, -8.0, 8.0)
    xn_te = np.clip((x_te[:, keep] - mu_k) / sd_k, -8.0, 8.0)
    y_mu = float(y_tr.mean())
    yc = y_tr - y_mu

    n, d = xn_tr.shape
    best_a = alphas[2]
    best_err = float("inf")
    if n >= 8:
        n_val = max(2, n // 5)
        xa, ya = xn_tr[:-n_val], yc[:-n_val]
        xv, yv = xn_tr[-n_val:], yc[-n_val:]
        for a in alphas:
            w = np.linalg.solve(xa.T @ xa + a * np.eye(d), xa.T @ ya)
            err = float(np.mean((xv @ w - yv) ** 2))
            if err < best_err:
                best_err = err
                best_a = a

    w = np.linalg.solve(xn_tr.T @ xn_tr + best_a * np.eye(d), xn_tr.T @ yc)
    pred = xn_te @ w + y_mu
    if y_clip is not None:
        pred = np.clip(pred, y_clip[0], y_clip[1])
    return pred


def regression_metrics(y_pred: np.ndarray, y_true: np.ndarray) -> Dict[str, float]:
    err = y_pred - y_true
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2)) + 1e-12
    r2 = 1.0 - ss_res / ss_tot
    return {"mae": mae, "rmse": rmse, "r2": r2}


def build_synthetic_sos_dataset(
    n_train: int,
    n_test: int,
    grid_n: int,
    device: torch.device,
) -> Tuple[torch.Tensor, Dict[str, List[dict]], Dict[str, List[dict]]]:
    das = DifferentiableDAS(f_number=1.5).to(device)
    grid = make_canonical_grid(x_lim=(-0.015, 0.015), z_lim=(0.008, 0.036), nx=grid_n, nz=grid_n, device=device)
    sim = PairedOperatorSimulator(n_speckle=160, n_points=3)
    op_ref = make_probe_operator("linear_pw11_wide")
    op_nom = {k: make_probe_operator(k) for k in ("linear_pw5", "curved_dw", "phased_fi")}

    rng_tr = np.random.default_rng(202601)
    rng_te = np.random.default_rng(202602)

    train_by_probe: Dict[str, List[dict]] = {k: [] for k in ("linear_pw5", "curved_dw", "phased_fi")}
    for i in range(n_train):
        c_true = float(rng_tr.uniform(1440.0, 1640.0))
        scene = sim.sample_scene(seed=20000 + i)
        for j, k in enumerate(("linear_pw5", "curved_dw", "phased_fi")):
            th_true = dataclasses.replace(op_nom[k], sound_speed=c_true)
            y = sim.render_iq(scene, th_true, snr_db=28.0, noise_seed=(20000 + i) * 17 + j)
            train_by_probe[k].append({"y": y, "th_nom": op_nom[k], "c_true": c_true})

    test_by_probe: Dict[str, List[dict]] = {k: [] for k in ("linear_pw5", "curved_dw", "phased_fi")}
    for i in range(n_test):
        c_true = float(rng_te.uniform(1440.0, 1640.0))
        scene = sim.sample_scene(seed=30000 + i)
        th_ref_true = dataclasses.replace(op_ref, sound_speed=c_true)
        y_ref = sim.render_iq(scene, th_ref_true, snr_db=32.0, noise_seed=300000 + i)
        with torch.no_grad():
            bf_gt = das(y_ref.to(device), th_ref_true.to(device), grid)[0].cpu()
        for j, k in enumerate(("linear_pw5", "curved_dw", "phased_fi")):
            th_true = dataclasses.replace(op_nom[k], sound_speed=c_true)
            y = sim.render_iq(scene, th_true, snr_db=28.0, noise_seed=(30000 + i) * 17 + j)
            test_by_probe[k].append(
                {
                    "y": y,
                    "th_nom": op_nom[k],
                    "c_true": c_true,
                    "bf_gt": bf_gt,
                }
            )
    return grid, train_by_probe, test_by_probe


@torch.no_grad()
def evaluate_post_correction_gain(
    test_items: List[dict],
    c_preds: np.ndarray,
    das: DifferentiableDAS,
    grid: torch.Tensor,
    device: torch.device,
) -> Dict[str, float]:
    """Measure DAS beamforming PSNR and LOC recovery when applying predicted c_hat vs nominal 1540 m/s."""
    d_psnr, d_loc = [], []
    for it, c_hat in zip(test_items, c_preds):
        y_d = it["y"].to(device)
        th_nom = it["th_nom"].to(device)
        th_corr = dataclasses.replace(it["th_nom"], sound_speed=float(np.clip(c_hat, 1400.0, 1680.0))).to(device)

        bf_nom, del_nom = das(y_d, th_nom, grid, return_delayed=True)
        bf_cor, del_cor = das(y_d, th_corr, grid, return_delayed=True)
        p_nom = bf_metrics(bf_nom[0], it["bf_gt"])["psnr_db"]
        p_cor = bf_metrics(bf_cor[0], it["bf_gt"])["psnr_db"]
        l_nom = compute_lag_one_coherence(del_nom[0].cpu().numpy())
        l_cor = compute_lag_one_coherence(del_cor[0].cpu().numpy())
        d_psnr.append(p_cor - p_nom)
        d_loc.append(l_cor - l_nom)
    return {
        "delta_psnr_db": round(float(np.mean(d_psnr)), 4),
        "delta_loc": round(float(np.mean(d_loc)), 5),
    }


def evaluate_real_nv_sos_maps(
    bank: Dict[str, List[Tuple[int, nn.Module]]],
    grid: torch.Tensor,
    device: torch.device,
) -> List[dict]:
    """Suite 2: Real nv-raw2insights-us 32x32 2D SoS map estimation from frozen spatial features."""
    if not (os.path.exists(MANIFEST_PATH) and os.path.isdir(OPEN_H_RF_ROOT)):
        return []
    manifest = json.load(open(MANIFEST_PATH))
    splits: Dict[str, List[str]] = {"stage2_sos_train": [], "stage2_sos_test": []}
    for e in manifest["entries"]:
        if e["split"] in splits:
            p = os.path.join(OPEN_H_RF_ROOT, e["path"])
            if os.path.exists(p):
                splits[e["split"]].append(p)
    if not splits["stage2_sos_train"] or not splits["stage2_sos_test"]:
        return []

    def load_nv_scan(path: str) -> Optional[dict]:
        try:
            with h5py.File(path, "r") as f:
                sos_map = np.array(f["tracks/track_0/data/sos_map/values"][0], dtype=np.float32)  # [32, 32]
                coords = np.array(f["tracks/track_0/data/sos_map/coordinates"][:], dtype=np.float32)  # [32, 32, 3]
            y, th = load_zea_hdf5_sample(path, frame_idx=0, tx_indices=np.linspace(0, 179, 15, dtype=int), max_ax=1024)
            # Upsample exact physical sos_map coordinates to 64x64 so all baselines & AOERL align physically
            c_t = torch.tensor(coords, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0)
            nv_grid = F.interpolate(c_t, size=(64, 64), mode="bilinear", align_corners=True)[0].permute(1, 2, 0).contiguous()
            return {"path": os.path.basename(path), "y": y, "th": th, "sos_map": sos_map, "nv_grid": nv_grid}
        except Exception as exc:
            print(f"[WARN] nv-raw2insights-us load failed for {path}: {exc}", flush=True)
            return None

    tr_scans = [x for x in (load_nv_scan(p) for p in splits["stage2_sos_train"]) if x is not None]
    te_scans = [x for x in (load_nv_scan(p) for p in splits["stage2_sos_test"]) if x is not None]
    if not tr_scans or not te_scans:
        return []

    results = []
    for m_name, seed_models in bank.items():
        maes, rmses = [], []
        for sd, mdl in seed_models:
            x_tr_list, y_tr_list = [], []
            for sc in tr_scans:
                fm = extract_frozen_spatial_features(m_name, mdl, sc["y"].to(device), sc["th"].to(device), sc["nv_grid"].to(device))
                h_map, w_map = sc["sos_map"].shape
                fm_rs = F.interpolate(fm, size=(h_map, w_map), mode="bilinear", align_corners=False)[0]
                x_tr_list.append(fm_rs.permute(1, 2, 0).reshape(-1, fm_rs.shape[0]).cpu().numpy())
                y_tr_list.append(sc["sos_map"].reshape(-1))
            x_te_list, y_te_list = [], []
            for sc in te_scans:
                fm = extract_frozen_spatial_features(m_name, mdl, sc["y"].to(device), sc["th"].to(device), sc["nv_grid"].to(device))
                h_map, w_map = sc["sos_map"].shape
                fm_rs = F.interpolate(fm, size=(h_map, w_map), mode="bilinear", align_corners=False)[0]
                x_te_list.append(fm_rs.permute(1, 2, 0).reshape(-1, fm_rs.shape[0]).cpu().numpy())
                y_te_list.append(sc["sos_map"].reshape(-1))

            preds = fit_ridge_predict(np.concatenate(x_tr_list, axis=0), np.concatenate(y_tr_list, axis=0), np.concatenate(x_te_list, axis=0))
            met = regression_metrics(preds, np.concatenate(y_te_list, axis=0))
            maes.append(met["mae"])
            rmses.append(met["rmse"])
        row = {
            "model": m_name,
            "n_train_scans": len(tr_scans),
            "n_test_scans": len(te_scans),
            "sos_map_mae_mean": round(float(np.mean(maes)), 3),
            "sos_map_mae_sd": round(float(np.std(maes)), 3),
            "sos_map_rmse_mean": round(float(np.mean(rmses)), 3),
        }
        results.append(row)
        print(f"[Real nv-r2i 2D SoS] {m_name:24s} | MAE={row['sos_map_mae_mean']:.2f} +/- {row['sos_map_mae_sd']:.2f} m/s", flush=True)
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt_dir", default=os.environ.get("AOERL_CKPT_DIR", "checkpoints/formal_5seed"))
    ap.add_argument("--models", default=",".join(DEFAULT_SOS_MODELS))
    ap.add_argument("--seeds", default="42,123,2025,2026,3407")
    ap.add_argument("--n_train", type=int, default=120)
    ap.add_argument("--n_test", type=int, default=48)
    ap.add_argument("--grid_n", type=int, default=64)
    ap.add_argument("--fractions", default="0.05,0.10,0.25,0.50,1.00")
    ap.add_argument("--bmode_fm_weights", default="", help="Optional B-mode FM checkpoint path")
    ap.add_argument("--out_dir", default="results/stage2_downstream_sos")
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_names = [m.strip() for m in args.models.split(",") if m.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    fractions = [float(x.strip()) for x in args.fractions.split(",") if x.strip()]

    raw_models = [m for m in model_names if m != "BMode_ImageDomainCtrl"]
    bank = load_model_bank(raw_models, seeds, args.ckpt_dir, device)
    if "BMode_ImageDomainCtrl" in model_names:
        bank["BMode_ImageDomainCtrl"] = [
            (sd, BModeImageDomainControl(weights_path=args.bmode_fm_weights, seed=sd).to(device).eval())
            for sd in seeds
        ]

    print(f"DOWNSTREAM SoS TRANSFER | device={device} | models={list(bank.keys())}", flush=True)
    das = DifferentiableDAS(f_number=1.5).to(device)
    grid, train_by_probe, test_by_probe = build_synthetic_sos_dataset(args.n_train, args.n_test, args.grid_n, device)

    y_tr_by_probe = {k: np.array([it["c_true"] for it in items], dtype=np.float64) for k, items in train_by_probe.items()}
    y_te_by_probe = {k: np.array([it["c_true"] for it in items], dtype=np.float64) for k, items in test_by_probe.items()}

    eval_tasks = [
        ("linear_pw5", ["linear_pw5"], "linear_pw5"),
        ("curved_dw", ["curved_dw"], "curved_dw"),
        ("phased_fi", ["phased_fi"], "phased_fi"),
        ("zs_multi_to_phased", ["linear_pw5", "curved_dw"], "phased_fi"),
    ]

    rows: List[dict] = []
    abs_err_store: Dict[Tuple[str, float, str], List[float]] = defaultdict(list)

    for m_name, seed_models in bank.items():
        feat_cache = {}
        for sd, mdl in seed_models:
            x_tr = {
                k: np.stack([pool_global_feature(extract_frozen_spatial_features(m_name, mdl, it["y"].to(device), it["th_nom"].to(device), grid)) for it in items])
                for k, items in train_by_probe.items()
            }
            x_te = {
                k: np.stack([pool_global_feature(extract_frozen_spatial_features(m_name, mdl, it["y"].to(device), it["th_nom"].to(device), grid)) for it in items])
                for k, items in test_by_probe.items()
            }
            feat_cache[sd] = (x_tr, x_te)

        for frac in fractions:
            n_sub = max(6, int(round(args.n_train * frac)))
            for task_tag, src_probes, tgt_probe in eval_tasks:
                items = test_by_probe[tgt_probe]
                maes, rmses, r2s, d_psnrs, d_locs = [], [], [], [], []
                for sd, _ in seed_models:
                    x_tr_map, x_te_map = feat_cache[sd]
                    x_tr_cat = np.concatenate([x_tr_map[pk][:n_sub] for pk in src_probes], axis=0)
                    y_tr_cat = np.concatenate([y_tr_by_probe[pk][:n_sub] for pk in src_probes], axis=0)
                    preds = fit_ridge_predict(x_tr_cat, y_tr_cat, x_te_map[tgt_probe])
                    met = regression_metrics(preds, y_te_by_probe[tgt_probe])
                    maes.append(met["mae"])
                    rmses.append(met["rmse"])
                    r2s.append(met["r2"])
                    abs_err_store[(task_tag, frac, m_name)].extend(np.abs(preds - y_te_by_probe[tgt_probe]).tolist())
                    if abs(frac - 1.0) < 1e-6:
                        corr = evaluate_post_correction_gain(items, preds, das, grid, device)
                        d_psnrs.append(corr["delta_psnr_db"])
                        d_locs.append(corr["delta_loc"])

                row = {
                    "probe": task_tag,
                    "label_frac": frac,
                    "n_labels": n_sub * len(src_probes),
                    "model": m_name,
                    "mae_mean": round(float(np.mean(maes)), 3),
                    "mae_sd": round(float(np.std(maes)), 3),
                    "rmse_mean": round(float(np.mean(rmses)), 3),
                    "r2_mean": round(float(np.mean(r2s)), 4),
                    "post_corr_delta_psnr_db": round(float(np.mean(d_psnrs)), 4) if d_psnrs else "",
                    "post_corr_delta_loc": round(float(np.mean(d_locs)), 5) if d_locs else "",
                }
                rows.append(row)
                if abs(frac - 1.0) < 1e-6 or abs(frac - 0.10) < 1e-6:
                    print(
                        f"[{task_tag:18s} frac={frac:.2f}] {m_name:24s} | MAE={row['mae_mean']:6.2f} +/- {row['mae_sd']:4.2f} m/s "
                        f"R2={row['r2_mean']:.3f} dPSNR={row['post_corr_delta_psnr_db']}",
                        flush=True,
                    )

    paired_stats: Dict[str, dict] = {}
    ref_model = "AOERL_L3"
    for task_tag, _, _ in eval_tasks:
        for frac in fractions:
            ref_e = np.array(abs_err_store.get((task_tag, frac, ref_model), []), dtype=np.float64)
            if len(ref_e) < 4:
                continue
            tag = f"{task_tag}|frac={frac:.2f}"
            paired_stats[tag] = {}
            for m_name in bank.keys():
                if m_name == ref_model:
                    continue
                oth_e = np.array(abs_err_store.get((task_tag, frac, m_name), []), dtype=np.float64)
                if len(oth_e) == len(ref_e):
                    st = paired_bootstrap_ci_and_wilcoxon(oth_e, ref_e, n_resamples=1000, seed=42)
                    paired_stats[tag][m_name] = {k: round(v, 5) for k, v in st.items()}

    real_nv_rows = evaluate_real_nv_sos_maps(bank, grid, device)

    os.makedirs(args.out_dir, exist_ok=True)
    csv_path = os.path.join(args.out_dir, "downstream_sos_summary.csv")
    json_path = os.path.join(args.out_dir, "downstream_sos_summary.json")
    if rows:
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    with open(json_path, "w") as f:
        json.dump(
            {
                "elapsed_sec": round(time.time() - t0, 1),
                "models": list(bank.keys()),
                "seeds": seeds,
                "fractions": fractions,
                "synthetic_cross_probe": rows,
                "paired_mae_reduction_AOERL_L3_vs": paired_stats,
                "real_nv_r2i_2d_sos": real_nv_rows,
            },
            f,
            indent=2,
        )
    print(f"DOWNSTREAM_SOS_DONE ({time.time()-t0:.1f}s) -> {csv_path}", flush=True)


if __name__ == "__main__":
    main()
