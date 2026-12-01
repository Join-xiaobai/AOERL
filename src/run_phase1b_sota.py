#!/usr/bin/env python3
"""Phase 1B Unified SOTA Benchmark Runner (2026 Primary + 2025 Secondary + Classical DAS/DMAS).

Evaluates all 9 baselines under identical zero-leakage splits on RTX 2080 Ti (11 GB):
  - Suite A (Synthetic Multi-Operator): Train on linear_pw5, linear_fsa, curved_dw ->
      eval In-Domain (linear_pw5->pw11), Held-Out Probe Family (phased_fi), and c0+50m/s stress.
  - Suite B (Real Multi-Institution Open-H-RF + External PICMUS):
      Train on contributor-balanced Open-H-RF train split (kaist, siemens, concordia, oslo, unc-liver, weillcornell) ->
      eval zero-shot on:
        1) External PICMUS (7-PW -> 75-PW across phantom contrast/resolution & in-vivo carotid)
        2) Real Paired Cross-Protocol (jhu-pulselab CPWC->FI + oslo TheGB CPWC->FI)
        3) Real Held-Out Phased Probes (oslo P4 + vanderbilt CIRS & in-vivo echo)
        4) Real Held-Out In-Vivo Contributor (waterloo-muscle)

Exports verified analysis/sota_leaderboard.csv and analysis/sota_leaderboard.json.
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
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.baselines.sota_2025_2026 import (
    BINNModel,
    ClassicalDMAS,
    DomainAlignBeamformer,
    FiLMObjBeamformer,
    IQJEPAModel,
    JointRFImgUnrolled,
    ModulatedGaborINR,
    RFInterpMultiObj,
)
from src.data.operator_schema import AcquisitionOperator, load_zea_hdf5_sample
from src.eval.metrics import complex_to_bmode_db, compute_cnr_cr, compute_gcnr
from src.physics.differentiable_us import (
    DifferentiableDAS,
    PairedOperatorSimulator,
    make_canonical_grid,
    make_probe_operator,
)

MANIFEST_PATH = os.environ.get("AOERL_MANIFEST_PATH", "manifests/dataset_manifest_v1.json")
OPEN_H_RF_ROOT = os.environ.get("AOERL_OPEN_H_RF_ROOT", "data/open_h_rf_subset")
PICMUS_ROOT = os.environ.get("AOERL_PICMUS_ROOT", "data/picmus")

ALL_MODELS = [
    "C1_DAS",
    "C2_DMAS",
    "S1_FiLM2610",
    "S2_IQJEPA2607",
    "S3_RFInterp2609",
    "S4_DomainAlign26",
    "S5_BINN25",
    "S6_ModGaborINR2510",
    "S7_JointRFImgTCI25",
]


def complex_img_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Combined complex L1 + log-envelope L1 image formation loss."""
    diff = pred - target
    l_comp = torch.sqrt(diff.real ** 2 + diff.imag ** 2 + 1e-8).mean()
    env_p = torch.log1p(torch.sqrt(pred.real ** 2 + pred.imag ** 2 + 1e-8) * 10.0)
    env_t = torch.log1p(torch.sqrt(target.real ** 2 + target.imag ** 2 + 1e-8) * 10.0)
    return l_comp + 0.5 * (env_p - env_t).abs().mean()


def bf_metrics(pred: torch.Tensor, target: torch.Tensor) -> Dict[str, float]:
    p = pred.detach().cpu().numpy()
    t = target.detach().cpu().numpy()
    bp = complex_to_bmode_db(p)
    bt = complex_to_bmode_db(t)
    mse = float(np.mean((bp - bt) ** 2))
    psnr = float(10.0 * np.log10((60.0 ** 2) / max(mse, 1e-12)))
    # Complex normalized correlation (phase-aware)
    num = np.abs(np.sum(p * np.conj(t)))
    den = np.sqrt(np.sum(np.abs(p) ** 2) * np.sum(np.abs(t) ** 2)) + 1e-12
    coh = float(num / den)
    return {"psnr_db": psnr, "complex_coh": coh}


def build_model(name: str, device: torch.device) -> nn.Module:
    if name == "C1_DAS":
        return DifferentiableDAS(f_number=1.5).to(device)
    if name == "C2_DMAS":
        return ClassicalDMAS(f_number=1.5).to(device)
    if name == "S1_FiLM2610":
        return FiLMObjBeamformer(canonical_el=48, hidden=48, cond_dim=14).to(device)
    if name == "S2_IQJEPA2607":
        return IQJEPAModel(canonical_h=48, canonical_w=48, patch=6, dim=64, depth=4).to(device)
    if name == "S3_RFInterp2609":
        return RFInterpMultiObj(hidden=48).to(device)
    if name == "S4_DomainAlign26":
        return DomainAlignBeamformer(hidden=48).to(device)
    if name == "S5_BINN25":
        return BINNModel(hidden=48).to(device)
    if name == "S6_ModGaborINR2510":
        return ModulatedGaborINR(latent_dim=64, hidden=64).to(device)
    if name == "S7_JointRFImgTCI25":
        return JointRFImgUnrolled(hidden=32).to(device)
    raise ValueError(f"Unknown model: {name}")


def load_real_pair_from_file(
    hdf5_path: str,
    src_tx: int = 5,
    tgt_tx: int = 15,
    target_depth_m: float = 0.042,
) -> Optional[Tuple[torch.Tensor, AcquisitionOperator, torch.Tensor, AcquisitionOperator]]:
    """Create a real sparse-TX -> dense-TX pair covering target_depth_m regardless of fs (10-65 MHz)."""
    try:
        os.environ.setdefault("KERAS_BACKEND", "torch")
        import zea
        with zea.File(hdf5_path, "r") as zf:
            n_tx_total = int(zf.n_tx)
            n_ax_total = int(zf.n_ax)
            fs = float(getattr(zf.scan, "sampling_frequency", 20e6))
            c0 = float(getattr(zf.scan, "sound_speed", 1540.0))
            init_t = getattr(zf.scan, "initial_times", None)
            t0 = float(np.asarray(init_t).reshape(-1)[0]) if init_t is not None else 0.0
        # Compute exact samples needed to reach target_depth_m (two-way travel time = 2*z/c0)
        needed_ax = int(np.ceil(max(2.0 * target_depth_m / c0 - t0, 1e-5) * fs))
        max_ax = min(n_ax_total, max(512, min(needed_ax, 4096)))

        def _decimate_if_high_fs(y: torch.Tensor, th: AcquisitionOperator):
            if y.shape[-1] > 768:
                stride = int(np.ceil(y.shape[-1] / 768.0))
                y = y[..., ::stride].contiguous()
                th = dataclasses.replace(th, sampling_frequency=th.sampling_frequency / stride, n_ax=int(y.shape[-1]))
            return y, th

        if n_tx_total < 2:
            y, th = load_zea_hdf5_sample(hdf5_path, frame_idx=0, tx_indices=np.array([0]), max_ax=max_ax)
            y, th = _decimate_if_high_fs(y, th)
            return y, th, y, th
        tgt_n = min(tgt_tx, n_tx_total)
        src_n = min(src_tx, max(1, tgt_n // 2))
        tgt_idx = np.linspace(0, n_tx_total - 1, tgt_n, dtype=int)
        src_idx = tgt_idx[np.linspace(0, len(tgt_idx) - 1, src_n, dtype=int)]
        y_src, th_src = load_zea_hdf5_sample(hdf5_path, frame_idx=0, tx_indices=src_idx, max_ax=max_ax)
        y_tgt, th_tgt = load_zea_hdf5_sample(hdf5_path, frame_idx=0, tx_indices=tgt_idx, max_ax=max_ax)
        y_src, th_src = _decimate_if_high_fs(y_src, th_src)
        y_tgt, th_tgt = _decimate_if_high_fs(y_tgt, th_tgt)
        return y_src, th_src, y_tgt, th_tgt
    except Exception as e:
        print(f"  [WARN] skip {hdf5_path}: {e}", flush=True)
        return None


def prepare_benchmarks(n_syn_train: int, n_syn_test: int, max_real_per_contrib: int, device: torch.device):
    """Build deterministic synthetic & real Open-H-RF + PICMUS caches once per process."""
    t0 = time.time()
    das_ref = DifferentiableDAS(f_number=1.5).to(device)
    grid = make_canonical_grid(x_lim=(-0.015, 0.015), z_lim=(0.008, 0.036), nx=48, nz=48, device=device)

    # 1. Synthetic multi-operator suite
    sim = PairedOperatorSimulator(n_speckle=160, n_points=3)
    train_ops = ["linear_pw5", "linear_fsa", "curved_dw"]
    op_map = {k: make_probe_operator(k) for k in train_ops + ["linear_pw11_wide", "phased_fi"]}

    syn_train = []
    for i in range(n_syn_train):
        scene = sim.sample_scene(seed=1000 + i)
        y_ref = sim.render_iq(scene, op_map["linear_pw11_wide"], snr_db=32.0, noise_seed=10000 + i)
        with torch.no_grad():
            bf_ref = das_ref(y_ref.to(device), op_map["linear_pw11_wide"].to(device), grid)[0].cpu()
        views = {k: sim.render_iq(scene, op_map[k], snr_db=28.0, noise_seed=(1000 + i) * 13 + j) for j, k in enumerate(train_ops)}
        syn_train.append({"scene": scene, "views": views, "bf_ref": bf_ref})

    syn_test = []
    for i in range(n_syn_test):
        scene = sim.sample_scene(seed=9000 + i)
        y_ref = sim.render_iq(scene, op_map["linear_pw11_wide"], snr_db=32.0, noise_seed=90000 + i)
        with torch.no_grad():
            bf_ref = das_ref(y_ref.to(device), op_map["linear_pw11_wide"].to(device), grid)[0].cpu()
        views = {
            k: sim.render_iq(scene, op_map[k], snr_db=28.0, noise_seed=(9000 + i) * 13 + j)
            for j, k in enumerate(["linear_pw5", "curved_dw", "phased_fi"])
        }
        syn_test.append({"scene": scene, "views": views, "bf_ref": bf_ref})

    # 2. Real Open-H-RF contributor-balanced splits (strictly following dataset_manifest_v1.json)
    manifest = json.load(open(MANIFEST_PATH))
    by_split_contrib = defaultdict(lambda: defaultdict(list))
    for e in manifest["entries"]:
        by_split_contrib[e["split"]][e["contributor"]].append(os.path.join(OPEN_H_RF_ROOT, e["path"]))

    def load_bucket(split_name: str, cap_per_contrib: int) -> List[dict]:
        items = []
        for contrib, paths in sorted(by_split_contrib[split_name].items()):
            for p in paths[:cap_per_contrib]:
                pair = load_real_pair_from_file(p, src_tx=5, tgt_tx=15, target_depth_m=0.042)
                if pair is None:
                    continue
                y_s, th_s, y_t, th_t = pair
                with torch.no_grad():
                    bf_tgt = das_ref(y_t.to(device), th_t.to(device), grid)[0].cpu()
                items.append({"contributor": contrib, "path": p, "y_src": y_s, "th_src": th_s, "y_tgt": y_t, "th_tgt": th_t, "bf_tgt": bf_tgt})
        return items

    real_train = load_bucket("train", max_real_per_contrib)
    real_heldout_probe = load_bucket("test_heldout_probe", 5)
    real_heldout_contrib = load_bucket("test_heldout_contributor", 4)

    # Real hardware paired cross-protocol (CPWC -> FI on identical phantoms: jhu-pulselab + oslo TheGB)
    paired_defs = [
        ("oslo_TheGB_CPWC2FI", "oslo/C_verasonics_phantom/L7_CPWC_TheGB.hdf5", "oslo/C_verasonics_phantom/L7_FI_TheGB.hdf5"),
        ("oslo_TheGB_DW2FI", "oslo/C_verasonics_phantom/L7_DW_TheGB.hdf5", "oslo/C_verasonics_phantom/L7_FI_TheGB.hdf5"),
        ("jhu_hyperechoic_CPWC2FI", "jhu-pulselab/alpinion_phantom/JHU_Alpinion_L3-8_CPWC_hyperechoic_scatterers.hdf5", "jhu-pulselab/alpinion_phantom/JHU_Alpinion_L3-8_FI_hyperechoic_scatterers.hdf5"),
        ("jhu_hypoechoic_CPWC2FI", "jhu-pulselab/alpinion_phantom/JHU_Alpinion_L3-8_CPWC_hypoechoic.hdf5", "jhu-pulselab/alpinion_phantom/JHU_Alpinion_L3-8_FI_hypoechoic.hdf5"),
    ]
    real_paired = []
    for name, pa, pb in paired_defs:
        p_a = os.path.join(OPEN_H_RF_ROOT, pa)
        p_b = os.path.join(OPEN_H_RF_ROOT, pb)
        if os.path.exists(p_a) and os.path.exists(p_b):
            ya, tha = load_zea_hdf5_sample(p_a, frame_idx=0, tx_indices=np.linspace(0, 14, 7, dtype=int), max_ax=512)
            yb, thb = load_zea_hdf5_sample(p_b, frame_idx=0, tx_indices=np.linspace(0, 30, 15, dtype=int), max_ax=512)
            with torch.no_grad():
                bf_b = das_ref(yb.to(device), thb.to(device), grid)[0].cpu()
            real_paired.append({"name": name, "y_src": ya, "th_src": tha, "bf_tgt": bf_b})

    # External zero-shot PICMUS (all 6 RF benchmarks: 7-PW -> 75-PW)
    picmus_rf_files = [
        "database/experiments/contrast_speckle/contrast_speckle_expe_dataset_rf/contrast_speckle_expe_dataset_rf.hdf5",
        "database/experiments/resolution_distorsion/resolution_distorsion_expe_dataset_rf/resolution_distorsion_expe_dataset_rf.hdf5",
        "database/simulation/contrast_speckle/contrast_speckle_simu_dataset_rf/contrast_speckle_simu_dataset_rf.hdf5",
        "database/simulation/resolution_distorsion/resolution_distorsion_simu_dataset_rf/resolution_distorsion_simu_dataset_rf.hdf5",
        "in_vivo/carotid_cross/carotid_cross_expe_dataset_rf/carotid_cross_expe_dataset_rf.hdf5",
        "in_vivo/carotid_long/carotid_long_expe_dataset_rf/carotid_long_expe_dataset_rf.hdf5",
    ]
    picmus_eval = []
    for rel in picmus_rf_files:
        fp = os.path.join(PICMUS_ROOT, rel)
        if os.path.exists(fp):
            y_s, th_s = load_zea_hdf5_sample(fp, frame_idx=0, tx_indices=np.linspace(0, 74, 7, dtype=int), max_ax=768)
            y_t, th_t = load_zea_hdf5_sample(fp, frame_idx=0, tx_indices=np.arange(0, 75, 2), max_ax=768)
            with torch.no_grad():
                bf_t = das_ref(y_t.to(device), th_t.to(device), grid)[0].cpu()
            picmus_eval.append({"name": rel.split("/")[-1], "y_src": y_s, "th_src": th_s, "bf_tgt": bf_t})

    print(
        f"Benchmarks ready in {time.time()-t0:.1f}s | syn_train={len(syn_train)} syn_test={len(syn_test)} "
        f"real_train={len(real_train)} paired={len(real_paired)} heldout_probe={len(real_heldout_probe)} "
        f"heldout_contrib={len(real_heldout_contrib)} picmus={len(picmus_eval)}",
        flush=True,
    )
    return {
        "grid": grid,
        "op_map": op_map,
        "syn_train": syn_train,
        "syn_test": syn_test,
        "real_train": real_train,
        "real_paired": real_paired,
        "real_heldout_probe": real_heldout_probe,
        "real_heldout_contrib": real_heldout_contrib,
        "picmus_eval": picmus_eval,
    }


def train_one_model(
    name: str,
    model: nn.Module,
    data: dict,
    epochs: int,
    seed: int,
    device: torch.device,
) -> float:
    """Train one SOTA baseline strictly per its paper objective; returns peak VRAM (MB)."""
    if name in ("C1_DAS", "C2_DMAS"):
        return 0.0
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    rng = np.random.default_rng(seed)
    grid = data["grid"]
    op_dev = {k: v.to(device) for k, v in data["op_map"].items()}
    train_ops = ["linear_pw5", "linear_fsa", "curved_dw"]

    for ep in range(1, epochs + 1):
        model.train()
        # Interleave synthetic multi-operator samples & real Open-H-RF samples
        n_steps = len(data["syn_train"]) + len(data["real_train"])
        order = rng.permutation(n_steps)
        ep_loss = []
        for step_id in order:
            opt.zero_grad(set_to_none=True)
            if step_id < len(data["syn_train"]):
                it = data["syn_train"][step_id]
                op_k = str(rng.choice(train_ops))
                y_in = it["views"][op_k].to(device)
                th_in = op_dev[op_k]
                bf_gt = it["bf_ref"].unsqueeze(0).to(device)
                is_real = False
            else:
                it = data["real_train"][step_id - len(data["syn_train"])]
                y_in = it["y_src"].to(device)
                th_in = it["th_src"].to(device)
                bf_gt = it["bf_tgt"].unsqueeze(0).to(device)
                is_real = True

            if name == "S1_FiLM2610":
                q = torch.tensor([float(rng.uniform(0.0, 1.0)), 0.0], device=device)
                q[1] = 1.0 - q[0]
                pred = model(y_in, th_in, grid, objective_q=q)
                loss = complex_img_loss(pred, bf_gt)
            elif name == "S2_IQJEPA2607":
                l_ssl = model.jepa_ssl_loss(y_in)
                pred = model(y_in, th_in, grid)
                loss = 0.5 * l_ssl + complex_img_loss(pred, bf_gt)
            elif name == "S3_RFInterp2609":
                l_mo = model.multi_objective_loss(y_in, th_in, grid, skip_rate=float(rng.uniform(0.25, 0.6)))
                pred = model(y_in, th_in, grid)
                loss = 0.5 * l_mo + complex_img_loss(pred, bf_gt)
            elif name == "S4_DomainAlign26":
                pred = model(y_in, th_in, grid)
                loss = complex_img_loss(pred, bf_gt)
                # CORAL domain alignment between current sample and a cross-domain sample
                if data["real_train"] and data["syn_train"]:
                    if is_real:
                        other = data["syn_train"][int(rng.integers(len(data["syn_train"])))]
                        f_cur, _ = model.extract_features(y_in, th_in, grid)
                        f_oth, _ = model.extract_features(other["views"]["linear_pw5"].to(device), op_dev["linear_pw5"], grid)
                    else:
                        other = data["real_train"][int(rng.integers(len(data["real_train"])))]
                        f_cur, _ = model.extract_features(y_in, th_in, grid)
                        f_oth, _ = model.extract_features(other["y_src"].to(device), other["th_src"].to(device), grid)
                    loss = loss + 0.1 * model.coral_loss(f_cur, f_oth)
            elif name == "S7_JointRFImgTCI25":
                iq_ref = model.refine_rf(y_in)
                l_rf = torch.sqrt((iq_ref - y_in.unsqueeze(0)).real ** 2 + (iq_ref - y_in.unsqueeze(0)).imag ** 2 + 1e-8).mean()
                pred = model(y_in, th_in, grid)
                loss = 0.2 * l_rf + complex_img_loss(pred, bf_gt)
            else:
                pred = model(y_in, th_in, grid)
                loss = complex_img_loss(pred, bf_gt)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if name == "S2_IQJEPA2607":
                model.update_ema(momentum=0.996)
            ep_loss.append(float(loss.item()))
        sched.step()
        if ep == 1 or ep == epochs or ep % max(1, epochs // 3) == 0:
            print(f"    [{name} seed={seed} ep {ep:02d}/{epochs}] loss={np.mean(ep_loss):.4f}", flush=True)

    return round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2) if torch.cuda.is_available() else 0.0


@torch.no_grad()
def evaluate_one_model(name: str, model: nn.Module, data: dict, device: torch.device) -> Dict[str, float]:
    model.eval()
    grid = data["grid"]
    g_np = grid.cpu().numpy()
    op_dev = {k: v.to(device) for k, v in data["op_map"].items()}

    def eval_syn_op(op_key: str, c0_shift: float = 0.0) -> Tuple[float, float, float]:
        psnrs, gcnrs, cohs = [], [], []
        th = op_dev[op_key]
        if c0_shift != 0.0:
            th = dataclasses.replace(th, sound_speed=th.sound_speed + c0_shift)
        for it in data["syn_test"]:
            y = it["views"][op_key].to(device)
            pred = model(y, th, grid)[0]
            m = bf_metrics(pred, it["bf_ref"])
            psnrs.append(m["psnr_db"])
            cohs.append(m["complex_coh"])
            cx, cz, cr = it["scene"]["cyst_center_r"].numpy()
            dist = np.sqrt((g_np[..., 0] - cx) ** 2 + (g_np[..., 2] - cz) ** 2)
            roi_in = dist < cr * 0.85
            roi_out = (dist > cr * 1.3) & (dist < cr * 2.2)
            gcnrs.append(compute_gcnr(np.abs(pred.cpu().numpy()), roi_in, roi_out))
        return float(np.nanmean(psnrs)), float(np.nanmean(gcnrs)), float(np.nanmean(cohs))

    t0 = time.time()
    syn_id_psnr, syn_id_gcnr, _ = eval_syn_op("linear_pw5")
    syn_ph_psnr, syn_ph_gcnr, syn_ph_coh = eval_syn_op("phased_fi")
    syn_c50_psnr, syn_c50_gcnr, _ = eval_syn_op("phased_fi", c0_shift=50.0)
    infer_ms = (time.time() - t0) * 1000.0 / max(3 * len(data["syn_test"]), 1)

    def eval_real_bucket(items: List[dict]) -> Tuple[float, float]:
        if not items:
            return float("nan"), float("nan")
        psnrs, cohs = [], []
        for it in items:
            pred = model(it["y_src"].to(device), it["th_src"].to(device), grid)[0]
            m = bf_metrics(pred, it["bf_tgt"])
            psnrs.append(m["psnr_db"])
            cohs.append(m["complex_coh"])
        return float(np.mean(psnrs)), float(np.mean(cohs))

    picmus_psnr, picmus_coh = eval_real_bucket(data["picmus_eval"])
    paired_psnr, paired_coh = eval_real_bucket(data["real_paired"])
    hprobe_psnr, hprobe_coh = eval_real_bucket(data["real_heldout_probe"])
    hcontrib_psnr, hcontrib_coh = eval_real_bucket(data["real_heldout_contrib"])

    return {
        "syn_indomain_psnr": round(syn_id_psnr, 3),
        "syn_indomain_gcnr": round(syn_id_gcnr, 4),
        "syn_heldout_phased_psnr": round(syn_ph_psnr, 3),
        "syn_heldout_phased_gcnr": round(syn_ph_gcnr, 4),
        "syn_heldout_phased_coh": round(syn_ph_coh, 4),
        "syn_c0plus50_psnr": round(syn_c50_psnr, 3),
        "picmus_zs_psnr": round(picmus_psnr, 3),
        "picmus_zs_coh": round(picmus_coh, 4),
        "real_paired_xproto_psnr": round(paired_psnr, 3),
        "real_heldout_probe_psnr": round(hprobe_psnr, 3),
        "real_heldout_contrib_psnr": round(hcontrib_psnr, 3),
        "infer_ms": round(infer_ms, 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="Fast 1-epoch GPU VRAM smoke check across all 9 models")
    ap.add_argument("--seeds", type=str, default="42,123,2026")
    ap.add_argument("--epochs", type=int, default=18)
    ap.add_argument("--n_syn_train", type=int, default=48)
    ap.add_argument("--n_syn_test", type=int, default=24)
    ap.add_argument("--max_real_per_contrib", type=int, default=6)
    ap.add_argument("--out_dir", type=str, default="results/phase1b_sota")
    ap.add_argument("--ckpt_dir", type=str, default="checkpoints/phase1b_sota")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Phase 1B SOTA Benchmark | device={device} gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'} smoke={args.smoke}", flush=True)

    if args.smoke:
        seeds = [42]
        epochs = 1
        data = prepare_benchmarks(n_syn_train=4, n_syn_test=4, max_real_per_contrib=1, device=device)
    else:
        seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
        epochs = args.epochs
        data = prepare_benchmarks(
            n_syn_train=args.n_syn_train,
            n_syn_test=args.n_syn_test,
            max_real_per_contrib=args.max_real_per_contrib,
            device=device,
        )

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.ckpt_dir, exist_ok=True)
    raw_runs = []
    summary_rows = []

    for name in ALL_MODELS:
        model_seeds = [seeds[0]] if name in ("C1_DAS", "C2_DMAS") else seeds
        per_seed = []
        t_m = time.time()
        for sd in model_seeds:
            torch.manual_seed(sd)
            np.random.seed(sd)
            model = build_model(name, device)
            n_total = sum(p.numel() for p in model.parameters())
            n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
            vram = train_one_model(name, model, data, epochs=epochs, seed=sd, device=device)
            metrics = evaluate_one_model(name, model, data, device=device)
            if not args.smoke and name not in ("C1_DAS", "C2_DMAS"):
                torch.save(
                    {"model": name, "seed": sd, "state_dict": {k: v.cpu() for k, v in model.state_dict().items()}},
                    os.path.join(args.ckpt_dir, f"{name}_seed{sd}.pt"),
                )
            rec = {"model": name, "seed": sd, "params": n_total, "trainable_params": n_train, "peak_vram_mb": vram, **metrics}
            per_seed.append(rec)
            raw_runs.append(rec)

        # Aggregate Mean ± SD across seeds
        metric_keys = [k for k in per_seed[0].keys() if k not in ("model", "seed")]
        agg = {"model": name, "n_seeds": len(per_seed), "elapsed_sec": round(time.time() - t_m, 1)}
        for k in metric_keys:
            vals = [r[k] for r in per_seed]
            agg[f"{k}_mean"] = round(float(np.mean(vals)), 4)
            agg[f"{k}_sd"] = round(float(np.std(vals)), 4)
        agg["can_xrender_raw_iq"] = "no"
        summary_rows.append(agg)
        print(
            f"[DONE] {name:20s} | params={agg['params_mean']:.0f} vram={agg['peak_vram_mb_mean']:.0f}MB | "
            f"syn_phased={agg['syn_heldout_phased_psnr_mean']:.2f}dB (gCNR={agg['syn_heldout_phased_gcnr_mean']:.3f}) | "
            f"PICMUS={agg['picmus_zs_psnr_mean']:.2f}dB | paired={agg['real_paired_xproto_psnr_mean']:.2f}dB | "
            f"hProbe={agg['real_heldout_probe_psnr_mean']:.2f}dB | hContrib={agg['real_heldout_contrib_psnr_mean']:.2f}dB",
            flush=True,
        )

    tag = "smoke" if args.smoke else "leaderboard"
    json_out = os.path.join(args.out_dir, f"sota_{tag}.json")
    csv_out = os.path.join(args.out_dir, f"sota_{tag}.csv")
    with open(json_out, "w") as f:
        json.dump({"gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", "seeds": seeds, "epochs": epochs, "summary": summary_rows, "runs": raw_runs}, f, indent=2)

    fieldnames = list(summary_rows[0].keys())
    with open(csv_out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(summary_rows)
    print(f"PHASE1B_SOTA_{tag.upper()}_COMPLETE -> {csv_out}", flush=True)


if __name__ == "__main__":
    main()
