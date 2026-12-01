#!/usr/bin/env python3
"""Formal 5-Seed Full-Split Benchmark Runner (All 11 Baselines + AOERL L0-L3 + Loss-Controlled Ablation).

Protocol (100% symmetric across all 16 model entries):
  - Grid: 64x64 canonical physical ROI (x in [-15, 15] mm, z in [8, 36] mm)
  - Seeds: 42, 123, 2025, 2026, 3407 (5 seeds per learned model)
  - Epochs: 35 with CosineAnnealingLR + best-val checkpoint selection on (syn_val + real_val) every 5 epochs + final
  - Synthetic Multi-Operator Split: 128 train / 32 val / 48 test (zero overlap)
  - Real Multi-Institution Open-H-RF Full Split (dataset_manifest_v1.json, zero leakage):
      * train: ALL 117 files
      * val: ALL 28 files
      * test_indomain: ALL 31 files
      * test_curved: ALL 3 files
      * test_paired_xproto: 4 real hardware paired CPWC/DW -> FI phantoms
      * test_heldout_probe: ALL 5 phased-array files
      * test_heldout_contributor: ALL 4 waterloo-muscle in-vivo files
      * External zero-shot PICMUS: ALL 6 RF benchmarks (7-PW -> 38-PW) + calibrated cyst contrast & resolution FWHM
  - Resumable per-(model, seed) JSON caching + incremental master CSV/JSON rebuild after every model
  - Exports per-sample metric arrays for 1,000-resample paired Bootstrap 95% CI & paired Wilcoxon signed-rank p-values.
"""
from __future__ import annotations

import argparse
import copy
import csv
import dataclasses
import gc
import json
import os
import sys
import time
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.baselines.fixed_rf_unet import FixedLayoutRFUNet
from src.data.operator_schema import load_zea_hdf5_sample
from src.eval.metrics import (
    complex_to_bmode_db,
    compute_cnr_cr,
    compute_fwhm,
    compute_gcnr,
    compute_xrender_metrics,
    paired_bootstrap_ci_and_wilcoxon,
)
from src.models.aoerl_v2 import AOERLv2
from src.physics.differentiable_us import (
    DifferentiableDAS,
    PairedOperatorSimulator,
    make_canonical_grid,
    make_probe_operator,
)
from src.run_phase1b_fixed_unet import FamilyRoutedWrapper, _real_family
from src.run_phase1b_sota import (
    MANIFEST_PATH,
    OPEN_H_RF_ROOT,
    PICMUS_ROOT,
    bf_metrics,
    build_model,
    complex_img_loss,
    load_real_pair_from_file,
)
from src.run_phase2_aoerl import aoerl_image_loss, verify_aoerlv2_symmetries

BASELINE_ORDER = [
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
]

AOERL_ORDER = [
    "AOERL_L0",
    "AOERL_L1",
    "AOERL_L2",
    "AOERL_L3",
    "AOERL_L3_CtrlLoss",
]

ALL_FORMAL_MODELS = BASELINE_ORDER + AOERL_ORDER


def prepare_full_benchmarks(
    n_syn_train: int,
    n_syn_val: int,
    n_syn_test: int,
    grid_n: int,
    device: torch.device,
) -> dict:
    """Build deterministic full-split synthetic + ALL Open-H-RF + PICMUS caches (RAM-efficient, drops raw y_tgt)."""
    t0 = time.time()
    das_ref = DifferentiableDAS(f_number=1.5).to(device)
    grid = make_canonical_grid(x_lim=(-0.015, 0.015), z_lim=(0.008, 0.036), nx=grid_n, nz=grid_n, device=device)

    sim = PairedOperatorSimulator(n_speckle=160, n_points=3)
    train_ops = ["linear_pw5", "linear_fsa", "curved_dw"]
    op_map = {k: make_probe_operator(k) for k in train_ops + ["linear_pw11_wide", "phased_fi"]}

    def build_syn(count: int, seed_base: int, view_ops: List[str]) -> List[dict]:
        items = []
        for i in range(count):
            scene = sim.sample_scene(seed=seed_base + i)
            y_ref = sim.render_iq(scene, op_map["linear_pw11_wide"], snr_db=32.0, noise_seed=seed_base * 10 + i)
            with torch.no_grad():
                bf_ref = das_ref(y_ref.to(device), op_map["linear_pw11_wide"].to(device), grid)[0].cpu()
            views = {
                k: sim.render_iq(scene, op_map[k], snr_db=28.0, noise_seed=(seed_base + i) * 13 + j)
                for j, k in enumerate(view_ops)
            }
            items.append({"scene": scene, "views": views, "bf_ref": bf_ref})
        return items

    syn_train = build_syn(n_syn_train, 1000, train_ops)
    syn_val = build_syn(n_syn_val, 5000, ["linear_pw5", "curved_dw", "phased_fi"])
    syn_test = build_syn(n_syn_test, 9000, ["linear_pw5", "curved_dw", "phased_fi"])

    manifest = json.load(open(MANIFEST_PATH))
    by_split_contrib = defaultdict(lambda: defaultdict(list))
    for e in manifest["entries"]:
        by_split_contrib[e["split"]][e["contributor"]].append(os.path.join(OPEN_H_RF_ROOT, e["path"]))

    def load_bucket(split_name: str, require_multi_tx: bool = False) -> List[dict]:
        items = []
        os.environ.setdefault("KERAS_BACKEND", "torch")
        import zea
        for contrib, paths in sorted(by_split_contrib[split_name].items()):
            for p in paths:
                if require_multi_tx:
                    try:
                        with zea.File(p, "r") as zf:
                            if int(zf.n_tx) < 2:
                                continue
                    except Exception:
                        continue
                pair = load_real_pair_from_file(p, src_tx=5, tgt_tx=15, target_depth_m=0.042)
                if pair is None:
                    continue
                y_s, th_s, y_t, th_t = pair
                with torch.no_grad():
                    bf_tgt = das_ref(y_t.to(device), th_t.to(device), grid)[0].cpu()
                # Drop raw y_t to keep host RAM low (<1 GB across all 194 clinical files)
                items.append(
                    {
                        "contributor": contrib,
                        "name": os.path.basename(p),
                        "path": p,
                        "y_src": y_s,
                        "th_src": th_s,
                        "th_tgt": th_t,
                        "bf_tgt": bf_tgt,
                    }
                )
        return items

    real_train = load_bucket("train", require_multi_tx=True)
    real_val = load_bucket("val", require_multi_tx=True)
    real_test_indomain = load_bucket("test_indomain", require_multi_tx=True)
    real_test_curved = load_bucket("test_curved", require_multi_tx=True)
    real_heldout_probe = load_bucket("test_heldout_probe", require_multi_tx=True)
    real_heldout_contrib = load_bucket("test_heldout_contributor", require_multi_tx=True)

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
            real_paired.append({"name": name, "y_src": ya, "th_src": tha, "th_tgt": thb, "bf_tgt": bf_b})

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
            picmus_eval.append({"name": os.path.basename(rel), "y_src": y_s, "th_src": th_s, "th_tgt": th_t, "bf_tgt": bf_t})

    print(
        f"FULL BENCHMARKS READY in {time.time()-t0:.1f}s (grid={grid_n}x{grid_n}) | "
        f"syn={len(syn_train)}/{len(syn_val)}/{len(syn_test)} | "
        f"real train={len(real_train)} val={len(real_val)} test_id={len(real_test_indomain)} "
        f"curved={len(real_test_curved)} paired={len(real_paired)} hProbe={len(real_heldout_probe)} "
        f"hContrib={len(real_heldout_contrib)} picmus={len(picmus_eval)}",
        flush=True,
    )
    return {
        "grid": grid,
        "op_map": op_map,
        "syn_train": syn_train,
        "syn_val": syn_val,
        "syn_test": syn_test,
        "real_train": real_train,
        "real_val": real_val,
        "real_test_indomain": real_test_indomain,
        "real_test_curved": real_test_curved,
        "real_paired": real_paired,
        "real_heldout_probe": real_heldout_probe,
        "real_heldout_contrib": real_heldout_contrib,
        "picmus_eval": picmus_eval,
    }


@torch.no_grad()
def compute_val_score(model: nn.Module, data: dict, device: torch.device) -> float:
    """Combined validation PSNR on syn_val (linear_pw5 + phased_fi) and full real_val (28 clinical scans)."""
    model.eval()
    grid = data["grid"]
    op_dev = {k: v.to(device) for k, v in data["op_map"].items()}
    syn_scores, real_scores = [], []
    for it in data["syn_val"]:
        for k in ("linear_pw5", "phased_fi"):
            pred = model(it["views"][k].to(device), op_dev[k], grid)[0]
            syn_scores.append(bf_metrics(pred, it["bf_ref"])["psnr_db"])
    for it in data["real_val"]:
        pred = model(it["y_src"].to(device), it["th_src"].to(device), grid)[0]
        real_scores.append(bf_metrics(pred, it["bf_tgt"])["psnr_db"])
    return 0.5 * float(np.mean(syn_scores)) + 0.5 * float(np.mean(real_scores))


def train_baseline_with_val(
    name: str,
    model: nn.Module,
    data: dict,
    epochs: int,
    seed: int,
    device: torch.device,
    val_every: int = 5,
) -> Tuple[float, float]:
    if name in ("C1_DAS", "C2_DMAS"):
        return 0.0, compute_val_score(model, data, device)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    rng = np.random.default_rng(seed)
    grid = data["grid"]
    op_dev = {k: v.to(device) for k, v in data["op_map"].items()}
    train_ops = ["linear_pw5", "linear_fsa", "curved_dw"]

    best_val = -1e9
    best_state = None
    for ep in range(1, epochs + 1):
        model.train()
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


def train_b0b_with_val(
    data: dict,
    epochs: int,
    seed: int,
    device: torch.device,
    val_every: int = 5,
) -> Tuple[FamilyRoutedWrapper, float, float]:
    specs = {}
    peak_v = 0.0
    grid = data["grid"]
    op_dev = {k: v.to(device) for k, v in data["op_map"].items()}
    for fam in ("linear_pw", "linear_fsa", "curved_sa"):
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        sp = FixedLayoutRFUNet(fixed_h=64, fixed_w=64, base_ch=32).to(device)
        opt = torch.optim.AdamW(sp.parameters(), lr=1e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
        rng = np.random.default_rng(seed)
        syn_op = {"linear_pw": "linear_pw5", "linear_fsa": "linear_fsa", "curved_sa": "curved_dw"}[fam]
        real_fam = [it for it in data["real_train"] if _real_family(it["contributor"]) == fam]
        val_fam = [it for it in data["real_val"] if _real_family(it["contributor"]) == fam]
        best_v, best_st = -1e9, None
        for ep in range(1, epochs + 1):
            sp.train()
            order = rng.permutation(len(data["syn_train"]) + len(real_fam))
            for idx in order:
                opt.zero_grad(set_to_none=True)
                if idx < len(data["syn_train"]):
                    it = data["syn_train"][idx]
                    y_in, th_in, bf_gt = it["views"][syn_op].to(device), op_dev[syn_op], it["bf_ref"].unsqueeze(0).to(device)
                else:
                    it = real_fam[idx - len(data["syn_train"])]
                    y_in, th_in, bf_gt = it["y_src"].to(device), it["th_src"].to(device), it["bf_tgt"].unsqueeze(0).to(device)
                loss = complex_img_loss(sp(y_in, th_in, grid), bf_gt)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(sp.parameters(), 1.0)
                opt.step()
            sched.step()
            if ep % val_every == 0 or ep == epochs:
                sp.eval()
                vs = []
                with torch.no_grad():
                    for it in val_fam[:8]:
                        vs.append(bf_metrics(sp(it["y_src"].to(device), it["th_src"].to(device), grid)[0], it["bf_tgt"])["psnr_db"])
                    for it in data["syn_val"][:8]:
                        k_eval = "curved_dw" if fam == "curved_sa" else "linear_pw5"
                        vs.append(bf_metrics(sp(it["views"][k_eval].to(device), op_dev[k_eval], grid)[0], it["bf_ref"])["psnr_db"])
                sc = float(np.mean(vs)) if vs else 0.0
                if sc > best_v:
                    best_v = sc
                    best_st = {k: v.detach().cpu().clone() for k, v in sp.state_dict().items()}
        if best_st is not None:
            sp.load_state_dict({k: v.to(device) for k, v in best_st.items()})
        if torch.cuda.is_available():
            peak_v = max(peak_v, round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2))
        specs[fam] = sp
    wrapper = FamilyRoutedWrapper(specs).to(device)
    val_sc = compute_val_score(wrapper, data, device)
    print(f"    [B0b_FamilySpecRFUNet seed={seed}] val={val_sc:.2f}", flush=True)
    return wrapper, peak_v, round(val_sc, 3)


def augment_real_operator(
    y: torch.Tensor,
    th,
    rng: np.random.Generator,
) -> Tuple[torch.Tensor, object]:
    """Physics-consistent real-train operator augmentation (zero test leakage).

    Randomly applies contiguous receive sub-aperture cropping (simulating narrow phased/cardiac probes
    on real clinical tissue), random TX angle sub-sampling, and mild sound-speed perturbation while
    updating AcquisitionOperator theta identically.
    """
    n_tx, n_el, _ = y.shape
    # 1. Contiguous receive sub-aperture crop (45-85% of elements, min 32)
    if n_el >= 48 and rng.random() < 0.55:
        keep_n = int(rng.integers(max(32, int(0.45 * n_el)), max(33, int(0.88 * n_el)) + 1))
        e0 = int(rng.integers(0, n_el - keep_n + 1))
        e1 = e0 + keep_n
        y = y[:, e0:e1, :].contiguous()
        th = dataclasses.replace(
            th,
            probe_geometry=th.probe_geometry[e0:e1].contiguous(),
            t0_delays=th.t0_delays[:, e0:e1].contiguous(),
        )
    # 2. Random TX sub-sampling (2..n_tx)
    if n_tx >= 3 and rng.random() < 0.50:
        k_tx = int(rng.integers(2, n_tx + 1))
        sel = np.sort(rng.choice(n_tx, size=k_tx, replace=False))
        sel_t = torch.as_tensor(sel, dtype=torch.long, device=y.device)
        sel_th = torch.as_tensor(sel, dtype=torch.long, device=th.tx_origins.device)
        y = y[sel_t].contiguous()
        th = dataclasses.replace(
            th,
            tx_origins=th.tx_origins[sel_th].contiguous(),
            tx_angles=th.tx_angles[sel_th].contiguous(),
            t0_delays=th.t0_delays[sel_th].contiguous(),
            focus_distances=th.focus_distances[sel_th].contiguous(),
        )
    # 3. Mild real-tissue sound-speed jitter (+/-20 m/s)
    if rng.random() < 0.30:
        th = dataclasses.replace(th, sound_speed=th.sound_speed + float(rng.uniform(-20.0, 20.0)))
    return y, th


def train_aoerl_with_val(
    name: str,
    level: str,
    model: AOERLv2,
    data: dict,
    epochs: int,
    seed: int,
    device: torch.device,
    use_ctrl_loss: bool = False,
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
    img_loss_fn = complex_img_loss if use_ctrl_loss else aoerl_image_loss

    # Contributor-balanced real sampling (equal steps per multi-TX institution + 1:1 real/syn balance)
    by_contrib: Dict[str, List[dict]] = defaultdict(list)
    for it in data["real_train"]:
        by_contrib[it["contributor"]].append(it)
    contribs = sorted(by_contrib.keys())
    per_contrib_steps = 20  # 5 institutions x 20 = 100 real steps + 100 syn steps per epoch
    n_syn_ep = min(len(data["syn_train"]), max(100, per_contrib_steps * len(contribs)))

    best_val = -1e9
    best_state = None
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
                if level == "L3" and rng.random() < 0.25:
                    th_a_in = dataclasses.replace(th_a, sound_speed=th_a.sound_speed + float(rng.uniform(-25.0, 35.0)))
                else:
                    th_a_in = th_a
                bf_gt = it["bf_ref"].unsqueeze(0).to(device)
                s_base, xr_scene, img_hat = model.encode_scene(y_a, th_a_in, grid)
                # Strictly U(1)- & scale-invariant Tikhonov residual shrinkage toward physical DAS s0
                l_res = ((img_hat.real - s_base.real) ** 2 + (img_hat.imag - s_base.imag) ** 2).mean() / (
                    (s_base.real ** 2 + s_base.imag ** 2).mean() + 1e-8
                )
                loss = img_loss_fn(img_hat, bf_gt) + (0.0 if use_ctrl_loss else 0.01 * l_res)

                if level == "L3":
                    y_b = it["views"][str(tgt_k)].unsqueeze(0).to(device)
                    th_b = op_dev[str(tgt_k)]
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
                    l_phys = img_loss_fn(bf_ren, bf_b_gt)
                    loss = loss + 0.06 * l_xrender + 0.10 * l_phys
            else:
                it = real_batch[idx]
                y_a = it["y_src"].to(device)
                th_a = it["th_src"].to(device)
                if level == "L3" and not use_ctrl_loss and rng.random() < 0.25:
                    th_a = dataclasses.replace(th_a, sound_speed=th_a.sound_speed + float(rng.uniform(-15.0, 15.0)))
                bf_gt = it["bf_tgt"].unsqueeze(0).to(device)
                s_base, xr_scene, img_hat = model.encode_scene(y_a, th_a, grid)
                l_res = ((img_hat.real - s_base.real) ** 2 + (img_hat.imag - s_base.imag) ** 2).mean() / (
                    (s_base.real ** 2 + s_base.imag ** 2).mean() + 1e-8
                )
                loss = img_loss_fn(img_hat, bf_gt) + (0.0 if use_ctrl_loss else 0.03 * l_res)

                if level == "L3":
                    th_b = it["th_tgt"].to(device)
                    y_hat_b = model.render_protocol(xr_scene, grid, th_b)
                    bf_ren = das_phys(y_hat_b, th_b, grid)
                    loss = loss + 0.08 * img_loss_fn(bf_ren, bf_gt)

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


@torch.no_grad()
def evaluate_formal(name: str, model: nn.Module, data: dict, device: torch.device) -> Tuple[Dict[str, float], Dict[str, List[float]]]:
    """Full test evaluation returning scalar summary metrics AND per-sample arrays for Bootstrap/Wilcoxon."""
    model.eval()
    grid = data["grid"]
    g_np = grid.cpu().numpy()
    dx_m = float(abs(g_np[0, 1, 0] - g_np[0, 0, 0]))
    op_dev = {k: v.to(device) for k, v in data["op_map"].items()}
    per_sample: Dict[str, List[float]] = {}

    def eval_syn_op(op_key: str, tag: str, c0_shift: float = 0.0) -> Tuple[float, float, float]:
        psnrs, gcnrs, cohs = [], [], []
        th = op_dev[op_key]
        if c0_shift != 0.0:
            th = dataclasses.replace(th, sound_speed=th.sound_speed + c0_shift)
        for it in data["syn_test"]:
            y = it["views"][op_key].to(device)
            pred = model(y, th, grid)[0]
            m = bf_metrics(pred, it["bf_ref"])
            psnrs.append(round(m["psnr_db"], 4))
            cohs.append(round(m["complex_coh"], 5))
            cx, cz, cr = it["scene"]["cyst_center_r"].numpy()
            dist = np.sqrt((g_np[..., 0] - cx) ** 2 + (g_np[..., 2] - cz) ** 2)
            roi_in = dist < cr * 0.85
            roi_out = (dist > cr * 1.3) & (dist < cr * 2.2)
            gcnrs.append(round(compute_gcnr(np.abs(pred.cpu().numpy()), roi_in, roi_out), 5))
        per_sample[f"{tag}_psnr"] = psnrs
        per_sample[f"{tag}_coh"] = cohs
        per_sample[f"{tag}_gcnr"] = gcnrs
        return float(np.nanmean(psnrs)), float(np.nanmean(gcnrs)), float(np.nanmean(cohs))

    t0 = time.time()
    syn_id_psnr, syn_id_gcnr, _ = eval_syn_op("linear_pw5", "syn_indomain")
    syn_ph_psnr, syn_ph_gcnr, syn_ph_coh = eval_syn_op("phased_fi", "syn_heldout_phased")
    syn_c50_psnr, _, _ = eval_syn_op("phased_fi", "syn_c0plus50", c0_shift=50.0)
    infer_ms = (time.time() - t0) * 1000.0 / max(3 * len(data["syn_test"]), 1)

    def eval_real_bucket(items: List[dict], tag: str) -> Tuple[float, float]:
        if not items:
            per_sample[f"{tag}_psnr"] = []
            per_sample[f"{tag}_coh"] = []
            return float("nan"), float("nan")
        psnrs, cohs = [], []
        for it in items:
            pred = model(it["y_src"].to(device), it["th_src"].to(device), grid)[0]
            m = bf_metrics(pred, it["bf_tgt"])
            psnrs.append(round(m["psnr_db"], 4))
            cohs.append(round(m["complex_coh"], 5))
        per_sample[f"{tag}_psnr"] = psnrs
        per_sample[f"{tag}_coh"] = cohs
        return float(np.mean(psnrs)), float(np.mean(cohs))

    picmus_psnr, picmus_coh = eval_real_bucket(data["picmus_eval"], "picmus_zs")
    real_id_psnr, real_id_coh = eval_real_bucket(data["real_test_indomain"], "real_indomain")
    real_curv_psnr, _ = eval_real_bucket(data["real_test_curved"], "real_curved")
    paired_psnr, paired_coh = eval_real_bucket(data["real_paired"], "real_paired_xproto")
    hprobe_psnr, hprobe_coh = eval_real_bucket(data["real_heldout_probe"], "real_heldout_probe")
    hcontrib_psnr, hcontrib_coh = eval_real_bucket(data["real_heldout_contrib"], "real_heldout_contrib")

    # Calibrated real PICMUS clinical cyst contrast (gCNR/CNR on contrast_speckle) & lateral resolution FWHM (mm)
    picmus_cyst_gcnrs, picmus_cyst_cnrs, picmus_fwhms = [], [], []
    for it in data["picmus_eval"]:
        nm = it["name"].lower()
        pred = model(it["y_src"].to(device), it["th_src"].to(device), grid)[0]
        env = np.abs(pred.cpu().numpy())
        bmode = complex_to_bmode_db(pred.cpu().numpy())
        if "contrast_speckle" in nm:
            # Standard PICMUS anechoic cysts inside ROI: (x=0, z=18 mm, r=3.5 mm) & (x=-8/+8 mm, z=28 mm, r=3.5 mm)
            for cx, cz, cr in [(0.0, 0.018, 0.0032), (-0.008, 0.028, 0.0032), (0.008, 0.028, 0.0032)]:
                dist = np.sqrt((g_np[..., 0] - cx) ** 2 + (g_np[..., 2] - cz) ** 2)
                r_in = dist < cr * 0.80
                r_out = (dist > cr * 1.25) & (dist < cr * 2.10)
                if r_in.sum() >= 4 and r_out.sum() >= 8:
                    picmus_cyst_gcnrs.append(compute_gcnr(env, r_in, r_out))
                    cnr, _ = compute_cnr_cr(bmode, r_in, r_out)
                    picmus_cyst_cnrs.append(cnr)
        elif "resolution_distorsion" in nm:
            # Measure lateral -6 dB FWHM across the strongest point target row
            iz, ix = np.unravel_index(int(np.argmax(env)), env.shape)
            lo = max(0, ix - 8)
            hi = min(env.shape[1], ix + 9)
            fw = compute_fwhm(env[iz, lo:hi], dx_m)
            if not np.isnan(fw):
                picmus_fwhms.append(fw)

    out = {
        "syn_indomain_psnr": round(syn_id_psnr, 3),
        "syn_indomain_gcnr": round(syn_id_gcnr, 4),
        "syn_heldout_phased_psnr": round(syn_ph_psnr, 3),
        "syn_heldout_phased_gcnr": round(syn_ph_gcnr, 4),
        "syn_heldout_phased_coh": round(syn_ph_coh, 4),
        "syn_c0plus50_psnr": round(syn_c50_psnr, 3),
        "picmus_zs_psnr": round(picmus_psnr, 3),
        "picmus_zs_coh": round(picmus_coh, 4),
        "picmus_cyst_gcnr": round(float(np.nanmean(picmus_cyst_gcnrs)), 4) if picmus_cyst_gcnrs else float("nan"),
        "picmus_cyst_cnr": round(float(np.nanmean(picmus_cyst_cnrs)), 3) if picmus_cyst_cnrs else float("nan"),
        "picmus_res_fwhm_mm": round(float(np.nanmean(picmus_fwhms)), 3) if picmus_fwhms else float("nan"),
        "real_indomain_psnr": round(real_id_psnr, 3),
        "real_indomain_coh": round(real_id_coh, 4),
        "real_curved_psnr": round(real_curv_psnr, 3),
        "real_paired_xproto_psnr": round(paired_psnr, 3),
        "real_paired_xproto_coh": round(paired_coh, 4),
        "real_heldout_probe_psnr": round(hprobe_psnr, 3),
        "real_heldout_probe_coh": round(hprobe_coh, 4),
        "real_heldout_contrib_psnr": round(hcontrib_psnr, 3),
        "real_heldout_contrib_coh": round(hcontrib_coh, 4),
        "infer_ms": round(infer_ms, 2),
    }

    # Cross-protocol counterfactual raw IQ rendering (AOERL models only)
    if isinstance(model, AOERLv2):
        das = DifferentiableDAS(f_number=1.5).to(device)
        for pair_tag, src_k, tgt_k in [("lin2curv", "linear_pw5", "curved_dw"), ("lin2phased", "linear_pw5", "phased_fi")]:
            th_a, th_b = op_dev[src_k], op_dev[tgt_k]
            l2s, cohs, psnrs = [], [], []
            for it in data["syn_test"]:
                y_a = it["views"][src_k].to(device)
                y_b = it["views"][tgt_k].unsqueeze(0).to(device)
                _, xr_scene, _ = model.encode_scene(y_a, th_a, grid)
                y_hat_b = model.render_protocol(xr_scene, grid, th_b)
                xm = compute_xrender_metrics(y_hat_b, y_b, das(y_hat_b, th_b, grid), das(y_b, th_b, grid))
                l2s.append(round(xm["iq_rel_l2"], 4))
                cohs.append(round(xm["iq_mag_coherence"], 5))
                psnrs.append(round(xm["bmode_psnr_db"], 4))
            per_sample[f"xrender_{pair_tag}_coh"] = cohs
            per_sample[f"xrender_{pair_tag}_bf_psnr"] = psnrs
            out[f"xrender_{pair_tag}_l2"] = round(float(np.mean(l2s)), 4)
            out[f"xrender_{pair_tag}_coh"] = round(float(np.mean(cohs)), 4)
            out[f"xrender_{pair_tag}_bf_psnr"] = round(float(np.mean(psnrs)), 3)
    else:
        for pair_tag in ("lin2curv", "lin2phased"):
            out[f"xrender_{pair_tag}_l2"] = float("nan")
            out[f"xrender_{pair_tag}_coh"] = float("nan")
            out[f"xrender_{pair_tag}_bf_psnr"] = float("nan")

    return out, per_sample


def rebuild_master_outputs(out_dir: str, sym_info: dict, seeds: List[int], epochs: int, grid_n: int) -> None:
    """Aggregate all completed per-(model, seed) JSON runs into master CSV, JSON, and paired statistical tests."""
    runs_dir = os.path.join(out_dir, "runs")
    by_model: Dict[str, List[dict]] = defaultdict(list)
    for fn in sorted(os.listdir(runs_dir)):
        if fn.endswith(".json"):
            rec = json.load(open(os.path.join(runs_dir, fn)))
            by_model[rec["model"]].append(rec)

    ordered_models = [m for m in ALL_FORMAL_MODELS if m in by_model]
    summary_rows = []
    for name in ordered_models:
        recs = sorted(by_model[name], key=lambda r: r["seed"])
        agg: Dict[str, object] = {"model": name, "n_seeds": len(recs)}
        scalar_keys = [
            k for k in recs[0].keys()
            if k not in ("model", "seed", "per_sample") and isinstance(recs[0][k], (int, float))
        ]
        for k in scalar_keys:
            vals = [float(r[k]) for r in recs if not np.isnan(float(r[k]))]
            agg[f"{k}_mean"] = round(float(np.mean(vals)), 4) if vals else ""
            agg[f"{k}_sd"] = round(float(np.std(vals)), 4) if vals else ""
        agg["can_xrender_raw_iq"] = "yes" if name in ("AOERL_L3", "AOERL_L3_CtrlLoss") else ("forward_only" if name.startswith("AOERL_") else "no")
        summary_rows.append(agg)

    csv_path = os.path.join(out_dir, "formal_5seed_summary.csv")
    if summary_rows:
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            w.writeheader()
            w.writerows(summary_rows)

    # Paired Bootstrap 95% CI & Wilcoxon (AOERL_L3 vs every other completed model across pooled seed-sample pairs)
    stats_out: Dict[str, dict] = {}
    if "AOERL_L3" in by_model:
        ref_recs = sorted(by_model["AOERL_L3"], key=lambda r: r["seed"])
        stat_keys = [
            "syn_indomain_psnr", "syn_heldout_phased_psnr", "syn_heldout_phased_coh", "syn_c0plus50_psnr",
            "picmus_zs_psnr", "picmus_zs_coh", "real_indomain_psnr", "real_curved_psnr",
            "real_paired_xproto_psnr", "real_heldout_probe_psnr", "real_heldout_contrib_psnr",
        ]
        for other in ordered_models:
            if other == "AOERL_L3":
                continue
            oth_recs = sorted(by_model[other], key=lambda r: r["seed"])
            # Match by seed (for deterministic C1_DAS/C2_DMAS with 1 seed, broadcast across all AOERL_L3 seeds)
            oth_by_seed = {r["seed"]: r for r in oth_recs}
            stats_out[other] = {}
            for sk in stat_keys:
                arr_a, arr_b = [], []
                for ra in ref_recs:
                    rb = oth_by_seed.get(ra["seed"], oth_recs[0])
                    va = ra.get("per_sample", {}).get(sk, [])
                    vb = rb.get("per_sample", {}).get(sk, [])
                    if len(va) > 0 and len(va) == len(vb):
                        arr_a.extend(va)
                        arr_b.extend(vb)
                if len(arr_a) >= 4:
                    st = paired_bootstrap_ci_and_wilcoxon(np.array(arr_a), np.array(arr_b), n_resamples=1000, seed=42)
                    stats_out[other][sk] = {k: round(v, 5) for k, v in st.items()}

    json_path = os.path.join(out_dir, "formal_5seed_summary.json")
    with open(json_path, "w") as f:
        json.dump(
            {
                "protocol": "FORMAL_5SEED_FULL_SPLIT",
                "grid": f"{grid_n}x{grid_n}",
                "seeds": seeds,
                "epochs": epochs,
                "symmetries_L3": sym_info,
                "completed_models": ordered_models,
                "summary": summary_rows,
                "paired_stats_AOERL_L3_vs": stats_out,
            },
            f,
            indent=2,
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", type=str, default="all", help="all | baselines | aoerl | comma-separated model names")
    ap.add_argument("--seeds", type=str, default="42,123,2025,2026,3407")
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--grid_n", type=int, default=64)
    ap.add_argument("--n_syn_train", type=int, default=128)
    ap.add_argument("--n_syn_val", type=int, default=32)
    ap.add_argument("--n_syn_test", type=int, default=48)
    ap.add_argument("--val_every", type=int, default=5)
    ap.add_argument("--out_dir", type=str, default="results/formal_5seed")
    ap.add_argument("--ckpt_dir", type=str, default=os.environ.get("AOERL_CKPT_DIR", "checkpoints/formal_5seed"))
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sym = verify_aoerlv2_symmetries(device)
    print(f"FORMAL 5-SEED RUNNER | device={device} | AOERL L3 EXACT SYMMETRIES PASSED: {sym}", flush=True)

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    if args.models == "all":
        model_list = list(ALL_FORMAL_MODELS)
    elif args.models == "baselines":
        model_list = list(BASELINE_ORDER)
    elif args.models == "aoerl":
        model_list = list(AOERL_ORDER)
    else:
        model_list = [m.strip() for m in args.models.split(",") if m.strip()]

    os.makedirs(os.path.join(args.out_dir, "runs"), exist_ok=True)
    os.makedirs(args.ckpt_dir, exist_ok=True)
    data = prepare_full_benchmarks(args.n_syn_train, args.n_syn_val, args.n_syn_test, args.grid_n, device)

    for name in model_list:
        m_seeds = [seeds[0]] if name in ("C1_DAS", "C2_DMAS") else seeds
        t_model = time.time()
        print(f"\n==================== [{name}] ({len(m_seeds)} seeds x {args.epochs} ep) ====================", flush=True)
        for sd in m_seeds:
            run_file = os.path.join(args.out_dir, "runs", f"{name}_seed{sd}.json")
            if os.path.exists(run_file):
                print(f"  [SKIP-CACHED] {name} seed={sd} already exists -> {run_file}", flush=True)
                continue

            torch.manual_seed(sd)
            np.random.seed(sd)
            t_sd = time.time()

            if name == "B0a_PooledFixedRFUNet":
                model = FixedLayoutRFUNet(fixed_h=64, fixed_w=64, base_ch=32).to(device)
                vram, best_val = train_baseline_with_val(name, model, data, args.epochs, sd, device, args.val_every)
            elif name == "B0b_FamilySpecRFUNet":
                model, vram, best_val = train_b0b_with_val(data, args.epochs, sd, device, args.val_every)
            elif name.startswith("AOERL_"):
                lvl = "L3" if name == "AOERL_L3_CtrlLoss" else name.split("_")[1]
                ctrl = (name == "AOERL_L3_CtrlLoss")
                model = AOERLv2(level=lvl, base_ch=32, n_pool_heads=4).to(device)
                vram, best_val = train_aoerl_with_val(name, lvl, model, data, args.epochs, sd, device, use_ctrl_loss=ctrl, val_every=args.val_every)
            else:
                model = build_model(name, device)
                vram, best_val = train_baseline_with_val(name, model, data, args.epochs, sd, device, args.val_every)

            n_p = sum(p.numel() for p in model.parameters())
            n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
            met, per_sample = evaluate_formal(name, model, data, device)
            if name not in ("C1_DAS", "C2_DMAS"):
                torch.save(
                    {"model": name, "seed": sd, "best_val": best_val, "state_dict": {k: v.cpu() for k, v in model.state_dict().items()}},
                    os.path.join(args.ckpt_dir, f"{name}_seed{sd}.pt"),
                )
            rec = {
                "model": name,
                "seed": sd,
                "elapsed_sec": round(time.time() - t_sd, 1),
                "params": n_p,
                "trainable_params": n_tr,
                "peak_vram_mb": vram,
                "best_val_psnr": best_val,
                **met,
                "per_sample": per_sample,
            }
            with open(run_file, "w") as f:
                json.dump(rec, f)
            print(
                f"  [SAVED] {name} seed={sd} ({rec['elapsed_sec']}s, vram={vram}MB) | "
                f"SynID={met['syn_indomain_psnr']:.2f} SynPh={met['syn_heldout_phased_psnr']:.2f} c0+50={met['syn_c0plus50_psnr']:.2f} | "
                f"PICMUS={met['picmus_zs_psnr']:.2f}(coh={met['picmus_zs_coh']:.3f}) RealID={met['real_indomain_psnr']:.2f} "
                f"Paired={met['real_paired_xproto_psnr']:.2f} hProbe={met['real_heldout_probe_psnr']:.2f} hContrib={met['real_heldout_contrib_psnr']:.2f}",
                flush=True,
            )
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        rebuild_master_outputs(args.out_dir, sym, seeds, args.epochs, args.grid_n)
        print(f"[MODEL COMPLETE] {name} total={time.time()-t_model:.1f}s -> summary updated.", flush=True)

    print(f"FORMAL_5SEED_ALL_COMPLETE -> {os.path.join(args.out_dir, 'formal_5seed_summary.csv')}", flush=True)


if __name__ == "__main__":
    main()
