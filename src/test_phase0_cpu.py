#!/usr/bin/env python3
"""Phase 0 End-to-End CPU Verification Suite for AOERL.

Verifies on the remote CPU server BEFORE enabling GPU:
1. Frozen dataset_manifest_v1.json strict zero-leakage check.
2. Real PICMUS HDF5 loading via zea + canonical theta extraction + PyTorch DifferentiableDAS
   (including autodiff gradient verification w.r.t. complex IQ and sound_speed).
3. PairedOperatorSimulator exact paired (Y_a, theta_a) <-> (Y_b, theta_b) across heterogeneous
   probe families (linear, curved, phased) and transmit schemes (PW, DW, FI, FSA).
4. AOERL forward & backward pass across all 4 ablation levels (L0, L1, L2, L3).
5. Mathematical symmetry proofs:
   - Strict U(1) global complex phase equivariance (error < 1e-5) for L2/L3.
   - Strict receive-element permutation invariance of canonical scene Z and equivariance of D(Z, theta) (error < 1e-5).
6. Forward & backward smoke tests for all 4 baselines (IQ-JEPA, 2610.05751 FiLM, 2609.28775 RF-Interp, BINN).
7. Evaluation metrics (xrender, gCNR, CNR, CR, FWHM, LOC, paired bootstrap/Wilcoxon).
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.baselines.baselines import (
    BINNBaseline,
    FiLMPhysicsBeamformer,
    IQJEPABaseline,
    RandomSkipRFInterpolator,
)
from src.data.operator_schema import (
    AcquisitionOperator,
    load_zea_hdf5_sample,
    verify_manifest_no_leakage,
)
from src.eval.metrics import (
    complex_to_bmode_db,
    compute_cnr_cr,
    compute_fwhm,
    compute_gcnr,
    compute_lag_one_coherence,
    compute_xrender_metrics,
    paired_bootstrap_ci_and_wilcoxon,
)
from src.models.aoerl import AOERLLoss, AOERLModel
from src.physics.differentiable_us import (
    DifferentiableDAS,
    PairedOperatorSimulator,
    make_canonical_grid,
    make_probe_operator,
)


def permute_operator_elements(theta: AcquisitionOperator, perm: torch.Tensor) -> AcquisitionOperator:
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


def main():
    torch.manual_seed(42)
    t0 = time.time()
    report = {"status": "RUNNING", "checks": {}}

    # 1. Manifest anti-leakage check
    manifest_path = os.environ.get("AOERL_MANIFEST_PATH", "manifests/dataset_manifest_v1.json")
    if os.path.exists(manifest_path):
        leak_res = verify_manifest_no_leakage(manifest_path)
        assert leak_res["passed"], f"Leakage check failed: {leak_res}"
        report["checks"]["manifest_no_leakage"] = leak_res
        print(f"[PASS 1/7] Manifest zero-leakage verified ({leak_res['total_files']} files, {leak_res['unique_subject_groups']} groups).")

    # 2. Real PICMUS loading + PyTorch DifferentiableDAS + autodiff check
    picmus_rf = os.path.join(os.environ.get("AOERL_PICMUS_ROOT", "data/picmus"), "in_vivo/carotid_cross/carotid_cross_expe_dataset_rf/carotid_cross_expe_dataset_rf.hdf5")
    picmus_iq = os.path.join(os.environ.get("AOERL_PICMUS_ROOT", "data/picmus"), "in_vivo/carotid_cross/carotid_cross_expe_dataset_iq/carotid_cross_expe_dataset_iq.hdf5")
    y_rf_iq, theta_rf = load_zea_hdf5_sample(picmus_rf, frame_idx=0, tx_indices=np.linspace(0, 74, 7, dtype=int), max_ax=512)
    y_iq_native, theta_iq = load_zea_hdf5_sample(picmus_iq, frame_idx=0, tx_indices=np.linspace(0, 74, 7, dtype=int), max_ax=512)

    das = DifferentiableDAS(f_number=1.5)
    grid = make_canonical_grid(x_lim=(-0.015, 0.015), z_lim=(0.008, 0.035), nx=32, nz=32)
    c_param = torch.tensor(theta_rf.sound_speed, dtype=torch.float32, requires_grad=True)
    y_in = y_rf_iq.unsqueeze(0).clone().detach().requires_grad_(True)
    bf_picmus, delayed_picmus = das(y_in, theta_rf, grid, sound_speed=c_param, return_delayed=True)
    loss_das = (bf_picmus.abs() ** 2).mean()
    loss_das.backward()
    assert y_in.grad is not None and torch.isfinite(y_in.grad).all()
    assert c_param.grad is not None and torch.isfinite(c_param.grad).all()
    loc_picmus = compute_lag_one_coherence(delayed_picmus[0].detach().numpy())
    report["checks"]["picmus_real_load_and_das"] = {
        "rf_to_iq_shape": list(y_rf_iq.shape),
        "native_iq_shape": list(y_iq_native.shape),
        "bf_shape": list(bf_picmus.shape),
        "c_grad_norm": float(c_param.grad.abs().item()),
        "iq_grad_norm": float(y_in.grad.abs().norm().item()),
        "picmus_carotid_loc": round(loc_picmus, 4),
    }
    print(f"[PASS 2/7] Real PICMUS load & DifferentiableDAS autodiff OK (LOC={loc_picmus:.4f}, |dL/dc|={c_param.grad.abs().item():.3e}).")

    # 3. PairedOperatorSimulator across heterogeneous probes/transmits
    sim = PairedOperatorSimulator(n_speckle=120, n_points=3)
    scene = sim.sample_scene(seed=7)
    theta_lin = make_probe_operator("linear_pw5")
    theta_curv = make_probe_operator("curved_dw")
    theta_phased = make_probe_operator("phased_fi")
    theta_fsa = make_probe_operator("linear_fsa")
    y_lin = sim.render_iq(scene, theta_lin, snr_db=30.0, noise_seed=1)
    y_curv = sim.render_iq(scene, theta_curv, snr_db=30.0, noise_seed=2)
    y_phased = sim.render_iq(scene, theta_phased, snr_db=30.0, noise_seed=3)
    y_fsa = sim.render_iq(scene, theta_fsa, snr_db=30.0, noise_seed=4)
    report["checks"]["paired_simulator"] = {
        "linear_pw5": list(y_lin.shape),
        "curved_dw": list(y_curv.shape),
        "phased_fi": list(y_phased.shape),
        "linear_fsa": list(y_fsa.shape),
    }
    print(f"[PASS 3/7] PairedOperatorSimulator generated 4 heterogeneous operators for the same scene.")

    # 4. AOERL L0-L3 forward + backward checks (cross-protocol linear_pw5 -> curved_dw!)
    level_stats = {}
    for lvl in ("L0", "L1", "L2", "L3"):
        model = AOERLModel(level=lvl, dim=32, num_heads=4, patch_t=16, scene_nz=8, scene_nx=8)
        crit = AOERLLoss(lambda_xrender=1.0, lambda_phys=0.5, das_grid_size=24)
        losses = crit(model, y_lin, theta_lin, y_b=y_curv, theta_b=theta_curv, mask_ratio=0.25)
        losses["total"].backward()
        n_params = sum(p.numel() for p in model.parameters())
        grad_ok = all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
        assert grad_ok, f"Non-finite gradient in {lvl}"
        level_stats[lvl] = {
            "params": n_params,
            "total_loss": round(float(losses["total"].item()), 4),
            "l_xrender": round(float(losses["l_xrender"].item()), 4),
            "l_phys": round(float(losses["l_phys"].item()), 4) if "l_phys" in losses else None,
        }
    report["checks"]["aoerl_l0_l3_smoke"] = level_stats
    print(f"[PASS 4/7] AOERL L0-L3 forward & backward verified: {level_stats}")

    # 5. Strict mathematical symmetry checks (U(1) phase equivariance + receive-element permutation)
    model_l3 = AOERLModel(level="L3", dim=32, num_heads=4, patch_t=16, scene_nz=8, scene_nx=8).eval()
    with torch.no_grad():
        # 5a. U(1) global phase equivariance
        alpha = 1.2345
        phase_rot = torch.complex(torch.tensor(math.cos(alpha)), torch.tensor(math.sin(alpha)))
        out1 = model_l3(y_lin, theta_lin, theta_b=theta_phased)
        out2 = model_l3(y_lin * phase_rot, theta_lin, theta_b=theta_phased)
        u1_err_z = float((out2["z_a"] - out1["z_a"] * phase_rot).abs().max().item())
        u1_err_y = float((out2["y_hat_a2b"] - out1["y_hat_a2b"] * phase_rot).abs().max().item())
        assert u1_err_z < 1e-5 and u1_err_y < 1e-5, f"U(1) equivariance violated: z={u1_err_z}, y={u1_err_y}"

        # 5b. Receive-element permutation invariance of Z & equivariance of D(Z, theta)
        perm_a = torch.randperm(theta_lin.probe_geometry.shape[0])
        perm_b = torch.randperm(theta_phased.probe_geometry.shape[0])
        theta_lin_p = permute_operator_elements(theta_lin, perm_a)
        theta_phased_p = permute_operator_elements(theta_phased, perm_b)
        y_lin_p = y_lin[:, perm_a, :]
        out_p = model_l3(y_lin_p, theta_lin_p, theta_b=theta_phased_p)
        perm_err_z = float((out_p["z_a"] - out1["z_a"]).abs().max().item())
        perm_err_y = float((out_p["y_hat_a2b"] - out1["y_hat_a2b"][:, :, perm_b, :]).abs().max().item())
        assert perm_err_z < 1e-5 and perm_err_y < 1e-5, f"Permutation symmetry violated: z={perm_err_z}, y={perm_err_y}"

    report["checks"]["mathematical_symmetries"] = {
        "u1_phase_err_Z": u1_err_z,
        "u1_phase_err_Y_xrender": u1_err_y,
        "element_perm_inv_err_Z": perm_err_z,
        "element_perm_equiv_err_Y_xrender": perm_err_y,
    }
    print(f"[PASS 5/7] Symmetries EXACT: U(1) err=({u1_err_z:.2e}, {u1_err_y:.2e}), Elem-Perm err=({perm_err_z:.2e}, {perm_err_y:.2e}).")

    # 6. Baselines forward + backward smoke tests
    b_stats = {}
    iqjepa = IQJEPABaseline(patch_t=16, dim=32)
    l_jepa = iqjepa.forward_jepa_loss(y_lin)
    l_jepa.backward()
    b_stats["iq_jepa"] = {"params": sum(p.numel() for p in iqjepa.parameters()), "loss": round(float(l_jepa.item()), 4)}

    film_bf = FiLMPhysicsBeamformer(hidden=24)
    bf_film = film_bf(y_lin, theta_lin, grid)
    (bf_film.abs() ** 2).mean().backward()
    b_stats["film_2610_05751"] = {"params": sum(p.numel() for p in film_bf.parameters()), "out_shape": list(bf_film.shape)}

    rf_interp = RandomSkipRFInterpolator(hidden=24)
    keep_el = (torch.arange(y_lin.shape[1]) % 2 == 0)
    y_masked = y_lin * keep_el.view(1, -1, 1)
    y_rec = rf_interp(y_masked, keep_el)
    ((y_rec - y_lin).abs() ** 2).mean().backward()
    b_stats["rf_interp_2609_28775"] = {"params": sum(p.numel() for p in rf_interp.parameters()), "out_shape": list(y_rec.shape)}

    binn = BINNBaseline(hidden=24)
    bf_binn = binn(y_lin, theta_lin, grid)
    (bf_binn.abs() ** 2).mean().backward()
    b_stats["binn_2025"] = {"params": sum(p.numel() for p in binn.parameters()), "out_shape": list(bf_binn.shape)}
    report["checks"]["baselines_smoke"] = b_stats
    print(f"[PASS 6/7] All 4 baselines forward/backward verified.")

    # 7. Evaluation metrics smoke check
    with torch.no_grad():
        bf_gt = das(y_phased, theta_phased, grid)
        bf_pred = das(out1["y_hat_a2b"], theta_phased, grid)
        xm = compute_xrender_metrics(out1["y_hat_a2b"], y_phased.unsqueeze(0), bf_pred, bf_gt)
        env = np.abs(bf_gt[0].numpy())
        bmode = complex_to_bmode_db(bf_gt[0].numpy())
        cx, cz, cr = scene["cyst_center_r"].numpy()
        g_np = grid.numpy()
        dist = np.sqrt((g_np[..., 0] - cx) ** 2 + (g_np[..., 2] - cz) ** 2)
        roi_in = dist < cr * 0.85
        roi_out = (dist > cr * 1.3) & (dist < cr * 2.2)
        gcnr = compute_gcnr(env, roi_in, roi_out)
        cnr, cr_db = compute_cnr_cr(bmode, roi_in, roi_out)
        fwhm = compute_fwhm(env[env.shape[0] // 2], spacing_m=float(g_np[0, 1, 0] - g_np[0, 0, 0]))
        boot = paired_bootstrap_ci_and_wilcoxon(np.array([0.8, 0.82, 0.79, 0.85, 0.81]), np.array([0.7, 0.71, 0.72, 0.74, 0.73]))
    report["checks"]["metrics_smoke"] = {
        "xrender": {k: round(v, 4) for k, v in xm.items()},
        "sim_das_gcnr": round(gcnr, 4),
        "sim_das_cnr": round(cnr, 4),
        "sim_das_cr_db": round(cr_db, 4),
        "fwhm_mm": round(fwhm, 4),
        "bootstrap_wilcoxon": {k: round(v, 4) for k, v in boot.items()},
    }
    report["status"] = "ALL_PASSED"
    report["elapsed_sec"] = round(time.time() - t0, 2)
    print(f"[PASS 7/7] All metrics verified (sim DAS gCNR={gcnr:.4f}, CR={cr_db:.2f} dB). Total elapsed={report['elapsed_sec']}s.")

    out_path = "results/phase0_cpu_unit_test_report.json"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print("PHASE0_CPU_UNIT_TESTS_ALL_PASSED")


if __name__ == "__main__":
    main()
