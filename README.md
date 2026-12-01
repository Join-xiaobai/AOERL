# AOERL: Acquisition-Operator-Invariant Representation Learning for Physics-Guided Computational Ultrasound

PyTorch implementation of **AOERL** (*Acquisition-Operator-Invariant Representation Learning and Counterfactual Rendering for Physics-Guided Computational Ultrasound*).

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-green.svg)](requirements.txt)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)

---

## Overview

Pre-beamformed raw ultrasound channel data $Y \in \mathbb{C}^{M\times E\times T}$ tightly entangle underlying tissue reflectivity with probe geometry, transmit wavefront physics (`PW`, `DW`, `FI`, `FSA`), carrier/sampling frequencies $(f_c, f_s)$, and nominal sound speed $c_0$. **AOERL** (`405K` parameters) strictly separates exact physical symmetry groups from non-group continuous acquisition-operator variations:

- **Exact $(U(1)\times S_E)$ & Bounded Network-Level $\mathbb{R}_+$ Equivariance**: Bias-free complex convolutions, per-sample `ComplexRMSNorm2d`, radial `ScalePhaseModReLU2d`, and a globally $1$-Lipschitz unit-RMS radial residual saturation cap ($u_{\mathrm{cap}}=1.2$) anchored on untouched physical DAS $s_0$.
- **Continuous Dimensionless Wave-Geometry Attention**: Eliminates discrete probe IDs and fixed channel layouts via an 8-dimensional strictly bounded, frequency-free receive-element descriptor and 4-head aperture-safe adaptive apodization.
- **Disentangled Representation Hierarchy & Counterfactual Forward Renderer**: Separates the internal protocol-adaptive residual latent feature $Z_{\mathrm{res}}$ from the assembled canonical reflectivity field $\tilde{R}_a$, coupled with an analytically $(f_c, f_s)$-adaptive differentiable forward renderer $D_\psi(\tilde{R}_a, \theta_b)$ for anti-collapse cross-protocol raw-IQ synthesis.

<p align="center">
  <img src="assets/aoerl_paradigm.png" width="95%" alt="AOERL Paradigm Overview"/>
</p>

<p align="center">
  <img src="assets/aoerl_architecture.png" width="95%" alt="AOERL Architecture"/>
</p>

---

## Key Benchmark Highlights (5 Locked Seeds, Zero-Leakage Multi-Institutional Protocol)

| Method | Params | Unseen Phased (`SynPh`) | SoS Shift (`c0+50`) | External `PICMUS` | Multi-Inst. `RealID` | Real Cross-Protocol (`Paired`) | 5-Axis OOD Mean | Counterfactual `xRender BF` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `C1_DAS` (Classical) | 0 | 11.19 | 10.97 | 18.25 | 18.44 | 12.87 | 13.99 | — |
| `B0a` (Pooled Fixed RF U-Net) | 1,543.6K | 10.22 | 9.57 | 7.29 | 15.65 | 3.80 | 9.35 | — |
| `S1_FiLM-Obj-BF` (2026) | 465.6K | 13.20 | 12.65 | 13.84 | 17.50 | 9.59 | 13.36 | — |
| `S2_IQ-JEPA` (2026) | 1,353.9K | 11.13 | 10.89 | 18.19 | 18.41 | 12.83 | 13.91 | — |
| `S5_BINN` (2025) | 208.7K | 11.83 | 11.67 | 16.27 | 18.88 | 11.61 | 14.25 | — |
| **`AOERL-L3` (Ours)** | **405.0K** | **13.87 ± 0.14** | **13.48 ± 0.12** | **18.37 ± 0.13** | **19.33 ± 0.07** | **13.72 ± 0.13** | **15.53** | **15.84 ± 0.14** |

Additional verified highlights (see `results/stage2/` for exact per-seed JSON/CSV logs):
- **External `PICMUS` Sub-Pixel Physics**: `-29%` lateral FWHM (`0.89 mm` vs. `1.25 mm` DAS), `+0.84 dB` in-vivo carotid PSNR (`18.82` vs. `17.99 dB`), and highest complex coherence (`0.227`).
- **Hard-Negative Cross-Protocol Consistency (`N=256` + `384` Near-Duplicate Twins)**: Raises unseen `Linear↔Phased` hard-twin Top-1 from `46.7%` (DAS / untrained `RandInit`) to `55.2%` ($p=9.9\times 10^{-6}$) and multiplies within-group hard cosine gap by `2.6×–3.1×` ($p \le 7.2\times 10^{-10}$).
- **Dual-Hardware Real Paired Raw-IQ Validation (Verasonics L7-4 & Alpinion L3-8, 8 Directed Pairs)**: Achieves `14.90 ± 0.06 dB` cycle-consistent re-beamformed fidelity (`+1.22 dB` over analytical DAS forward splatting, Wilcoxon $p=0.0234$; `-5.61 dB` forward drop under physical TX mismatch), cleanly separated from hardware-limited sample-wise raw-IQ correlation.

---

## Repository Structure

```text
.
├── assets/                          # Paradigm and architecture overview figures
├── manifests/
│   ├── dataset_manifest_v1.json     # Deterministic 202-file / 10-institution Open-H-RF v1.1 manifest
│   └── formal_5seed_all70_sha256.txt # SHA-256 checksums of all 70 locked checkpoints
├── results/                         # Locked official 5-seed & Stage-2 quantitative CSV/JSON tables
├── scripts/
│   ├── download_open_h_rf_subset.py # Resumable manifest-driven Open-H-RF subset downloader
│   ├── download_picmus_and_check.py # PICMUS downloader & zea HDF5 schema verifier
│   └── list_open_h_rf_candidates.py # Open-H-RF file tree inspector
└── src/
    ├── paths.py                     # Centralized portable path & HF_ENDPOINT config
    ├── data/operator_schema.py      # Continuous acquisition operator theta & multi-family loader
    ├── physics/differentiable_us.py # Unified PW/DW/FI/FSA ToF, f-number apodization & forward renderer
    ├── models/aoerl_v2.py           # AOERL L0-L3 (Complex U-Net, element attention, radial cap, D_psi)
    ├── baselines/                   # Classical DAS/DMAS, Fixed-layout U-Nets (B0a/B0b), 2025-2026 SOTA (S1-S7)
    ├── eval/metrics.py              # B-mode PSNR/SSIM, coherence, gCNR/CNR/CR, sub-pixel FWHM
    ├── run_formal_5seed.py          # Symmetric 5-seed benchmark runner (AOERL + 11 external baselines)
    ├── run_micro_ablations.py       # 3-seed mechanistic micro-ablations (M1-M3)
    ├── eval_picmus_physics.py       # External PICMUS sub-pixel physics audit
    ├── eval_mismatched_operator.py  # Mismatched-operator & permutation control
    ├── eval_p0_scale_and_latent.py  # Strict-FP32 R_+ scale equivariance sweep
    ├── eval_p0_latent_v2.py         # N=256 + 384 hard-negative twin retrieval audit
    ├── eval_p0_real_paired_iq_v2.py # Dual-hardware 8-pair real raw-IQ counterfactual audit
    ├── eval_theta_stress.py         # 5-family extreme theta-perturbation stress curves
    ├── eval_downstream_sos.py       # Downstream 2D speed-of-sound transfer probe
    ├── eval_streaming.py            # Zero-storage HTTP-Range clinical streaming audit
    ├── generate_figures.py          # Vector figure generator
    └── build_paper_tables.py        # LaTeX table generator
```

---

## Installation

```bash
git clone https://github.com/Join-xiaobai/AOERL.git
cd AOERL
conda create -n aoerl python=3.10 -y
conda activate aoerl
pip install -r requirements.txt
```

Verify core physics and symmetry operators on CPU:

```bash
python -m src.test_phase0_cpu
```

---

## Dataset Preparation (100% Public Open-Access Data)

All experiments rely exclusively on public datasets (`CC BY 4.0`):
1. **Curated `Open-H-RF v1.1` Subset** (`nvidia/Open-H-RF`, 202 files across 10 institutions, `11.01 GB`) defined deterministically in `manifests/dataset_manifest_v1.json`.
2. **External `PICMUS`** (`zeahub/picmus`, all 16 files, `646 MB`).
3. **Zero-Storage Clinical Streaming Cohorts** (`waterloo-muscle` $N=16$, `vanderbilt` $N=20$), streamed bit-exact at frame 0 via HTTP-Range requests without permanent local storage.

Download the deterministic subsets into `./data/` (set `HF_ENDPOINT` if using a mirror):

```bash
python scripts/download_open_h_rf_subset.py
python scripts/download_picmus_and_check.py
```

Path defaults can be overridden via environment variables: `AOERL_DATA_ROOT`, `AOERL_MANIFEST_PATH`, `AOERL_OPEN_H_RF_ROOT`, `AOERL_PICMUS_ROOT`, `AOERL_CKPT_DIR`, `AOERL_RESULTS_DIR`, and `HF_ENDPOINT`.

---

## Training and Evaluation

### 1. Symmetric 5-Seed Multi-Institutional Benchmark
Train and evaluate `AOERL` (`L0`–`L3`, `L3-CtrlLoss`) and all 11 external baselines across the 5 locked seeds (`42, 123, 2025, 2026, 3407`):

```bash
python -m src.run_formal_5seed \
  --out_dir results/formal_5seed \
  --ckpt_dir checkpoints/formal_5seed
```

### 2. Mechanistic Micro-Ablations (`M1`–`M3`, 3 Seeds)
```bash
python -m src.run_micro_ablations \
  --out_dir results/stage2_micro_ablations \
  --ref_runs_dir results/formal_5seed/runs
```

### 3. Physics, Symmetry, Hardware Counterfactual, and OOD Audits
```bash
# External PICMUS sub-pixel physics
python -m src.eval_picmus_physics

# Mismatched-operator & permutation control
python -m src.eval_mismatched_operator

# Strict-FP32 R_+ scale sweep & N=256 / 384 hard-negative twin consistency
python -m src.eval_p0_scale_and_latent
python -m src.eval_p0_latent_v2

# Dual-hardware real paired raw-IQ counterfactual audit
python -m src.eval_p0_real_paired_iq_v2 --open-h-rf-root data/open_h_rf_subset

# 5-family extreme theta-perturbation stress curves
python -m src.eval_theta_stress

# Downstream 2D speed-of-sound probe
python -m src.eval_downstream_sos

# Zero-storage HTTP-Range clinical streaming audit
python -m src.eval_streaming
```

### Pretrained Checkpoints
The locked 5-seed AOERL checkpoint bundle (`aoerl_locked_5seed_25ckpts.tar.gz`, 25 checkpoints across `L0`–`L3` and `L3-CtrlLoss`, `36 MB`) is verified against `manifests/formal_5seed_all70_sha256.txt` and distributed via **GitHub Releases** (place under `checkpoints/` or point `AOERL_LOCKED_TAR` to its path).

---

## License

This project is released under the [MIT License](LICENSE). All underlying datasets (`Open-H-RF v1.1`, `PICMUS`) retain their respective `CC BY 4.0` licenses.
