"""Portable repository path resolution with environment variable overrides."""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = Path(os.environ.get("AOERL_DATA_ROOT", str(REPO_ROOT / "data")))
MANIFEST_PATH = Path(
    os.environ.get("AOERL_MANIFEST_PATH", str(REPO_ROOT / "manifests" / "dataset_manifest_v1.json"))
)
OPEN_H_RF_ROOT = Path(os.environ.get("AOERL_OPEN_H_RF_ROOT", str(DATA_ROOT / "open_h_rf_subset")))
PICMUS_ROOT = Path(os.environ.get("AOERL_PICMUS_ROOT", str(DATA_ROOT / "picmus")))
RESULTS_ROOT = Path(os.environ.get("AOERL_RESULTS_DIR", str(REPO_ROOT / "results")))
CKPT_ROOT = Path(os.environ.get("AOERL_CKPT_DIR", str(REPO_ROOT / "checkpoints")))
HF_ENDPOINT = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
