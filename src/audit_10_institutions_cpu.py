#!/usr/bin/env python3
"""CPU Loader & Metadata Audit across all 10 downloaded Open-H-RF institutions + paired cross-protocol tracks."""
from __future__ import annotations

import json
import os
import sys
import traceback

import h5py
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data.operator_schema import load_zea_hdf5_sample

MANIFEST = os.environ.get("AOERL_MANIFEST_PATH", "manifests/dataset_manifest_v1.json")
DATA_ROOT = os.environ.get("AOERL_OPEN_H_RF_ROOT", "data/open_h_rf_subset")
OUT_JSON = "results/phase0_10inst_loader_audit.json"


def inspect_h5_data_keys(path: str):
    keys = {}
    with h5py.File(path, "r") as f:
        if "data" in f:
            for k in f["data"].keys():
                obj = f["data"][k]
                if isinstance(obj, h5py.Dataset):
                    keys[f"data/{k}"] = {"shape": list(obj.shape), "dtype": str(obj.dtype)}
    return keys


def main():
    manifest = json.load(open(MANIFEST))
    # Pick 1 representative file per contributor + all 8 paired cross-protocol files
    by_contrib = {}
    paired_files = []
    for e in manifest["entries"]:
        c = e["contributor"]
        if c not in by_contrib:
            by_contrib[c] = e
        if e["split"] == "test_paired_xproto":
            paired_files.append(e)

    targets = []
    seen = set()
    for c in sorted(by_contrib.keys()):
        e = by_contrib[c]
        targets.append(("contrib_rep", e))
        seen.add(e["path"])
    for e in paired_files:
        if e["path"] not in seen:
            targets.append(("paired_xproto", e))
            seen.add(e["path"])

    results = []
    n_ok = 0
    for tag, e in targets:
        full_p = os.path.join(DATA_ROOT, e["path"])
        rec = {
            "tag": tag,
            "contributor": e["contributor"],
            "path": e["path"],
            "split": e["split"],
            "manifest_probe_family": e["probe_family"],
            "manifest_tx_scheme": e["transmit_scheme"],
        }
        try:
            rec["h5_data_keys"] = inspect_h5_data_keys(full_p)
            y_iq, theta = load_zea_hdf5_sample(
                full_p, frame_idx=0, tx_indices=np.array([0, 1]) if True else None, max_ax=256
            )
            # Re-try with tx_indices=None if n_tx==1
            rec["ok"] = True
            rec["loaded_shape"] = list(y_iq.shape)
            rec["finite"] = bool(torch.isfinite(y_iq.real).all() and torch.isfinite(y_iq.imag).all())
            rec["theta"] = {
                "n_el": int(theta.probe_geometry.shape[0]),
                "geom_x_span_mm": round(float((theta.probe_geometry[:, 0].max() - theta.probe_geometry[:, 0].min()).item() * 1e3), 2),
                "geom_z_span_mm": round(float((theta.probe_geometry[:, 2].max() - theta.probe_geometry[:, 2].min()).item() * 1e3), 2),
                "fc_mhz": round(theta.center_frequency / 1e6, 3),
                "fs_mhz": round(theta.sampling_frequency / 1e6, 3),
                "c0": round(theta.sound_speed, 1),
                "tx_type_id": theta.tx_type_id,
                "probe_family_id": theta.probe_family_id,
            }
            n_ok += 1
            print(f"[OK] {e['contributor']:22s} | {e['path'].split('/')[-1]:45s} | keys={list(rec['h5_data_keys'].keys())} | theta={rec['theta']}", flush=True)
        except Exception as ex:
            rec["ok"] = False
            rec["error"] = f"{type(ex).__name__}: {ex}"
            rec["traceback_tail"] = traceback.format_exc().splitlines()[-4:]
            print(f"[FAIL] {e['contributor']:22s} | {e['path'].split('/')[-1]:45s} | keys={rec.get('h5_data_keys')} | {rec['error']}", flush=True)
        results.append(rec)

    summary = {"total_checked": len(results), "ok": n_ok, "failed": len(results) - n_ok, "results": results}
    with open(OUT_JSON, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"AUDIT_DONE: {n_ok}/{len(results)} OK -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
