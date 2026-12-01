#!/usr/bin/env python3
"""Resumable curl-based downloader for zeahub/picmus via Hugging Face Hub (configurable via HF_ENDPOINT) + zea HDF5 schema verification.
Avoids huggingface_hub/httpx2 decoder bug. Runs strictly on the remote server.
"""
import json
import os
import subprocess
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

BASE = os.environ.get("HF_ENDPOINT", "https://huggingface.co")
REPO = "zeahub/picmus"
OUT_DIR = os.environ.get("AOERL_PICMUS_ROOT", "data/picmus")
SCHEMA_OUT = "results/phase0_picmus_schema_check.json"


def fetch_json(url: str):
    req = urllib.request.Request(url, headers={"User-Agent": "AOERL-Downloader/1.0"})
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read().decode("utf-8"))


def download_one(item: dict) -> tuple[str, bool, str]:
    rel = item["path"]
    expected = item.get("size", 0)
    dst = os.path.join(OUT_DIR, rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.exists(dst) and expected > 0 and os.path.getsize(dst) == expected:
        return rel, True, "already_complete"
    url = f"{BASE}/datasets/{REPO}/resolve/main/{rel}"
    cmd = [
        "curl", "-fSL", "-C", "-", "--retry", "5", "--retry-delay", "2",
        "--connect-timeout", "15", "-o", dst, url
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        return rel, False, proc.stderr.strip()[-300:]
    actual = os.path.getsize(dst)
    if expected > 0 and actual != expected:
        return rel, False, f"size_mismatch expected={expected} actual={actual}"
    return rel, True, f"downloaded_{actual}_bytes"


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    tree = fetch_json(f"{BASE}/api/datasets/{REPO}/tree/main?recursive=true")
    files = [x for x in tree if x.get("type") == "file"]
    print(f"Found {len(files)} files in {REPO} (total {sum(x.get('size',0) for x in files)/1e6:.1f} MB)", flush=True)

    failed = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        for rel, ok, msg in ex.map(download_one, files):
            print(f"  [{'OK' if ok else 'FAIL'}] {rel}: {msg}", flush=True)
            if not ok:
                failed.append((rel, msg))

    if failed:
        print(f"ERROR: {len(failed)} files failed: {failed}", flush=True)
        sys.exit(1)

    print("ALL_PICMUS_FILES_VERIFIED", flush=True)

    os.environ["KERAS_BACKEND"] = "torch"
    import h5py
    import numpy as np
    import zea

    sample_rf = os.path.join(OUT_DIR, "in_vivo/carotid_cross/carotid_cross_expe_dataset_rf/carotid_cross_expe_dataset_rf.hdf5")
    sample_iq = os.path.join(OUT_DIR, "in_vivo/carotid_cross/carotid_cross_expe_dataset_iq/carotid_cross_expe_dataset_iq.hdf5")

    schema = {"picmus_file_count": len(files)}
    for name, path in [("picmus_carotid_rf", sample_rf), ("picmus_carotid_iq", sample_iq)]:
        entries = {}
        with h5py.File(path, "r") as f:
            def visitor(k, obj):
                if isinstance(obj, h5py.Dataset):
                    val_preview = None
                    if obj.size <= 4:
                        raw_v = obj[()]
                        if isinstance(raw_v, (bytes, bytearray)):
                            val_preview = raw_v.decode("utf-8", errors="replace")
                        elif hasattr(raw_v, "tolist"):
                            val_preview = raw_v.tolist()
                        else:
                            val_preview = str(raw_v)
                    entries[k] = {"shape": list(obj.shape), "dtype": str(obj.dtype), "val": val_preview}
            f.visititems(visitor)
        schema[name] = entries

    with zea.File(sample_rf, "r") as zf:
        scan = zf.scan
        probe = zf.probe
        raw = zf.load_data("raw_data", indices=(0,))
        schema["zea_rf_summary"] = {
            "zea_version": zea.__version__,
            "raw_shape": list(raw.shape),
            "raw_dtype": str(raw.dtype),
            "probe_name": str(getattr(zf, "probe_name", getattr(probe, "probe_name", type(probe).__name__))),
            "n_el": int(getattr(zf, "n_el", getattr(probe, "n_el", -1))),
            "n_tx": int(getattr(zf, "n_tx", getattr(scan, "n_tx", -1))),
            "n_ax": int(getattr(zf, "n_ax", getattr(scan, "n_ax", -1))),
            "n_frames": int(getattr(zf, "n_frames", -1)),
            "probe_geometry_shape": list(probe.probe_geometry.shape) if getattr(probe, "probe_geometry", None) is not None else None,
            "center_frequency": float(getattr(scan, "center_frequency", -1)),
            "sampling_frequency": float(getattr(scan, "sampling_frequency", -1)),
            "sound_speed": float(getattr(scan, "sound_speed", -1)),
            "polar_angles_shape": list(scan.polar_angles.shape) if getattr(scan, "polar_angles", None) is not None else None,
            "t0_delays_shape": list(scan.t0_delays.shape) if getattr(scan, "t0_delays", None) is not None else None,
        }

        # Test zea differentiable DAS pipeline on 1 frame of PICMUS RF (CPU smoke test!)
        try:
            pipeline = zea.ops.Pipeline.from_default(with_batch_dim=True)
            params = pipeline.prepare_parameters(probe, scan)
            out = pipeline(data=np.asarray(raw)[None, ...], **params)
            img = np.asarray(out["data"])
            schema["zea_das_cpu_smoke"] = {
                "status": "OK",
                "output_shape": list(img.shape),
                "output_dtype": str(img.dtype),
                "min": float(np.nanmin(img)),
                "max": float(np.nanmax(img)),
            }
        except Exception as e:
            schema["zea_das_cpu_smoke"] = {"status": "ERROR", "error": repr(e)}

    os.makedirs(os.path.dirname(SCHEMA_OUT), exist_ok=True)
    with open(SCHEMA_OUT, "w") as f:
        json.dump(schema, f, indent=2)
    print("ZEA_SCHEMA_AND_DAS_CHECK_DONE:", json.dumps(schema["zea_rf_summary"], indent=2), flush=True)
    print("ZEA_DAS_SMOKE:", json.dumps(schema["zea_das_cpu_smoke"], indent=2), flush=True)


if __name__ == "__main__":
    main()
