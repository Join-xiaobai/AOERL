import os
#!/usr/bin/env python3
"""Enumerate exact HDF5 file trees & byte sizes for 10 candidate Open-H-RF contributors via Hugging Face Hub (configurable via HF_ENDPOINT)."""
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor

BASE = os.environ.get("HF_ENDPOINT", "https://huggingface.co")
CONTRIBS = [
    "jhu-pulselab",
    "kaist-snubh-barreleye",
    "siemens-healthineers",
    "concordia",
    "oslo",
    "unc-liver",
    "vanderbilt",
    "weillcornell",
    "waterloo-muscle",
    "nv-raw2insights-us",
]


def list_contrib(contrib: str):
    url = f"{BASE}/api/datasets/nvidia/Open-H-RF/tree/main/{contrib}?recursive=true"
    req = urllib.request.Request(url, headers={"User-Agent": "AOERL-Manifest/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=25) as r:
            items = json.loads(r.read().decode("utf-8"))
        h5 = [
            {
                "path": x["path"],
                "size": int(x.get("size", 0)),
                "size_mb": round(x.get("size", 0) / (1024 * 1024), 2),
            }
            for x in items
            if x.get("type") == "file" and x["path"].endswith((".hdf5", ".h5"))
        ]
        h5.sort(key=lambda x: x["path"])
        return contrib, h5
    except Exception as e:
        return contrib, [{"error": str(e)}]


def main():
    res = {}
    with ThreadPoolExecutor(max_workers=6) as ex:
        for c, h5 in ex.map(list_contrib, CONTRIBS):
            res[c] = h5

    out_path = "results/open_h_rf_candidate_files.json"
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)

    for c in CONTRIBS:
        h5 = res[c]
        if h5 and "error" in h5[0]:
            print(f"{c:24s}: ERROR {h5[0]['error']}")
            continue
        tot_gb = sum(x["size"] for x in h5) / (1024 ** 3)
        sample = [(x["path"].split("/")[-1], x["size_mb"]) for x in h5[:4]]
        print(f"{c:24s}: {len(h5):4d} files, total={tot_gb:7.2f} GB | sample={sample}")


if __name__ == "__main__":
    main()
