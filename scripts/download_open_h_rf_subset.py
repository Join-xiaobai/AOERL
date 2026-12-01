#!/usr/bin/env python3
"""High-speed manifest-driven segmented HTTP-Range downloader for Open-H-RF Stage-1 subset via Hugging Face Hub (configurable via HF_ENDPOINT).
- Skips already-verified files (exact byte size match).
- For files >= 20 MB: resolves signed 302 URL once, downloads 8-12 byte ranges concurrently via curl,
  writes into .part at exact offsets, verifies exact byte length, and atomically renames to final path.
- Runs 4 files concurrently (~32-48 parallel streams) to overcome per-stream TCP throttling.
"""
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

MANIFEST_PATH = os.environ.get("AOERL_MANIFEST_PATH", "manifests/dataset_manifest_v1.json")
OUT_ROOT = os.environ.get("AOERL_OPEN_H_RF_ROOT", "data/open_h_rf_subset")
STATUS_OUT = "results/open_h_rf_download_status.json"


def resolve_final_url(url: str) -> str:
    cmd = ["curl", "-sSIL", "-m", "20", "-o", "/dev/null", "-w", "%{url_effective}", url]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode == 0 and proc.stdout.strip().startswith("http"):
        return proc.stdout.strip()
    return url


def fetch_range_chunk(url: str, start: int, end: int, part_path: str, chunk_id: int) -> tuple[bool, str]:
    tmp_chunk = f"{part_path}.c{chunk_id}"
    expected_len = end - start + 1
    for attempt in range(1, 6):
        cmd = [
            "curl", "-fSL", "--http1.1", "-r", f"{start}-{end}",
            "--connect-timeout", "15", "--speed-time", "20", "--speed-limit", "10240",
            "--retry", "2", "--retry-delay", "1",
            "-o", tmp_chunk, url,
        ]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if proc.returncode == 0 and os.path.exists(tmp_chunk) and os.path.getsize(tmp_chunk) == expected_len:
            with open(tmp_chunk, "rb") as src, open(part_path, "r+b") as dst:
                dst.seek(start)
                while True:
                    buf = src.read(1024 * 1024)
                    if not buf:
                        break
                    dst.write(buf)
            os.remove(tmp_chunk)
            return True, "ok"
        if os.path.exists(tmp_chunk):
            os.remove(tmp_chunk)
        time.sleep(min(attempt * 1.5, 5.0))
    return False, f"chunk_{chunk_id}_failed_range_{start}_{end}"


def download_one(entry: dict, mirror_base: str, repo_id: str) -> dict:
    rel = entry["path"]
    expected = int(entry["size"])
    dst = os.path.join(OUT_ROOT, rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.exists(dst) and expected > 0 and os.path.getsize(dst) == expected:
        return {"path": rel, "ok": True, "status": "already_complete", "bytes": expected, "elapsed": 0.0}

    # Remove stale partial file at dst if wrong size
    if os.path.exists(dst) and expected > 0 and os.path.getsize(dst) != expected:
        os.remove(dst)

    t0 = time.time()
    base_url = f"{mirror_base}/datasets/{repo_id}/resolve/main/{rel}"
    part_path = dst + ".part"

    # Small files (< 20 MB): single direct curl
    if expected < 20 * 1024 * 1024:
        cmd = [
            "curl", "-fSL", "-C", "-", "--retry", "5", "--retry-delay", "2",
            "--connect-timeout", "15", "-o", part_path, base_url,
        ]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if proc.returncode != 0 or not os.path.exists(part_path) or os.path.getsize(part_path) != expected:
            return {"path": rel, "ok": False, "status": "curl_small_fail", "error": proc.stderr.strip()[-200:]}
        os.replace(part_path, dst)
        return {"path": rel, "ok": True, "status": "downloaded", "bytes": expected, "elapsed": round(time.time() - t0, 1)}

    # Large files (>= 20 MB): segmented parallel HTTP-Range download
    final_url = resolve_final_url(base_url)
    n_seg = 12 if expected >= 300 * 1024 * 1024 else 8
    # Pre-allocate sparse part file
    with open(part_path, "wb") as f:
        f.truncate(expected)

    seg_size = (expected + n_seg - 1) // n_seg
    ranges = []
    for i in range(n_seg):
        s = i * seg_size
        e = min(expected - 1, (i + 1) * seg_size - 1)
        if s <= e:
            ranges.append((i, s, e))

    errors = []
    with ThreadPoolExecutor(max_workers=n_seg) as ex:
        futs = [ex.submit(fetch_range_chunk, final_url, s, e, part_path, i) for i, s, e in ranges]
        for fut in futs:
            ok, msg = fut.result()
            if not ok:
                errors.append(msg)

    if errors or os.path.getsize(part_path) != expected:
        if os.path.exists(part_path):
            os.remove(part_path)
        return {"path": rel, "ok": False, "status": "segmented_fail", "errors": errors[:4]}

    os.replace(part_path, dst)
    dt = max(time.time() - t0, 0.1)
    mbps = (expected / (1024 * 1024)) / dt
    return {
        "path": rel,
        "ok": True,
        "status": f"downloaded_{n_seg}seg_{mbps:.1f}MBps",
        "bytes": expected,
        "elapsed": round(dt, 1),
    }


def main():
    manifest = json.load(open(MANIFEST_PATH))
    mirror_base = os.environ.get("HF_ENDPOINT", manifest.get("mirror_base", "https://huggingface.co"))
    repo_id = manifest.get("source_repo", "nvidia/Open-H-RF")
    entries = list(manifest["entries"])
    entries.sort(key=lambda e: (0 if e["split"] == "test_paired_xproto" else 1, e["size"]))

    os.makedirs(OUT_ROOT, exist_ok=True)
    t0 = time.time()
    already = sum(1 for e in entries if os.path.exists(os.path.join(OUT_ROOT, e["path"])) and os.path.getsize(os.path.join(OUT_ROOT, e["path"])) == int(e["size"]))
    print(f"Fast segmented download starting: {len(entries)} total ({already} already verified), {manifest['total_size_gb']} GB", flush=True)

    done = 0
    failed = []
    bytes_ok = 0
    bytes_new = 0
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(download_one, e, mirror_base, repo_id) for e in entries]
        for fut in futs:
            res = fut.result()
            done += 1
            if res["ok"]:
                bytes_ok += res.get("bytes", 0)
                if res["status"] != "already_complete":
                    bytes_new += res.get("bytes", 0)
                    print(
                        f"  [{done}/{len(entries)}] OK {res['path']} ({res['status']}, new={bytes_new/1e9:.2f}GB, total={bytes_ok/1e9:.2f}GB, t={time.time()-t0:.0f}s)",
                        flush=True,
                    )
            else:
                failed.append(res)
                print(f"  [{done}/{len(entries)}] FAIL {res['path']}: {res}", flush=True)

    summary = {
        "manifest_version": manifest["manifest_version"],
        "total_files": len(entries),
        "ok_files": len(entries) - len(failed),
        "failed_files": len(failed),
        "bytes_ok_gb": round(bytes_ok / (1024 ** 3), 3),
        "bytes_new_gb": round(bytes_new / (1024 ** 3), 3),
        "elapsed_sec": round(time.time() - t0, 1),
        "failures": failed[:20],
    }
    os.makedirs(os.path.dirname(STATUS_OUT), exist_ok=True)
    with open(STATUS_OUT, "w") as f:
        json.dump(summary, f, indent=2)
    print("DOWNLOAD_SUMMARY:", json.dumps(summary, indent=2), flush=True)
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
