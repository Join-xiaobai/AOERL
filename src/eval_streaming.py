#!/usr/bin/env python3
"""Disk-neutral multi-model streaming evaluation driver for Stage-2 high-power held-out cohorts.

Protocol (zero permanent disk growth):
  1. Iterates over a deterministic, frozen list of held-out subjects (e.g., 20 Vanderbilt phased-array
     subjects, 16 Waterloo-Muscle in-vivo subjects, or 6-10 external EPFL 2026 volunteers).
  2. Downloads (or reads from a local staging path) 1 subject HDF5 to temporary scratch.
  3. Evaluates ALL locked formal checkpoints (AOERL L0-L3 + classical DAS/DMAS + fixed/SOTA baselines)
     in a single pass on the canonical 64x64 physical ROI (x in [-15, 15] mm, z in [8, 36] mm).
  4. Logs per-subject, per-model, per-seed metrics (B-mode PSNR, complex coherence, LOC) to an
     append-only JSONL ledger (fully resumable) and deletes the temporary HDF5 immediately.
  5. Aggregates subject-level Mean +/- SD, 1,000-resample paired Bootstrap 95% CI, and paired
     Wilcoxon signed-rank p-values (AOERL_L3 vs every evaluated baseline).
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import io
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.baselines.fixed_rf_unet import FixedLayoutRFUNet
from src.data.operator_schema import (
    AcquisitionOperator,
    _infer_probe_family,
    _infer_tx_type,
    rf_to_complex_iq,
)
from src.eval.metrics import (
    compute_lag_one_coherence,
    paired_bootstrap_ci_and_wilcoxon,
)
from src.models.aoerl_v2 import AOERLv2
from src.physics.differentiable_us import DifferentiableDAS, make_canonical_grid
from src.run_phase1b_fixed_unet import FamilyRoutedWrapper
from src.run_phase1b_sota import bf_metrics, build_model, load_real_pair_from_file

DEFAULT_STREAM_MODELS = [
    "C1_DAS",
    "C2_DMAS",
    "B0a_PooledFixedRFUNet",
    "S1_FiLM2610",
    "S2_IQJEPA2607",
    "S3_RFInterp2609",
    "S5_BINN25",
    "S6_ModGaborINR2510",
    "S7_JointRFImgTCI25",
    "AOERL_L0",
    "AOERL_L1",
    "AOERL_L2",
    "AOERL_L3",
]


class FastHTTPRangeFile(io.RawIOBase):
    """Seekable HTTP Range file-like reader for HDF5 single-frame partial reads without downloading full multi-GB files."""

    def __init__(self, url: str, block_size: int = 256 * 1024, timeout: Tuple[int, int] = (10, 25)):
        import requests

        self._requests = requests
        self.sess = requests.Session()
        self.timeout = timeout
        resp = self.sess.head(url, allow_redirects=True, timeout=20)
        resp.raise_for_status()
        self.url = resp.url
        if "Content-Length" not in resp.headers:
            raise RuntimeError(f"Missing Content-Length for {url}")
        self.size = int(resp.headers["Content-Length"])
        self.pos = 0
        self.block_size = block_size
        self.cache: Dict[int, bytes] = {}
        self.bytes_fetched = 0
        self.n_reqs = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        else:
            raise ValueError(f"Unsupported whence={whence}")
        return self.pos

    def _fetch_range(self, start: int, end: int) -> bytes:
        end = min(end, self.size - 1)
        last_err: Optional[Exception] = None
        for attempt in range(4):
            try:
                client = self.sess if attempt == 0 else self._requests
                resp = client.get(self.url, headers={"Range": f"bytes={start}-{end}"}, timeout=self.timeout)
                resp.raise_for_status()
                data = resp.content
                expected = end - start + 1
                if len(data) != expected:
                    raise RuntimeError(f"Short read {len(data)} != {expected}")
                self.bytes_fetched += len(data)
                self.n_reqs += 1
                return data
            except Exception as exc:
                last_err = exc
                time.sleep(0.5 * (attempt + 1))
        raise RuntimeError(f"HTTP Range {start}-{end} failed: {last_err}")

    def prefetch_ranges(self, ranges: List[Tuple[int, int]], max_workers: int = 12) -> None:
        jobs: List[Tuple[int, int]] = []
        seen_runs = set()
        for start, sz in ranges:
            b0 = start // self.block_size
            b1 = (start + sz - 1) // self.block_size
            if all(b in self.cache for b in range(b0, b1 + 1)):
                continue
            key = (b0, b1)
            if key not in seen_runs:
                seen_runs.add(key)
                jobs.append(key)
        if not jobs:
            return

        def _dl(run: Tuple[int, int]) -> Tuple[int, int, bytes]:
            b0, b1 = run
            rs = b0 * self.block_size
            re = min(self.size - 1, (b1 + 1) * self.block_size - 1)
            last_err: Optional[Exception] = None
            for attempt in range(4):
                try:
                    resp = self._requests.get(
                        self.url,
                        headers={"Range": f"bytes={rs}-{re}"},
                        timeout=self.timeout,
                    )
                    resp.raise_for_status()
                    data = resp.content
                    expected = re - rs + 1
                    if len(data) != expected:
                        raise RuntimeError(f"Short prefetch read {len(data)} != {expected}")
                    return b0, b1, data
                except Exception as exc:
                    last_err = exc
                    time.sleep(0.5 * (attempt + 1))
            raise RuntimeError(f"Prefetch range {rs}-{re} failed: {last_err}")

        with ThreadPoolExecutor(max_workers=min(max_workers, len(jobs))) as ex:
            for b0, b1, data in ex.map(_dl, jobs):
                self.bytes_fetched += len(data)
                self.n_reqs += 1
                for idx, blk in enumerate(range(b0, b1 + 1)):
                    off = idx * self.block_size
                    self.cache[blk] = data[off : off + self.block_size]

    def readinto(self, b) -> int:
        if self.pos >= self.size:
            return 0
        n = min(len(b), self.size - self.pos)
        out_pos = 0
        while out_pos < n:
            cur = self.pos + out_pos
            blk = cur // self.block_size
            off = cur % self.block_size
            if blk not in self.cache:
                bs = blk * self.block_size
                self.cache[blk] = self._fetch_range(bs, bs + self.block_size - 1)
            chunk = self.cache[blk]
            take = min(n - out_pos, len(chunk) - off)
            b[out_pos : out_pos + take] = chunk[off : off + take]
            out_pos += take
        self.pos += n
        return n

    def close(self) -> None:
        try:
            self.sess.close()
        finally:
            super().close()


def load_real_pair_from_http_range(
    url: str,
    src_tx: int = 5,
    tgt_tx: int = 15,
    target_depth_m: float = 0.042,
    frame_idx: int = 0,
    max_workers: int = 12,
) -> Tuple[Tuple[torch.Tensor, AcquisitionOperator, torch.Tensor, AcquisitionOperator], float]:
    """Bit-exact remote single-frame equivalent of load_real_pair_from_file via HDF5 HTTP Range reads."""
    import hdf5plugin  # noqa: F401 - registers Blosc/LZ4/Zstd HDF5 decompression plugins
    import h5py

    def _decimate_if_high_fs(y: torch.Tensor, th: AcquisitionOperator):
        if y.shape[-1] > 768:
            stride = int(np.ceil(y.shape[-1] / 768.0))
            y = y[..., ::stride].contiguous()
            th = dataclasses.replace(th, sampling_frequency=th.sampling_frequency / stride, n_ax=int(y.shape[-1]))
        return y, th

    def _build_sample(
        raw_sub: np.ndarray,
        idx_sub: np.ndarray,
        geom: np.ndarray,
        polar_all: np.ndarray,
        t0_delays_all: np.ndarray,
        focus_all: np.ndarray,
        tx_origins_all: np.ndarray,
        fc: float,
        fs: float,
        c0: float,
        t0: float,
    ) -> Tuple[torch.Tensor, AcquisitionOperator]:
        if raw_sub.ndim == 3:
            raw_sub = raw_sub[..., None]
        n_tx, n_ax, n_el, n_ch = raw_sub.shape
        polar_angles = polar_all[idx_sub]
        t0_delays = t0_delays_all[idx_sub]
        focus_distances = focus_all[idx_sub]
        tx_origins = tx_origins_all[idx_sub]
        raw_t = np.transpose(raw_sub, (0, 2, 1, 3))
        if n_ch == 2:
            iq = (raw_t[..., 0] + 1j * raw_t[..., 1]).astype(np.complex64)
        else:
            iq = rf_to_complex_iq(raw_t[..., 0], fs=fs, fc=fc, t0=t0, axis=-1)
        rms = float(np.sqrt(np.mean(np.abs(iq) ** 2)) + 1e-8)
        iq = iq / rms
        tx_type_id = _infer_tx_type(focus_distances, polar_angles, n_tx, n_el)
        probe_family_id = _infer_probe_family(geom)
        focus_clean = np.where(np.isfinite(focus_distances), focus_distances, 0.0).astype(np.float32)
        theta = AcquisitionOperator(
            probe_geometry=torch.from_numpy(geom.copy()),
            tx_origins=torch.from_numpy(tx_origins.copy()),
            tx_angles=torch.from_numpy(polar_angles.copy()),
            t0_delays=torch.from_numpy(t0_delays.copy()),
            focus_distances=torch.from_numpy(focus_clean),
            center_frequency=fc,
            sampling_frequency=fs,
            sound_speed=c0,
            initial_time=t0,
            tx_type_id=tx_type_id,
            probe_family_id=probe_family_id,
            n_ax=n_ax,
            is_iq=True,
        )
        return torch.from_numpy(iq), theta

    rf = FastHTTPRangeFile(url)
    try:
        with h5py.File(rf, "r") as hf:
            if "tracks" in hf and "track_0" in hf["tracks"]:
                root_grp = hf["tracks/track_0"]
            else:
                root_grp = hf
            ds = root_grp["data/raw_data"]
            scan = root_grp["scan"]
            probe = hf["probe"]

            n_tx_total = int(ds.shape[1])
            n_ax_total = int(ds.shape[2])
            n_el_total = int(ds.shape[3])

            fs = float(scan["sampling_frequency"][()]) if "sampling_frequency" in scan else 20e6
            fc = float(scan["center_frequency"][()]) if "center_frequency" in scan else 5e6
            c0 = float(scan["sound_speed"][()]) if "sound_speed" in scan else 1540.0
            if "initial_times" in scan:
                t0 = float(np.asarray(scan["initial_times"][()]).reshape(-1)[0])
            else:
                t0 = 0.0

            needed_ax = int(np.ceil(max(2.0 * target_depth_m / c0 - t0, 1e-5) * fs))
            max_ax = min(n_ax_total, max(512, min(needed_ax, 4096)))

            geom = np.asarray(probe["probe_geometry"][:], dtype=np.float32)
            polar_all = (
                np.asarray(scan["polar_angles"][:], dtype=np.float32).reshape(-1)[:n_tx_total]
                if "polar_angles" in scan
                else np.zeros((n_tx_total,), dtype=np.float32)
            )
            t0_delays_all = (
                np.asarray(scan["t0_delays"][:], dtype=np.float32)[:n_tx_total, :n_el_total]
                if "t0_delays" in scan
                else np.zeros((n_tx_total, n_el_total), dtype=np.float32)
            )
            focus_all = (
                np.asarray(scan["focus_distances"][:], dtype=np.float32).reshape(-1)[:n_tx_total]
                if "focus_distances" in scan
                else np.full((n_tx_total,), np.inf, dtype=np.float32)
            )
            tx_origins_all = (
                np.asarray(scan["tx_origins"][:], dtype=np.float32)[:n_tx_total, :3]
                if "tx_origins" in scan
                else np.zeros((n_tx_total, 3), dtype=np.float32)
            )

            if n_tx_total < 2:
                tgt_idx = np.array([0], dtype=np.int64)
                src_idx = tgt_idx.copy()
            else:
                tgt_n = min(tgt_tx, n_tx_total)
                src_n = min(src_tx, max(1, tgt_n // 2))
                tgt_idx = np.unique(np.linspace(0, n_tx_total - 1, tgt_n, dtype=int))
                src_idx = np.unique(tgt_idx[np.linspace(0, len(tgt_idx) - 1, src_n, dtype=int)])

            # Prefetch exact HDF5 chunks for frame_idx and tgt_idx in parallel
            if ds.chunks is not None:
                c_tx = ds.chunks[1]
                c_ax = ds.chunks[2]
                c_el = ds.chunks[3]
                f_start = (frame_idx // ds.chunks[0]) * ds.chunks[0]
                tx_starts = sorted(set((int(i) // c_tx) * c_tx for i in tgt_idx))
                ax_starts = list(range(0, max_ax, c_ax))
                el_starts = list(range(0, n_el_total, c_el))
                ranges: List[Tuple[int, int]] = []
                for ts in tx_starts:
                    for axs in ax_starts:
                        for els in el_starts:
                            coord = (f_start, ts, axs, els, 0) if ds.ndim == 5 else (f_start, ts, axs, els)
                            ci = ds.id.get_chunk_info_by_coord(coord)
                            if ci.size > 0:
                                ranges.append((ci.byte_offset, ci.size))
                rf.prefetch_ranges(ranges, max_workers=max_workers)

            raw_tgt = np.asarray(ds[frame_idx, tgt_idx.tolist(), :max_ax, ...])
            src_pos = np.searchsorted(tgt_idx, src_idx)
            raw_src = raw_tgt[src_pos]

        y_src, th_src = _build_sample(raw_src, src_idx, geom, polar_all, t0_delays_all, focus_all, tx_origins_all, fc, fs, c0, t0)
        y_tgt, th_tgt = _build_sample(raw_tgt, tgt_idx, geom, polar_all, t0_delays_all, focus_all, tx_origins_all, fc, fs, c0, t0)
        y_src, th_src = _decimate_if_high_fs(y_src, th_src)
        y_tgt, th_tgt = _decimate_if_high_fs(y_tgt, th_tgt)
        return (y_src, th_src, y_tgt, th_tgt), rf.bytes_fetched / 1e6
    finally:
        rf.close()


def fetch_single_hdf5(
    mirror_base: str,
    repo_id: str,
    rel_path: str,
    dst_path: str,
    url_override: Optional[str] = None,
    n_conns: int = 8,
) -> None:
    """Fast multi-connection HTTP Range download via parallel curl (falls back cleanly to single curl)."""
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    url = url_override if url_override else f"{mirror_base.rstrip('/')}/datasets/{repo_id}/resolve/main/{rel_path}"

    # Probe final URL & Content-Length via HEAD
    head = subprocess.run(
        ["curl", "-fsSIL", "--connect-timeout", "20", url],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    total_bytes = 0
    accepts_ranges = False
    if head.returncode == 0:
        for line in head.stdout.splitlines():
            low = line.lower()
            if low.startswith("content-length:"):
                try:
                    total_bytes = int(line.split(":", 1)[1].strip())
                except ValueError:
                    pass
            elif low.startswith("accept-ranges:") and "bytes" in low:
                accepts_ranges = True

    if accepts_ranges and total_bytes >= 32 * 1024 * 1024 and n_conns > 1:
        chunk_sz = (total_bytes + n_conns - 1) // n_conns
        parts = []
        for idx in range(n_conns):
            s = idx * chunk_sz
            e = min(total_bytes - 1, (idx + 1) * chunk_sz - 1)
            if s <= e:
                parts.append((idx, s, e, f"{dst_path}.part{idx}"))

        def _dl(spec):
            _, s, e, p_out = spec
            p = subprocess.run(
                [
                    "curl", "-fSL", "--retry", "5", "--retry-delay", "2",
                    "--connect-timeout", "20", "--speed-limit", "200000", "--speed-time", "15",
                    "-r", f"{s}-{e}", "-o", p_out, url,
                ],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            if p.returncode != 0:
                raise RuntimeError(f"range {s}-{e} failed: {p.stderr.strip()[-160:]}")
            return p_out

        try:
            with ThreadPoolExecutor(max_workers=len(parts)) as ex:
                part_files = list(ex.map(_dl, parts))
            with open(dst_path, "wb") as fout:
                for pf in part_files:
                    with open(pf, "rb") as fin:
                        while True:
                            buf = fin.read(4 * 1024 * 1024)
                            if not buf:
                                break
                            fout.write(buf)
            if os.path.getsize(dst_path) == total_bytes:
                return
        except Exception:
            pass
        finally:
            for _, _, _, pf in parts:
                if os.path.exists(pf):
                    os.remove(pf)

    # Reliable single-stream fallback
    cmd = [
        "curl", "-fSL", "--retry", "5", "--retry-delay", "3",
        "--connect-timeout", "20", "--speed-limit", "100000", "--speed-time", "20",
        "-o", dst_path, url,
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"curl failed for {url}: {proc.stderr.strip()[-240:]}")


def instantiate_model_from_ckpt(name: str, ckpt_path: Optional[str], device: torch.device) -> nn.Module:
    if name in ("C1_DAS", "C2_DMAS"):
        model = build_model(name, device)
        model.eval()
        return model

    if ckpt_path is None or not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Missing checkpoint for {name}: {ckpt_path}")

    state = torch.load(ckpt_path, map_location=device)
    sd = state["state_dict"] if isinstance(state, dict) and "state_dict" in state else state

    if name == "B0a_PooledFixedRFUNet":
        model = FixedLayoutRFUNet(fixed_h=64, fixed_w=64, base_ch=32).to(device)
    elif name == "B0b_FamilySpecRFUNet":
        fam_models = {
            fam: FixedLayoutRFUNet(fixed_h=64, fixed_w=64, base_ch=32).to(device)
            for fam in ("linear_pw", "linear_fsa", "curved_sa")
        }
        model = FamilyRoutedWrapper(fam_models).to(device)
    elif name.startswith("AOERL_"):
        lvl = "L3" if name == "AOERL_L3_CtrlLoss" else name.split("_")[1]
        model = AOERLv2(level=lvl, base_ch=32, n_pool_heads=4).to(device)
    else:
        model = build_model(name, device)

    model.load_state_dict(sd, strict=True)
    model.eval()
    return model


def load_model_bank(
    model_names: List[str],
    seeds: List[int],
    ckpt_dir: str,
    device: torch.device,
) -> Dict[str, List[Tuple[int, nn.Module]]]:
    bank: Dict[str, List[Tuple[int, nn.Module]]] = {}
    for name in model_names:
        m_seeds = [seeds[0]] if name in ("C1_DAS", "C2_DMAS") else seeds
        loaded: List[Tuple[int, nn.Module]] = []
        for sd in m_seeds:
            ckpt = None if name in ("C1_DAS", "C2_DMAS") else os.path.join(ckpt_dir, f"{name}_seed{sd}.pt")
            if ckpt is not None and not os.path.exists(ckpt):
                print(f"[WARN] skipping missing ckpt {ckpt}", flush=True)
                continue
            loaded.append((sd, instantiate_model_from_ckpt(name, ckpt, device)))
        if loaded:
            bank[name] = loaded
    return bank


@torch.no_grad()
def evaluate_single_subject(
    hdf5_path: Optional[str],
    model_bank: Dict[str, List[Tuple[int, nn.Module]]],
    das_ref: DifferentiableDAS,
    grid: torch.Tensor,
    device: torch.device,
    src_tx: int = 5,
    tgt_tx: int = 15,
    target_depth_m: float = 0.042,
    pair: Optional[Tuple[torch.Tensor, AcquisitionOperator, torch.Tensor, AcquisitionOperator]] = None,
) -> Dict[str, dict]:
    if pair is None:
        assert hdf5_path is not None
        pair = load_real_pair_from_file(hdf5_path, src_tx=src_tx, tgt_tx=tgt_tx, target_depth_m=target_depth_m)
    if pair is None:
        raise RuntimeError(f"load_real_pair_from_file returned None for {hdf5_path}")
    y_src, th_src, y_tgt, th_tgt = pair
    y_src_d = y_src.to(device)
    th_src_d = th_src.to(device)
    y_tgt_d = y_tgt.to(device)
    th_tgt_d = th_tgt.to(device)

    bf_tgt, del_tgt = das_ref(y_tgt_d, th_tgt_d, grid, return_delayed=True)
    bf_tgt_2d = bf_tgt[0].cpu()
    _, del_src = das_ref(y_src_d, th_src_d, grid, return_delayed=True)
    loc_src = compute_lag_one_coherence(del_src[0].cpu().numpy())
    loc_tgt = compute_lag_one_coherence(del_tgt[0].cpu().numpy())

    per_model: Dict[str, dict] = {}
    for name, seed_models in model_bank.items():
        psnrs, cohs = [], []
        seed_detail = {}
        for sd, mdl in seed_models:
            pred = mdl(y_src_d, th_src_d, grid)[0]
            m = bf_metrics(pred, bf_tgt_2d)
            psnrs.append(m["psnr_db"])
            cohs.append(m["complex_coh"])
            seed_detail[str(sd)] = {"psnr_db": round(m["psnr_db"], 4), "complex_coh": round(m["complex_coh"], 5)}
        per_model[name] = {
            "psnr_mean": round(float(np.mean(psnrs)), 4),
            "psnr_sd": round(float(np.std(psnrs)), 4),
            "coh_mean": round(float(np.mean(cohs)), 5),
            "coh_sd": round(float(np.std(cohs)), 5),
            "seeds": seed_detail,
        }

    return {
        "n_tx_src": int(y_src.shape[0]),
        "n_tx_tgt": int(y_tgt.shape[0]),
        "n_el": int(y_src.shape[1]),
        "loc_src": round(float(loc_src), 5),
        "loc_tgt": round(float(loc_tgt), 5),
        "models": per_model,
    }


def summarize_streaming_results(records: List[dict], out_json: str, out_csv: str, ref_model: str = "AOERL_L3") -> dict:
    ok_recs = [r for r in records if r.get("ok")]
    model_names: List[str] = []
    if ok_recs:
        model_names = list(ok_recs[0]["eval"]["models"].keys())

    summary_rows = []
    by_model_psnr: Dict[str, List[float]] = defaultdict(list)
    by_model_coh: Dict[str, List[float]] = defaultdict(list)

    for rec in ok_recs:
        md = rec["eval"]["models"]
        for m in model_names:
            if m in md:
                by_model_psnr[m].append(float(md[m]["psnr_mean"]))
                by_model_coh[m].append(float(md[m]["coh_mean"]))

    paired_stats: Dict[str, dict] = {}
    ref_psnr = np.array(by_model_psnr.get(ref_model, []), dtype=np.float64)
    ref_coh = np.array(by_model_coh.get(ref_model, []), dtype=np.float64)

    for m in model_names:
        arr_p = np.array(by_model_psnr[m], dtype=np.float64)
        arr_c = np.array(by_model_coh[m], dtype=np.float64)
        row = {
            "model": m,
            "n_subjects": int(len(arr_p)),
            "psnr_mean": round(float(np.mean(arr_p)), 4) if len(arr_p) else float("nan"),
            "psnr_sd": round(float(np.std(arr_p)), 4) if len(arr_p) else float("nan"),
            "coh_mean": round(float(np.mean(arr_c)), 5) if len(arr_c) else float("nan"),
            "coh_sd": round(float(np.std(arr_c)), 5) if len(arr_c) else float("nan"),
        }
        if m != ref_model and len(ref_psnr) >= 4 and len(ref_psnr) == len(arr_p):
            st_p = paired_bootstrap_ci_and_wilcoxon(ref_psnr, arr_p, n_resamples=1000, seed=42)
            st_c = paired_bootstrap_ci_and_wilcoxon(ref_coh, arr_c, n_resamples=1000, seed=42)
            paired_stats[m] = {
                "psnr_diff_vs_ref": {k: round(v, 5) for k, v in st_p.items()},
                "coh_diff_vs_ref": {k: round(v, 5) for k, v in st_c.items()},
            }
            row["delta_psnr_L3_minus_m"] = round(st_p["mean_diff"], 4)
            row["ci95_lo"] = round(st_p["ci95_lo"], 4)
            row["ci95_hi"] = round(st_p["ci95_hi"], 4)
            row["wilcoxon_p"] = round(st_p["wilcoxon_p"], 6)
        else:
            row["delta_psnr_L3_minus_m"] = ""
            row["ci95_lo"] = ""
            row["ci95_hi"] = ""
            row["wilcoxon_p"] = ""
        summary_rows.append(row)

    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    if summary_rows:
        with open(out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            w.writeheader()
            w.writerows(summary_rows)

    payload = {
        "n_total": len(records),
        "n_ok": len(ok_recs),
        "ref_model": ref_model,
        "summary": summary_rows,
        "paired_stats_ref_vs": paired_stats,
        "subjects": records,
    }
    with open(out_json, "w") as f:
        json.dump(payload, f, indent=2)
    return payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject_list_json", required=True, help="Frozen JSON list of {contributor, subject_group, path[, url]}")
    ap.add_argument("--ckpt_dir", default=os.environ.get("AOERL_CKPT_DIR", "checkpoints/formal_5seed"))
    ap.add_argument("--models", default=",".join(DEFAULT_STREAM_MODELS))
    ap.add_argument("--seeds", default="42,123,2025,2026,3407")
    ap.add_argument("--grid_n", type=int, default=64)
    ap.add_argument("--src_tx", type=int, default=5)
    ap.add_argument("--tgt_tx", type=int, default=15)
    ap.add_argument("--out_json", required=True)
    ap.add_argument("--local_data_root", default="", help="Optional local mirror root; if file exists locally, avoids download")
    ap.add_argument("--scratch_dir", default="tmp_stream")
    ap.add_argument("--mirror_base", default=os.environ.get("HF_ENDPOINT", "https://huggingface.co"))
    ap.add_argument("--repo_id", default="nvidia/Open-H-RF")
    ap.add_argument("--max_subjects", type=int, default=0, help="Optional cap for smoke testing (0 = all)")
    ap.add_argument("--no_http_range", action="store_true", help="Disable direct HDF5 HTTP Range single-frame streaming")
    ap.add_argument("--prefetch_workers", type=int, default=2, help="Concurrent subject prefetch workers for HTTP Range mode")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_names = [m.strip() for m in args.models.split(",") if m.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    bank = load_model_bank(model_names, seeds, args.ckpt_dir, device)
    print(f"STREAMING EVAL | device={device} | loaded models={list(bank.keys())}", flush=True)

    das_ref = DifferentiableDAS(f_number=1.5).to(device)
    grid = make_canonical_grid(x_lim=(-0.015, 0.015), z_lim=(0.008, 0.036), nx=args.grid_n, nz=args.grid_n, device=device)

    items: List[dict] = json.load(open(args.subject_list_json))
    if args.max_subjects > 0:
        items = items[: args.max_subjects]

    ledger_path = args.out_json + ".jsonl"
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    done_by_path: Dict[str, dict] = {}
    if os.path.exists(ledger_path):
        with open(ledger_path, "r") as f:
            for line in f:
                line = line.strip()
                if line:
                    rec = json.loads(line)
                    if rec.get("ok"):
                        done_by_path[rec["path"]] = rec

    def _load_subject_pair(idx: int, item: dict):
        rel_path = item["path"]
        local_candidate = os.path.join(args.local_data_root, rel_path) if args.local_data_root else ""
        if local_candidate and os.path.exists(local_candidate):
            pair = load_real_pair_from_file(local_candidate, src_tx=args.src_tx, tgt_tx=args.tgt_tx)
            return pair, "local", 0.0

        url = item.get("url") or f"{args.mirror_base.rstrip('/')}/datasets/{args.repo_id}/resolve/main/{rel_path}"
        if not args.no_http_range:
            try:
                pair, fetched_mb = load_real_pair_from_http_range(
                    url, src_tx=args.src_tx, tgt_tx=args.tgt_tx, max_workers=12
                )
                return pair, "http_range", fetched_mb
            except Exception as exc:
                print(f"  [WARN] http_range fallback for {rel_path}: {exc}", flush=True)

        tmp_path = os.path.join(args.scratch_dir, f"stream_{idx:03d}.hdf5")
        try:
            fetch_single_hdf5(args.mirror_base, args.repo_id, rel_path, tmp_path, url_override=item.get("url"))
            pair = load_real_pair_from_file(tmp_path, src_tx=args.src_tx, tgt_tx=args.tgt_tx)
            return pair, "curl_full", 0.0
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    pending_indices = [(idx, item) for idx, item in enumerate(items, 1) if item["path"] not in done_by_path]
    prefetched: Dict[int, object] = {}
    records: List[dict] = []

    with ThreadPoolExecutor(max_workers=max(1, args.prefetch_workers)) as prefetch_ex:
        next_submit = 0
        window = max(1, args.prefetch_workers)

        def _fill_window():
            nonlocal next_submit
            while next_submit < len(pending_indices) and len(prefetched) < window:
                p_idx, p_item = pending_indices[next_submit]
                prefetched[p_idx] = (time.time(), prefetch_ex.submit(_load_subject_pair, p_idx, p_item))
                next_submit += 1

        _fill_window()

        for idx, item in enumerate(items, 1):
            rel_path = item["path"]
            if rel_path in done_by_path:
                records.append(done_by_path[rel_path])
                print(f"[{idx}/{len(items)}] [SKIP-CACHED] {rel_path}", flush=True)
                continue

            _fill_window()
            t_submit, fut = prefetched.pop(idx)
            _fill_window()

            t_wait = time.time()
            try:
                pair, mode, fetched_mb = fut.result()
                ev = evaluate_single_subject(
                    None, bank, das_ref, grid, device, src_tx=args.src_tx, tgt_tx=args.tgt_tx, pair=pair
                )
                rec = {
                    **item,
                    "ok": True,
                    "eval": ev,
                    "elapsed_sec": round(time.time() - t_wait, 1),
                    "fetch_mode": mode,
                    "fetched_mb": round(fetched_mb, 2),
                }
            except Exception as exc:
                rec = {**item, "ok": False, "error": str(exc), "elapsed_sec": round(time.time() - t_wait, 1)}

            with open(ledger_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            records.append(rec)
            l3_str = ""
            if rec["ok"] and "AOERL_L3" in rec["eval"]["models"]:
                l3_p = rec["eval"]["models"]["AOERL_L3"]["psnr_mean"]
                das_p = rec["eval"]["models"].get("C1_DAS", {}).get("psnr_mean", float("nan"))
                l3_str = f" | L3={l3_p:.2f} vs DAS={das_p:.2f} [{rec.get('fetch_mode','')}:{rec.get('fetched_mb',0):.1f}MB]"
            print(f"[{idx}/{len(items)}] {rel_path} -> ok={rec['ok']} ({rec['elapsed_sec']}s){l3_str}", flush=True)

    out_csv = os.path.splitext(args.out_json)[0] + ".csv"
    summarize_streaming_results(records, args.out_json, out_csv)
    print(f"STREAMING_EVAL_DONE -> {args.out_json} | {out_csv}", flush=True)


if __name__ == "__main__":
    main()
