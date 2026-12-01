"""Physical, image-formation, cross-protocol rendering, and statistical evaluation metrics."""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch
from scipy.stats import wilcoxon


def complex_to_bmode_db(bf_iq: np.ndarray, dynamic_range_db: float = 60.0) -> np.ndarray:
    """Convert complex beamformed image to log-compressed B-mode in [-dynamic_range_db, 0]."""
    env = np.abs(bf_iq)
    peak = float(np.max(env)) + 1e-12
    db = 20.0 * np.log10(np.clip(env / peak, 1e-12, None))
    return np.clip(db, -dynamic_range_db, 0.0)


def compute_xrender_metrics(
    pred_iq: torch.Tensor,
    target_iq: torch.Tensor,
    das_pred: torch.Tensor | None = None,
    das_target: torch.Tensor | None = None,
) -> Dict[str, float]:
    """Metrics for cross-protocol counterfactual rendering D(Z_a, theta_b) vs. target Y_b."""
    p = pred_iq.detach().cpu()
    t = target_iq.detach().cpu()
    diff = p - t
    rel_l2 = float(
        torch.sqrt((diff.real ** 2 + diff.imag ** 2).sum())
        / (torch.sqrt((t.real ** 2 + t.imag ** 2).sum()) + 1e-8)
    )
    # Phase-aware complex cosine coherence |<p, t>| / (||p|| ||t||) and signed real coherence
    inner_r = float((p.real * t.real + p.imag * t.imag).sum())
    inner_i = float((p.real * t.imag - p.imag * t.real).sum())
    denom = float(torch.sqrt((p.real ** 2 + p.imag ** 2).sum() * (t.real ** 2 + t.imag ** 2).sum()) + 1e-8)
    phase_cos = inner_r / denom
    mag_coherence = float(np.hypot(inner_r, inner_i) / denom)

    out = {
        "iq_rel_l2": rel_l2,
        "iq_phase_cos": phase_cos,
        "iq_mag_coherence": mag_coherence,
    }

    if das_pred is not None and das_target is not None:
        bp = complex_to_bmode_db(das_pred.detach().cpu().numpy())
        bt = complex_to_bmode_db(das_target.detach().cpu().numpy())
        mse = float(np.mean((bp - bt) ** 2))
        dr = 60.0
        psnr = float(10.0 * np.log10((dr ** 2) / max(mse, 1e-12)))
        out["bmode_psnr_db"] = psnr
    return out


def compute_gcnr(
    envelope: np.ndarray,
    roi_in: np.ndarray,
    roi_out: np.ndarray,
    n_bins: int = 64,
) -> float:
    """Generalized Contrast-to-Noise Ratio (Rodriguez-Molares et al., IEEE TUFFC 2020) in [0, 1]."""
    x_in = envelope[roi_in].ravel()
    x_out = envelope[roi_out].ravel()
    if x_in.size == 0 or x_out.size == 0:
        return float("nan")
    lo = float(min(x_in.min(), x_out.min()))
    hi = float(max(x_in.max(), x_out.max()))
    if hi <= lo + 1e-12:
        return 0.0
    bins = np.linspace(lo, hi, n_bins + 1)
    p_in, _ = np.histogram(x_in, bins=bins, density=False)
    p_out, _ = np.histogram(x_out, bins=bins, density=False)
    p_in = p_in / max(p_in.sum(), 1)
    p_out = p_out / max(p_out.sum(), 1)
    overlap = float(np.sum(np.minimum(p_in, p_out)))
    return float(1.0 - overlap)


def compute_cnr_cr(
    bmode_db: np.ndarray,
    roi_in: np.ndarray,
    roi_out: np.ndarray,
) -> Tuple[float, float]:
    """Contrast-to-Noise Ratio (CNR) and Contrast Ratio (CR, dB) on log-compressed B-mode."""
    x_in = bmode_db[roi_in].ravel()
    x_out = bmode_db[roi_out].ravel()
    mu_in, mu_out = float(np.mean(x_in)), float(np.mean(x_out))
    var_in, var_out = float(np.var(x_in)), float(np.var(x_out))
    cr = abs(mu_in - mu_out)
    cnr = cr / (np.sqrt(var_in + var_out) + 1e-8)
    return float(cnr), float(cr)


def compute_fwhm(profile_envelope: np.ndarray, spacing_m: float) -> float:
    """Compute -6 dB Full Width at Half Maximum (in mm) along a 1D envelope profile."""
    env = np.asarray(profile_envelope, dtype=np.float64)
    peak_idx = int(np.argmax(env))
    half = 0.5 * env[peak_idx]
    if half <= 1e-12:
        return float("nan")
    left = peak_idx
    while left > 0 and env[left] >= half:
        left -= 1
    right = peak_idx
    while right < len(env) - 1 and env[right] >= half:
        right += 1
    return float((right - left) * spacing_m * 1e3)  # mm


def compute_lag_one_coherence(delayed_el_iq: np.ndarray) -> float:
    """Lag-One Spatial Coherence (LOC, Long et al. 2018) across adjacent receive elements [E, Nz, Nx]."""
    s1 = delayed_el_iq[:-1]
    s2 = delayed_el_iq[1:]
    num = np.real(np.sum(s1 * np.conj(s2), axis=0))
    den = np.sqrt(np.sum(np.abs(s1) ** 2, axis=0) * np.sum(np.abs(s2) ** 2, axis=0)) + 1e-12
    return float(np.mean(num / den))


def paired_bootstrap_ci_and_wilcoxon(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    n_resamples: int = 1000,
    seed: int = 42,
) -> Dict[str, float]:
    """Paired bootstrap 95% CI on (scores_a - scores_b) and paired Wilcoxon signed-rank p-value."""
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    diff = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_resamples, len(diff)))
    boot_means = diff[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    try:
        _, pval = wilcoxon(diff)
        pval = float(pval)
    except ValueError:
        pval = 1.0
    return {
        "mean_diff": float(diff.mean()),
        "ci95_lo": float(ci_lo),
        "ci95_hi": float(ci_hi),
        "wilcoxon_p": pval,
    }
