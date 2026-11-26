"""Pure NumPy statistical estimators: Hampel MAD, percentile bootstrap CIs, and paired tests."""
from __future__ import annotations

from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

GAUSSIAN_MAD_SCALE: float = 1.4826


def hampel_mad_cap(values: Sequence[float] | np.ndarray, k: float = 3.0, floor: float = 10.0) -> float:
    """Compute max(floor, median(Z) + k * 1.4826 * MAD(Z))."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("Cannot compute MAD cap on an empty array.")
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    return float(max(floor, med + k * GAUSSIAN_MAD_SCALE * mad))


def bootstrap_ci(
    values: Sequence[float] | np.ndarray,
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int = 0,
) -> Tuple[float, float, float]:
    """Non-parametric percentile bootstrap confidence interval for the sample mean."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return float("nan"), float("nan"), float("nan")
    if arr.size == 1:
        val = float(arr[0])
        return val, val, val
    rng = np.random.default_rng(seed)
    resamples = rng.choice(arr, size=(n_boot, arr.size), replace=True).mean(axis=1)
    lo, hi = np.percentile(resamples, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return float(arr.mean()), float(lo), float(hi)


def paired_diff_ci(
    treatment: Sequence[float] | np.ndarray,
    baseline: Sequence[float] | np.ndarray,
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int = 0,
) -> Tuple[float, float, float]:
    """Seed-paired bootstrap confidence interval on mean(treatment - baseline)."""
    a = np.asarray(treatment, dtype=np.float64)
    b = np.asarray(baseline, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"Paired arrays must have identical shape; got {a.shape} vs {b.shape}.")
    diffs = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diffs.size, size=(n_boot, diffs.size))
    boot_means = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return float(diffs.mean()), float(lo), float(hi)


def aggregate_runs(runs: Iterable[Dict[str, float]], key: str, seed: int = 0) -> Dict[str, object]:
    """Summarize a metric across multi-seed runs with mean, sample SD, and 95% bootstrap CI."""
    vals: List[float] = [float(r[key]) for r in runs]
    mean, lo, hi = bootstrap_ci(vals, seed=seed)
    std = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    return {"mean": mean, "std": std, "ci_lo": lo, "ci_hi": hi, "n": len(vals), "values": vals}


def detection_advantage(
    events: Sequence[Dict[str, object]],
    attacker_workers: Sequence[str],
) -> Tuple[float, float, float]:
    """Return (attacker_reject_rate, clean_reject_rate, advantage) in [0,1] / [-1,1]."""
    atk_set = set(attacker_workers)
    a_tot = sum(1 for e in events if e["worker"] in atk_set)
    a_rej = sum(1 for e in events if e["worker"] in atk_set and e["type"] == "Rejected")
    c_tot = sum(1 for e in events if e["worker"] not in atk_set)
    c_rej = sum(1 for e in events if e["worker"] not in atk_set and e["type"] == "Rejected")
    ar = a_rej / max(a_tot, 1)
    cr = c_rej / max(c_tot, 1)
    return ar, cr, ar - cr
