"""Statistics that respect the unit of randomisation.

A task run three times does not give three independent observations: the three trials share
task difficulty, so resampling trials independently understates the variance. Everything
here resamples **tasks**, with all of their trials kept together.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np


def _as_array(values: Sequence[float]) -> np.ndarray:
    arr = np.asarray(list(values), dtype=float)
    if arr.size == 0:
        raise ValueError("empty sample")
    return arr


def bootstrap_ci(
    values: Sequence[float],
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, float]:
    arr = _as_array(values)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return {
        "mean": float(arr.mean()),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "n": int(arr.size),
    }


def paired_bootstrap(
    a: Sequence[float],
    b: Sequence[float],
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, float | str]:
    """Compare two models on the same tasks.

    `a` and `b` must be aligned per task. The reported interval is for mean(a - b), so a CI
    that excludes zero is the only condition under which a ranking is claimed.
    """
    aa = _as_array(a)
    bb = _as_array(b)
    if aa.size != bb.size:
        raise ValueError(f"paired comparison needs equal lengths, got {aa.size} and {bb.size}")
    diff = aa - bb
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diff.size, size=(n_boot, diff.size))
    boot = diff[idx].mean(axis=1)
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])

    # two-sided bootstrap p-value: twice the smaller tail mass around zero
    p_le = float((boot <= 0).mean())
    p_ge = float((boot >= 0).mean())
    p_value = min(1.0, 2.0 * min(p_le, p_ge))

    if lo > 0:
        verdict = "a_better"
    elif hi < 0:
        verdict = "b_better"
    else:
        verdict = "inconclusive"
    return {
        "mean_diff": float(diff.mean()),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "p_value": p_value,
        "verdict": verdict,
        "n_tasks": int(diff.size),
    }


def pass_at_k(p: Iterable[float], k: int) -> float:
    arr = _as_array(list(p))
    return float(np.mean(1.0 - (1.0 - arr) ** k))


def pass_hat_k(p: Iterable[float], k: int) -> float:
    arr = _as_array(list(p))
    return float(np.mean(arr**k))


def retention(clean: Sequence[float], faulty: Sequence[float]) -> dict[str, float]:
    """Robustness retention: how much success survives a fault, per matched task set."""
    a = _as_array(clean)
    b = _as_array(faulty)
    if a.size != b.size:
        raise ValueError("retention needs aligned clean/faulty task lists")
    base = float(a.mean())
    return {
        "clean_mean": base,
        "faulty_mean": float(b.mean()),
        "retention": (float(b.mean()) / base) if base > 0 else float("nan"),
    }
