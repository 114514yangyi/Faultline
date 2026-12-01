#!/usr/bin/env python
"""Resume-grade metrics from episodes on disk, re-scored with the current rules.

Loads sweep episode files, re-grades every episode with the check definitions that are
in the tree right now, and reports the numbers a results section needs: per-condition
success with a task-level bootstrap CI, robustness retention per fault class (with a
bootstrap CI on the ratio), and pass@k / pass^k on the clean condition.

    python experiments/metrics_from_disk.py experiments/before_fix/*/episodes.jsonl

The bootstrap unit is the task, not the episode: trials of one task share difficulty.
"""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from faultline.stats import bootstrap_ci, pass_at_k, pass_hat_k

from rescore import rescore  # experiments/rescore.py


def _task_trials(rows: list[dict]) -> dict[str, list[int]]:
    """task_id -> trial outcomes, one row per episode (already re-scored)."""
    by_task: dict[str, list[int]] = defaultdict(list)
    for row in rows:
        by_task[row["task_id"]].append(int(row["after"]))
    return dict(by_task)


def _ratio_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 10_000, seed: int = 0) -> dict[str, float]:
    """Bootstrap CI for mean(b) / mean(a) over matched task samples (a = clean)."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, a.size, size=(n_boot, a.size))
    ratios = b[idx].mean(axis=1) / np.where(a[idx].mean(axis=1) == 0, np.nan, a[idx].mean(axis=1))
    ratios = ratios[~np.isnan(ratios)]
    lo, hi = np.quantile(ratios, [0.025, 0.975])
    return {
        "retention": float(b.mean() / a.mean()),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "n_tasks": int(a.size),
    }


def _condition_arrays(rows: list[dict]) -> dict[str, np.ndarray]:
    """condition -> per-task success array, tasks aligned across conditions by id."""
    by_condition: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        by_condition[row["condition"]][row["task_id"]].append(int(row["after"]))
    tasks = sorted({row["task_id"] for row in rows})
    return {
        condition: np.array(
            [np.mean(by_condition[condition][task]) for task in tasks]
        )
        for condition in by_condition
    }


def main() -> int:
    paths = [Path(p) for p in sys.argv[1:]]
    if not paths:
        print(__doc__)
        return 2
    rows = [row for path in paths for row in rescore(path)]
    print(f"episodes: {len(rows)}, tasks: {len({r['task_id'] for r in rows})}\n")

    arrays = _condition_arrays(rows)
    clean = arrays["clean"]

    print("| condition | episodes | success | 95% CI |")
    print("|---|---|---:|---|")
    for condition in sorted(arrays):
        n = sum(1 for r in rows if r["condition"] == condition)
        ci = bootstrap_ci(arrays[condition])
        print(
            f"| {condition} | {n} | {ci['mean']:.3f} |"
            f" [{ci['ci_low']:.3f}, {ci['ci_high']:.3f}] |"
        )
    print()

    print("| fault class | retention RR(f) | 95% CI |")
    print("|---|---:|---|")
    for condition, arr in sorted(arrays.items()):
        if condition == "clean":
            continue
        rr = _ratio_ci(clean, arr)
        print(f"| {condition} | {rr['retention']:.3f} | [{rr['ci_low']:.3f}, {rr['ci_high']:.3f}] |")
    print()

    p = clean
    print(f"clean pass@3 = {pass_at_k(p, 3):.3f}   pass^3 = {pass_hat_k(p, 3):.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
