"""Model comparison and ranking stability.

A leaderboard position is only meaningful if it survives resampling of the task set. These
helpers report the paired interval and, separately, how often the ordering is reproduced
across bootstrap replicates.
"""

from __future__ import annotations

from collections import Counter
from typing import Iterable, Mapping

import numpy as np

from .bootstrap import paired_bootstrap


def _task_means(runs: Mapping[str, Iterable[float]]) -> dict[str, float]:
    return {task: float(np.mean(list(v))) for task, v in runs.items()}


def pairwise_compare(
    runs_a: Mapping[str, Iterable[float]],
    runs_b: Mapping[str, Iterable[float]],
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, object]:
    tasks = sorted(set(runs_a) & set(runs_b))
    if not tasks:
        raise ValueError("no shared tasks")
    a = [float(np.mean(list(runs_a[t]))) for t in tasks]
    b = [float(np.mean(list(runs_b[t]))) for t in tasks]
    out = paired_bootstrap(a, b, n_boot=n_boot, alpha=alpha, seed=seed)
    out["tasks"] = tasks
    out["win_rate"] = float(np.mean([1.0 if x > y else 0.0 for x, y in zip(a, b)]))
    out["tie_rate"] = float(np.mean([1.0 if x == y else 0.0 for x, y in zip(a, b)]))
    return out


def ranking_stability(
    models: Mapping[str, Mapping[str, Iterable[float]]],
    n_boot: int = 2_000,
    seed: int = 0,
) -> dict[str, object]:
    """Fraction of bootstrap replicates that reproduce the point-estimate ordering."""
    names = sorted(models)
    tasks = sorted(set.intersection(*(set(models[m]) for m in names)))
    if not tasks:
        raise ValueError("no shared tasks")

    matrix = {
        m: np.array([float(np.mean(list(models[m][t]))) for t in tasks]) for m in names
    }
    point_order = tuple(sorted(names, key=lambda m: -matrix[m].mean()))

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(tasks), size=(n_boot, len(tasks)))
    orders = Counter()
    for row in idx:
        scores = {m: matrix[m][row].mean() for m in names}
        orders[tuple(sorted(names, key=lambda m: -scores[m]))] += 1

    return {
        "point_order": point_order,
        "stability": orders[point_order] / n_boot,
        "most_frequent_order": orders.most_common(1)[0][0],
        "orders": {",".join(k): v for k, v in orders.most_common(5)},
        "n_tasks": len(tasks),
    }
