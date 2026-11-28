"""Trial allocation.

Under a fixed budget, not every task deserves the same number of repetitions. A task that
succeeds 19 times out of 20 contributes almost no information; a task near 50 % contributes
a lot, and a task where two models are tied can flip the ranking on its own.

This module only decides *where* the next trial goes. Whether that policy actually buys a
narrower interval is established in `simulation.py`, against known ground truth.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping


@dataclass
class TaskStat:
    task_id: str
    successes: int
    trials: int
    p_hint: float | None = None

    @property
    def p(self) -> float:
        return self.successes / self.trials if self.trials else 0.0

    @property
    def uncertainty(self) -> float:
        """Bernoulli variance: maximal at p = 0.5."""
        return self.p * (1.0 - self.p)


def _score(stat: TaskStat, contrast: float | None) -> float:
    """Marginal variance reduction from one more trial: p(1-p) / (k(k+1)).

    The smoothed estimate avoids the degenerate p in {0, 1} that a two-trial pilot produces;
    dividing by k(k+1) is what makes the greedy allocation approach the Neyman optimum
    (k_i proportional to sqrt(p_i(1-p_i))) instead of piling trials onto noisy tasks.
    """
    if stat.p_hint is not None:
        p = stat.p_hint
    else:
        p = (stat.successes + 0.5) / (stat.trials + 1.0)
    base = p * (1.0 - p) / (stat.trials * (stat.trials + 1))
    if contrast is None:
        return base
    # A near-tie between the two models is worth a little extra, but this must not
    # overwhelm the variance term: width and ranking accuracy are different objectives.
    return base * (1.0 + 0.5 * (1.0 - min(1.0, contrast)))


def allocate(
    stats: Iterable[TaskStat],
    remaining: int,
    strategy: str = "uncertainty",
    max_extra_per_task: int = 3,
    contrast: Mapping[str, float] | None = None,
) -> dict[str, int]:
    """Return {task_id: extra_trials}. Never exceeds `remaining` in total."""
    pool = list(stats)
    if remaining <= 0 or not pool:
        return {}
    extra = {s.task_id: 0 for s in pool}

    if strategy == "uniform":
        cursor = 0
        while remaining > 0 and any(extra[s.task_id] < max_extra_per_task for s in pool):
            stat = pool[cursor % len(pool)]
            cursor += 1
            if extra[stat.task_id] >= max_extra_per_task:
                continue
            extra[stat.task_id] += 1
            remaining -= 1
        return {k: v for k, v in extra.items() if v}

    if strategy != "uncertainty":
        raise ValueError(f"unknown strategy: {strategy}")

    while remaining > 0:
        candidates = [s for s in pool if extra[s.task_id] < max_extra_per_task]
        if not candidates:
            break
        best = max(
            candidates,
            key=lambda s: (
                _score(s, (contrast or {}).get(s.task_id)),
                -s.trials,
                s.task_id,
            ),
        )
        extra[best.task_id] += 1
        remaining -= 1
        # One more trial lowers this task's marginal value for the next round. The outcome
        # is unknown here, so only the trial count moves.
        best.trials += 1

    return {k: v for k, v in extra.items() if v}


def total_allocated(extra: Mapping[str, int]) -> int:
    return sum(extra.values())
