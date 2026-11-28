"""Simulation study for the adaptive sampler.

A 60-task real experiment cannot establish that an allocation policy is better: the effect
size is smaller than the noise. So the policy is validated where ground truth exists —
synthetic tasks with known success probabilities, where CI coverage, interval width and
ranking accuracy are all computable.

Reported per strategy:

* **coverage** — share of replications whose 95 % interval contains the true difference;
* **width** — mean interval width at an identical episode budget;
* **decision accuracy** — share of replications that reach the correct verdict
  (A better / B better / inconclusive treated as a loss when the truth is non-zero).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .adaptive import TaskStat, allocate


@dataclass
class SimulationConfig:
    n_tasks: int = 40
    pilot_trials: int = 2
    budget: int = 2          # extra trials per task under the uniform policy
    delta: float = 0.10      # true difference between model A and model B
    replicates: int = 300
    n_boot: int = 600
    alpha: float = 0.05
    max_extra_per_task: int = 4
    use_contrast: bool = False
    seed: int = 0


@dataclass
class StrategyResult:
    strategy: str
    coverage: float
    mean_width: float
    decision_accuracy: float
    mean_episodes: float
    per_replicate: list[dict[str, Any]] = field(default_factory=list)


def _task_probabilities(rng: np.random.Generator, n: int, delta: float) -> tuple[np.ndarray, np.ndarray, float]:
    p_a = rng.uniform(0.30, 0.95, size=n)
    p_b = np.clip(p_a + delta, 0.0, 1.0)
    return p_a, p_b, float((p_b - p_a).mean())


def _paired_interval(
    a_task: np.ndarray, b_task: np.ndarray, n_boot: int, alpha: float, rng: np.random.Generator
) -> tuple[float, float, float]:
    diff = a_task - b_task
    idx = rng.integers(0, diff.size, size=(n_boot, diff.size))
    boot = diff[idx].mean(axis=1)
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    return float(diff.mean()), float(lo), float(hi)


def _draw_bernoulli(rng: np.random.Generator, p: np.ndarray, trials: np.ndarray) -> np.ndarray:
    """Success counts for `trials[i]` attempts at probability `p[i]`."""
    return rng.binomial(trials, p)


def run_strategy(cfg: SimulationConfig, strategy: str) -> StrategyResult:
    rng = np.random.default_rng(cfg.seed)
    n = cfg.n_tasks
    uniform_extra = cfg.budget
    remaining_per_task = cfg.budget if strategy == "uniform" else cfg.budget * n

    rows: list[dict[str, Any]] = []
    for rep in range(cfg.replicates):
        p_a, p_b, true_diff = _task_probabilities(rng, n, cfg.delta)

        trials_a = np.full(n, cfg.pilot_trials)
        trials_b = np.full(n, cfg.pilot_trials)
        succ_a = _draw_bernoulli(rng, p_a, trials_a)
        succ_b = _draw_bernoulli(rng, p_b, trials_b)

        if strategy == "uniform":
            trials_a += uniform_extra
            trials_b += uniform_extra
            succ_a += _draw_bernoulli(rng, p_a, np.full(n, uniform_extra))
            succ_b += _draw_bernoulli(rng, p_b, np.full(n, uniform_extra))
        else:
            if strategy == "oracle":
                # Ceiling: allocate with the true success probabilities. Not a runtime
                # policy, only a reference line for how much allocation *could* buy.
                stats = [
                    TaskStat(task_id=str(i), successes=0, trials=int(trials_a[i]), p_hint=float(p_a[i]))
                    for i in range(n)
                ]
                contrast = None
            else:
                stats = [
                    TaskStat(task_id=str(i), successes=int(succ_a[i]), trials=int(trials_a[i]))
                    for i in range(n)
                ]
                contrast = (
                    {str(i): abs(succ_a[i] / trials_a[i] - succ_b[i] / trials_b[i]) for i in range(n)}
                    if cfg.use_contrast
                    else None
                )
            extra = allocate(
                stats,
                remaining=remaining_per_task,
                strategy="uncertainty",
                max_extra_per_task=cfg.max_extra_per_task,
                contrast=contrast,
            )
            for key, add in extra.items():
                i = int(key)
                trials_a[i] += add
                trials_b[i] += add
                succ_a[i] += _draw_bernoulli(rng, np.array([p_a[i]]), np.array([add]))[0]
                succ_b[i] += _draw_bernoulli(rng, np.array([p_b[i]]), np.array([add]))[0]

        rate_a = succ_a / trials_a
        rate_b = succ_b / trials_b
        # b - a, so the sign matches true_diff
        mean_diff, lo, hi = _paired_interval(rate_b, rate_a, cfg.n_boot, cfg.alpha, rng)

        covered = lo <= true_diff <= hi
        if hi < 0:
            verdict = "a_better"
        elif lo > 0:
            verdict = "b_better"
        else:
            verdict = "inconclusive"
        correct = verdict == "b_better" if true_diff > 0 else verdict == "a_better"

        rows.append(
            {
                "replicate": rep,
                "true_diff": true_diff,
                "estimate": mean_diff,
                "ci_low": lo,
                "ci_high": hi,
                "covered": bool(covered),
                "width": hi - lo,
                "verdict": verdict,
                "correct": bool(correct),
                "episodes": int((trials_a + trials_b).sum()),
            }
        )

    return StrategyResult(
        strategy=strategy,
        coverage=float(np.mean([r["covered"] for r in rows])),
        mean_width=float(np.mean([r["width"] for r in rows])),
        decision_accuracy=float(np.mean([r["correct"] for r in rows])),
        mean_episodes=float(np.mean([r["episodes"] for r in rows])),
        per_replicate=rows,
    )


def run(config: SimulationConfig | None = None) -> dict[str, Any]:
    cfg = config or SimulationConfig()
    uniform = run_strategy(cfg, "uniform")
    adaptive = run_strategy(cfg, "uncertainty")
    oracle = run_strategy(cfg, "oracle")
    return {
        "config": cfg.__dict__,
        "uniform": {
            "coverage": uniform.coverage,
            "mean_width": uniform.mean_width,
            "decision_accuracy": uniform.decision_accuracy,
            "mean_episodes": uniform.mean_episodes,
        },
        "adaptive": {
            "coverage": adaptive.coverage,
            "mean_width": adaptive.mean_width,
            "decision_accuracy": adaptive.decision_accuracy,
            "mean_episodes": adaptive.mean_episodes,
        },
        "oracle": {
            "coverage": oracle.coverage,
            "mean_width": oracle.mean_width,
            "decision_accuracy": oracle.decision_accuracy,
            "mean_episodes": oracle.mean_episodes,
        },
        "width_reduction": 1.0 - (adaptive.mean_width / uniform.mean_width) if uniform.mean_width else 0.0,
        "oracle_width_reduction": 1.0 - (oracle.mean_width / uniform.mean_width) if uniform.mean_width else 0.0,
        "decision_gain": adaptive.decision_accuracy - uniform.decision_accuracy,
    }
