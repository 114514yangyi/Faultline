"""Aggregation: episodes in, defensible rows out.

Every table is keyed by (model, condition) and reports a task-level bootstrap interval, not a
standard error over episodes. Trials of one task are not independent observations.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable

from ..stats.bootstrap import bootstrap_ci, pass_at_k, pass_hat_k
from ..runner.scoring import declared_without_action
from ..types import EpisodeResult


def group_key(ep: EpisodeResult) -> tuple[str, str]:
    model = str(ep.manifest.get("model", "unknown"))
    condition = str(ep.manifest.get("condition", "clean"))
    return model, condition


def index_episodes(episodes: Iterable[EpisodeResult]) -> dict[tuple[str, str], dict[str, list[int]]]:
    index: dict[tuple[str, str], dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for ep in episodes:
        index[group_key(ep)][ep.task_id].append(int(ep.success))
    return {k: dict(v) for k, v in index.items()}


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def task_kind(task_id: str) -> str:
    """`action` tasks must change state; `refusal` tasks are correct when nothing changes."""
    from ..tasks import get_task

    try:
        return get_task(task_id).kind
    except KeyError:
        return "unknown"


def condition_table(episodes: list[EpisodeResult], baseline: str = "clean", seed: int = 0) -> list[dict]:
    index = index_episodes(episodes)
    clean_by_model: dict[str, dict[str, float]] = {}
    for (model, condition), per_task in index.items():
        if condition == baseline:
            clean_by_model[model] = {t: _mean(v) for t, v in per_task.items()}

    rows: list[dict] = []
    for (model, condition), per_task in sorted(index.items()):
        task_means = [_mean(v) for v in per_task.values()]
        ci = bootstrap_ci(task_means, seed=seed)
        episodes_in_group = [e for e in episodes if group_key(e) == (model, condition)]
        attempted = sum(c.faulted for e in episodes_in_group for c in e.calls)
        delivered = sum(c.fault_applied for e in episodes_in_group for c in e.calls)
        recovered = 0
        for e in episodes_in_group:
            for i, call in enumerate(e.calls):
                if call.fault_applied and any(
                    later.tool == call.tool and later.ok and not later.faulted
                    for later in e.calls[i + 1:]
                ):
                    recovered += 1
        tokens = [e.prompt_tokens + e.completion_tokens for e in episodes_in_group]
        latency = sorted(e.wall_ms for e in episodes_in_group)

        retention = float("nan")
        if condition != baseline and model in clean_by_model:
            paired = [
                (_mean(per_task[t]), clean_by_model[model][t])
                for t in per_task
                if t in clean_by_model[model] and clean_by_model[model][t] > 0
            ]
            if paired:
                retention = _mean([f / c for f, c in paired])

        declared = sum(declared_without_action(e) for e in episodes_in_group)
        rows.append(
            {
                "model": model,
                "condition": condition,
                "episodes": len(episodes_in_group),
                "tasks": len(per_task),
                "success": ci["mean"],
                "ci_low": ci["ci_low"],
                "ci_high": ci["ci_high"],
                "retention": retention,
                "faults": attempted,
                "delivered": delivered,
                "eff": (delivered / attempted) if attempted else float("nan"),
                "recovery": (recovered / delivered) if delivered else float("nan"),
                "declared": declared,
                "avg_tokens": _mean([float(t) for t in tokens]),
                "p95_ms": latency[min(len(latency) - 1, int(len(latency) * 0.95))] if latency else float("nan"),
            }
        )
    return rows


def kind_table(episodes: list[EpisodeResult], seed: int = 0) -> list[dict]:
    """Success split by task kind.

    Refusal tasks succeed when the agent does nothing, so they are easier than action tasks.
    Pooling them hides that: a model can look better by refusing more, and a fault can look
    harmless because half the set was never supposed to change anything.
    """
    grouped: dict[tuple[str, str, str], dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for ep in episodes:
        model, condition = group_key(ep)
        grouped[(model, condition, task_kind(ep.task_id))][ep.task_id].append(int(ep.success))

    rows: list[dict] = []
    for (model, condition, kind), per_task in sorted(grouped.items()):
        task_means = [_mean(v) for v in per_task.values()]
        ci = bootstrap_ci(task_means, seed=seed)
        rows.append(
            {
                "model": model,
                "condition": condition,
                "kind": kind,
                "tasks": len(per_task),
                "success": ci["mean"],
                "ci_low": ci["ci_low"],
                "ci_high": ci["ci_high"],
            }
        )
    return rows


def pass_k_table(episodes: list[EpisodeResult], ks: tuple[int, ...] = (1, 2, 3)) -> list[dict]:
    index = index_episodes(episodes)
    rows: list[dict] = []
    for (model, condition), per_task in sorted(index.items()):
        available = min(len(v) for v in per_task.values())
        if available < 1:
            continue
        per_task_rate = [_mean(v) for v in per_task.values()]
        row: dict = {"model": model, "condition": condition, "trials": available, "tasks": len(per_task)}
        for k in ks:
            if k > available:
                continue
            row[f"pass@{k}"] = pass_at_k(per_task_rate, k)
            row[f"pass^{k}"] = pass_hat_k(per_task_rate, k)
        rows.append(row)
    return rows


def failure_cases(episodes: list[EpisodeResult], limit: int = 5) -> list[EpisodeResult]:
    """Failures with at least one faulted call first: those are the ones worth narrating."""
    failures = [e for e in episodes if not e.success]
    failures.sort(key=lambda e: (-sum(c.faulted for c in e.calls), e.task_id, e.trial))
    return failures[:limit]


def markdown_table(rows: list[dict], columns: list[str], float_fmt: dict[str, str] | None = None) -> str:
    if not rows:
        return "_(no rows)_\n"
    fmt = float_fmt or {}
    header = "| " + " | ".join(columns) + " |"
    sep = "|" + "|".join("---" for _ in columns) + "|"
    lines = [header, sep]
    for row in rows:
        cells = []
        for column in columns:
            value = row.get(column, "")
            if isinstance(value, float):
                spec = fmt.get(column, "{:.3f}")
                cells.append("—" if value != value else spec.format(value))  # NaN -> dash
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"
