"""Episode-level metrics and aggregation.

Two rules keep these numbers honest:

* recovery is only credited when a *later* call to the same tool actually succeeds after a
  faulted one; a model that says "I retried" gets nothing;
* redundant calls are counted, so "call it again and hope" shows up as a cost rather than a
  free recovery strategy.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from typing import Any, Iterable

from ..types import EpisodeResult

# Phrases that announce an action rather than perform it. Used only to classify failures,
# never to award credit: the state check remains the sole source of success.
_DECLARATION = re.compile(
    r"\b(i will|i'll|i have|i've|has been|have been|successfully|is now|has now)\b",
    re.IGNORECASE,
)


def declared_without_action(ep: EpisodeResult) -> bool:
    """True when the agent claims completion or intent while the environment is untouched.

    This is the failure the state-based scorer exists to catch: a confident sentence that
    performs no action. Computed from the transcript only for *reporting*; success is still
    decided solely by the checks.
    """
    if ep.success:
        return False
    initial = (ep.manifest or {}).get("initial_state")
    if initial is not None and ep.final_state and ep.final_state != initial:
        return False  # something changed; a wrong action is a different bucket
    final = ""
    for message in reversed(ep.messages):
        if message.get("role") == "assistant":
            final = message.get("content") or ""
            break
    return bool(final) and bool(_DECLARATION.search(final))


def episode_metrics(ep: EpisodeResult) -> dict[str, Any]:
    faulted = [c for c in ep.calls if c.faulted]
    delivered = [c for c in ep.calls if c.fault_applied]
    recovered = 0
    for i, call in enumerate(ep.calls):
        if not call.fault_applied:
            continue
        if any(
            later.tool == call.tool and later.ok and not later.faulted
            for later in ep.calls[i + 1:]
        ):
            recovered += 1

    redundant = 0
    for prev, cur in zip(ep.calls, ep.calls[1:]):
        if prev.tool == cur.tool and prev.arguments == cur.arguments:
            redundant += 1

    assistant_turns = sum(1 for m in ep.messages if m.get("role") == "assistant")
    return {
        "task_id": ep.task_id,
        "trial": ep.trial,
        "success": int(ep.success),
        "read_only_violations": int(
            any(not c["ok"] for c in ep.checks if c["op"] == "unchanged")
        ),
        "assistant_turns": assistant_turns,
        "tool_calls": len(ep.calls),
        "faulted_calls": len(faulted),
        "faults_delivered": len(delivered),
        "transport_errors": sum(1 for c in ep.calls if c.error_code and not c.ok),
        "schema_invalid_calls": sum(1 for c in ep.calls if not c.schema_valid),
        "redundant_calls": redundant,
        "recovered_faults": recovered,
        "recovery_rate": (recovered / len(delivered)) if delivered else 0.0,
        "declared_without_action": int(declared_without_action(ep)),
        "prompt_tokens": ep.prompt_tokens,
        "completion_tokens": ep.completion_tokens,
        "wall_ms": ep.wall_ms,
        "stop_reason": ep.stop_reason,
        "error": ep.error,
    }


def per_task_success(episodes: Iterable[EpisodeResult]) -> dict[str, list[int]]:
    out: dict[str, list[int]] = defaultdict(list)
    for ep in episodes:
        out[ep.task_id].append(int(ep.success))
    return dict(out)


def summarize(episodes: list[EpisodeResult]) -> dict[str, Any]:
    if not episodes:
        return {"n_episodes": 0}
    rows = [episode_metrics(ep) for ep in episodes]
    by_task = per_task_success(episodes)
    n = len(rows)
    attempted = sum(r["faulted_calls"] for r in rows)
    delivered = sum(r["faults_delivered"] for r in rows)
    recovered = sum(r["recovered_faults"] for r in rows)
    latency = sorted(r["wall_ms"] for r in rows)
    declarations = sum(r["declared_without_action"] for r in rows)
    failures = sum(1 for r in rows if not r["success"])
    return {
        "n_episodes": n,
        "declared_without_action": declarations,
        "declared_share_of_failures": (declarations / failures) if failures else float("nan"),
        "n_tasks": len(by_task),
        "success_rate": sum(r["success"] for r in rows) / n,
        "task_success": {
            task: sum(v) / len(v) for task, v in sorted(by_task.items())
        },
        "schema_invalid_rate": sum(r["schema_invalid_calls"] for r in rows) / max(1, sum(r["tool_calls"] for r in rows)),
        "redundant_call_rate": sum(r["redundant_calls"] for r in rows) / max(1, sum(r["tool_calls"] for r in rows)),
        "injection_effectiveness": (delivered / attempted) if attempted else float("nan"),
        "recovery_rate": (recovered / delivered) if delivered else 0.0,
        "avg_turns": sum(r["assistant_turns"] for r in rows) / n,
        "avg_tool_calls": sum(r["tool_calls"] for r in rows) / n,
        "avg_prompt_tokens": sum(r["prompt_tokens"] for r in rows) / n,
        "avg_completion_tokens": sum(r["completion_tokens"] for r in rows) / n,
        "p50_wall_ms": latency[len(latency) // 2],
        "p95_wall_ms": latency[min(len(latency) - 1, int(len(latency) * 0.95))],
        "total_cost_proxy": sum(r["prompt_tokens"] + r["completion_tokens"] for r in rows),
    }


def dump_episode(ep: EpisodeResult) -> str:
    return json.dumps(ep.to_dict(), ensure_ascii=False, indent=2)
