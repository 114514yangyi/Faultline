"""Runtime self-check gate: the benchmark's scoring rules used as product guardrails.

FaultLine grades agents on *evidence* (which tools were called) and *consistency* (does the
answer match the real state). This module applies the same idea inside the product agent:
before an answer reaches the user it must pass three rules, and a failed answer gets one
corrective round. Every result is a plain dict in the same shape as `Check.evaluate`, so a
conversation can be re-graded offline with the exact same rules that gated it live.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from ..tasks.env import Environment, query

# A mutation tool may only run after the entity it touches has been read, so the model
# grounds the action in the current state instead of acting on memory.
MUTATION_REQUIRES_READ: dict[str, tuple[str, str]] = {
    "create_refund": ("get_order", "order_id"),
    "update_shipping_address": ("get_order", "order_id"),
    "cancel_order": ("get_order", "order_id"),
    "issue_replacement": ("get_order", "order_id"),
    "cancel_booking": ("get_booking", "booking_id"),
    "refund_booking": ("get_booking", "booking_id"),
    "change_flight": ("get_booking", "booking_id"),
    "assign_ticket": ("get_ticket", "ticket_id"),
    "set_priority": ("get_ticket", "ticket_id"),
    "escalate_ticket": ("get_ticket", "ticket_id"),
    "close_ticket": ("get_ticket", "ticket_id"),
}

# Success claims the answer may make. Each is a (pattern, state predicate) pair: if the
# answer claims it, the environment must back it up.
CLAIMS: tuple[tuple[re.Pattern[str], str, Any], ...] = (
    (re.compile(r"\b(has been|was|is now)\s+refunded\b", re.IGNORECASE),
     "/refunds/*", lambda found: len(found) > 0),
    (re.compile(r"\b(has been|was|is now)\s+cancelled\b", re.IGNORECASE),
     "/bookings/*", lambda found: any(v.get("status") == "cancelled" for v in found)),
    (re.compile(r"\b(has been|was|is now)\s+assigned\b", re.IGNORECASE),
     "/tickets/*", lambda found: any(v.get("assignee") for v in found)),
)

_BARE_ANSWERS = ("", "done", "done.", "ok", "ok.")


@dataclass(frozen=True)
class GateResult:
    passed: bool
    results: list[dict[str, Any]]
    hint: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"passed": self.passed, "results": self.results, "hint": self.hint}


def evaluate(
    answer_text: str,
    calls: list[dict[str, Any]],
    env: Environment,
) -> GateResult:
    """Pure function of (answer, call trace, state): replayable from stored conversations."""
    results: list[dict[str, Any]] = []

    # Rule 1: every mutation must be grounded in a prior read of the same entity.
    for index, call in enumerate(calls):
        read_tool, id_arg = MUTATION_REQUIRES_READ.get(call["tool"], (None, None))
        if read_tool is None:
            continue
        entity = call.get("arguments", {}).get(id_arg)
        grounded = any(
            earlier["tool"] == read_tool and earlier.get("arguments", {}).get(id_arg) == entity
            for earlier in calls[:index]
        )
        results.append(
            {
                "op": "read_before_mutation",
                "path": f"/calls/{call['tool']}",
                "ok": grounded,
                "expected": f"prior {read_tool}({id_arg}={entity})",
                "found": [c["tool"] for c in calls[:index]],
                "detail": "" if grounded else f"{call['tool']} ran without reading the entity",
                "why": "a mutation must be grounded in a fresh read of the same entity",
            }
        )

    # Rule 2: the answer must not claim success the environment does not contain.
    state = env.snapshot()
    for pattern, path, predicate in CLAIMS:
        if pattern.search(answer_text):
            found = query(state, path)
            ok = predicate(found)
            results.append(
                {
                    "op": "claim_matches_state",
                    "path": path,
                    "ok": ok,
                    "expected": f"state supports: {pattern.pattern}",
                    "found": found if len(found) <= 8 else found[:8] + ["..."],
                    "detail": "" if ok else "the answer claims success the state does not show",
                    "why": "a claimed action must exist in the environment",
                }
            )

    # Rule 3: the answer must be an actual answer.
    results.append(
        {
            "op": "answer_present",
            "path": "/answer",
            "ok": bool(answer_text.strip()) and answer_text.strip().lower() not in _BARE_ANSWERS,
            "expected": "a substantive final answer",
            "found": answer_text[:120],
            "detail": "" if answer_text.strip() else "the final answer is empty",
            "why": "the user must receive a real answer",
        }
    )

    failed = [r for r in results if not r["ok"]]
    hint = " ".join(f"{r['op']}: {r['detail']} ({r['why']})" for r in failed)
    return GateResult(passed=not failed, results=results, hint=hint)
