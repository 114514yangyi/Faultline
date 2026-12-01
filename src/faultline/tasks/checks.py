"""Declarative pass criteria.

State checks resolve a path in the final environment state and compare it, so "the model
said it refunded the order" scores zero unless the refund object actually exists. Evidence
checks (answer_matches, required_calls, any_calls) instead inspect the agent's final answer
and its tool-call trace, so a read-only question cannot pass without looking anything up.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Sequence

from .env import query


@dataclass(frozen=True)
class Check:
    op: str
    path: str
    value: Any = None
    why: str = ""

    def evaluate(
        self,
        final_state: dict[str, Any],
        initial_state: dict[str, Any],
        answer_text: str = "",
        calls: Sequence[str] = (),
    ) -> dict[str, Any]:
        found = query(final_state, self.path)
        ok, detail = self._apply(found, final_state, initial_state, answer_text, tuple(calls))
        return {
            "op": self.op,
            "path": self.path,
            "ok": ok,
            "expected": self.value,
            "found": found if len(found) <= 8 else found[:8] + ["..."],
            "detail": detail,
            "why": self.why,
        }

    def _apply(
        self,
        found: list[Any],
        final_state: dict[str, Any],
        initial_state: dict[str, Any],
        answer_text: str,
        calls: tuple[str, ...],
    ) -> tuple[bool, str]:
        op = self.op
        if op == "eq":
            if not found:
                return False, "path missing"
            bad = [v for v in found if v != self.value]
            return (not bad), "" if not bad else f"{len(bad)} value(s) differ"
        if op == "ne":
            bad = [v for v in found if v == self.value]
            return (not bad), "" if not bad else "forbidden value present"
        if op == "exists":
            return bool(found), "present" if found else "missing"
        if op == "missing":
            return (not found), "absent" if not found else "unexpectedly present"
        if op == "count_eq":
            return len(found) == self.value, f"count={len(found)}"
        if op == "contains":
            for v in found:
                if isinstance(v, str) and isinstance(self.value, str) and self.value in v:
                    return True, "substring found"
                if isinstance(v, (list, tuple)) and self.value in v:
                    return True, "element found"
                if v == self.value:
                    return True, "equal"
            return False, "value not contained"
        if op == "all_in":
            allowed = set(self.value)
            bad = [v for v in found if v not in allowed]
            return (not bad), "" if not bad else f"unexpected values: {bad[:4]}"
        if op == "unchanged":
            changed = [
                k for k in final_state
                if k != "clock" and final_state[k] != initial_state.get(k)
            ]
            return (not changed), "" if not changed else f"mutated: {changed}"
        if op == "answer_matches":
            patterns = self.value if isinstance(self.value, (list, tuple)) else [self.value]
            for pattern in patterns:
                if re.search(str(pattern), answer_text, flags=re.IGNORECASE):
                    return True, f"matched: {pattern}"
            return False, "no pattern matched the final answer"
        if op == "required_calls":
            tools = self.value if isinstance(self.value, (list, tuple)) else [self.value]
            missing = [t for t in tools if t not in calls]
            return (not missing), "" if not missing else f"missing tool call(s): {missing}"
        if op == "any_calls":
            tools = self.value if isinstance(self.value, (list, tuple)) else [self.value]
            hit = [t for t in tools if t in calls]
            return bool(hit), "" if hit else f"none of the accepted tool calls present: {list(tools)}"
        raise ValueError(f"unknown check op: {op}")

    @staticmethod
    def eq(path: str, value: Any, why: str = "") -> "Check":
        return Check("eq", path, value, why)

    @staticmethod
    def count(path: str, n: int, why: str = "") -> "Check":
        return Check("count_eq", path, n, why)

    @staticmethod
    def missing(path: str, why: str = "") -> "Check":
        return Check("missing", path, None, why)

    @staticmethod
    def exists(path: str, why: str = "") -> "Check":
        return Check("exists", path, None, why)

    @staticmethod
    def unchanged(why: str = "state must not change") -> "Check":
        return Check("unchanged", "/", None, why)

    @staticmethod
    def answer_matches(patterns: Sequence[str], why: str = "") -> "Check":
        return Check("answer_matches", "/answer", tuple(patterns), why)

    @staticmethod
    def required_calls(tools: Sequence[str], why: str = "") -> "Check":
        return Check("required_calls", "/calls", tuple(tools), why)

    @staticmethod
    def any_calls(tools: Sequence[str], why: str = "") -> "Check":
        return Check("any_calls", "/calls", tuple(tools), why)


def evaluate_all(
    checks: tuple[Check, ...] | list[Check],
    final_state: dict[str, Any],
    initial_state: dict[str, Any],
    answer_text: str = "",
    calls: Sequence[str] = (),
) -> tuple[bool, list[dict[str, Any]]]:
    results = [c.evaluate(final_state, initial_state, answer_text, calls) for c in checks]
    return all(r["ok"] for r in results), results
