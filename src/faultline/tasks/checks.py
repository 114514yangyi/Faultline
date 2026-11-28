"""Declarative final-state assertions.

A check never looks at the agent's text. It resolves a path in the final environment
state and compares it, so "the model said it refunded the order" scores zero unless the
refund object actually exists.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .env import query


@dataclass(frozen=True)
class Check:
    op: str
    path: str
    value: Any = None
    why: str = ""

    def evaluate(self, final_state: dict[str, Any], initial_state: dict[str, Any]) -> dict[str, Any]:
        found = query(final_state, self.path)
        ok, detail = self._apply(found, final_state, initial_state)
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


def evaluate_all(
    checks: tuple[Check, ...] | list[Check],
    final_state: dict[str, Any],
    initial_state: dict[str, Any],
) -> tuple[bool, list[dict[str, Any]]]:
    results = [c.evaluate(final_state, initial_state) for c in checks]
    return all(r["ok"] for r in results), results
