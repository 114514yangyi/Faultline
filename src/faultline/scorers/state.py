"""State scorer: the default, and the only one allowed to decide success on its own."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from ..tasks.checks import Check, evaluate_all
from .base import ScoreResult, Scorer


class StateScorer:
    name = "state"

    def __init__(self, checks: tuple[Check, ...] | None = None) -> None:
        self._checks = checks

    def score(
        self,
        task,
        final_state: Mapping[str, Any],
        initial_state: Mapping[str, Any],
        messages: Sequence[dict[str, Any]],
    ) -> ScoreResult:
        checks = self._checks if self._checks is not None else task.checks
        passed, detail = evaluate_all(checks, dict(final_state), dict(initial_state))
        failed = sum(1 for item in detail if not item["ok"])
        total = max(1, len(detail))
        return ScoreResult(
            passed=passed,
            score=1.0 - failed / total,
            detail=detail,
            scorer=self.name,
        )
