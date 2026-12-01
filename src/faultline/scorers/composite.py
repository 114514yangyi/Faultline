"""Composition: all-of, and the default factory for a task."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from .base import ScoreResult, Scorer
from .state import StateScorer
from .text import TextScorer


class AllOf:
    """Every child must pass; the score is their mean."""

    name = "all_of"

    def __init__(self, scorers: Sequence[Scorer]) -> None:
        self.scorers = list(scorers)

    def score(
        self,
        task,
        final_state: Mapping[str, Any],
        initial_state: Mapping[str, Any],
        messages: Sequence[dict[str, Any]],
    ) -> ScoreResult:
        results = [s.score(task, final_state, initial_state, messages) for s in self.scorers]
        detail: list[dict[str, Any]] = []
        for result in results:
            for item in result.detail:
                detail.append({**item, "scorer": result.scorer})
        return ScoreResult(
            passed=all(r.passed for r in results),
            score=sum(r.score for r in results) / len(results) if results else 1.0,
            detail=detail,
            scorer=self.name,
        )


def scorer_for(task) -> Scorer:
    """Build the judge for a task: state always, text only when the task declares rules."""
    rules = getattr(task, "text_rules", ())
    if rules:
        return AllOf([StateScorer(), TextScorer(rules)])
    return StateScorer()
