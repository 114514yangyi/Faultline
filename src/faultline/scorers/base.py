"""Scorers: the pluggable judgement layer.

A harness that hard-codes "compare final state to expected state" can only answer one kind of
question. FaultLine keeps scoring behind an interface so a task can be judged by environment
state, by required/forbidden phrases in the reply, or by several scorers composed together —
and so a report can say *which* judge produced a failure.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol, Sequence

from ..types import EpisodeResult, TaskSpec


@dataclass
class ScoreResult:
    passed: bool
    score: float = 1.0
    detail: list[dict[str, Any]] = field(default_factory=list)
    scorer: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"scorer": self.scorer, "passed": self.passed, "score": self.score, "detail": self.detail}


class Scorer(Protocol):
    name: str

    def score(
        self,
        task: TaskSpec,
        final_state: Mapping[str, Any],
        initial_state: Mapping[str, Any],
        messages: Sequence[dict[str, Any]],
    ) -> ScoreResult: ...
