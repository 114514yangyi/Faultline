"""Text scorer: required and forbidden phrases.

Used for the part of a task that state cannot express — "the answer must say the fare is
non-refundable" — and, deliberately, never as the sole judge of whether an action happened.
A model can write the right sentence and call nothing, which is exactly the failure the state
scorer exists to catch.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from .base import ScoreResult


@dataclass(frozen=True)
class TextRule:
    pattern: str
    required: bool = True
    why: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"pattern": self.pattern, "required": self.required, "why": self.why}


def _final_answer(messages: Sequence[dict[str, Any]]) -> str:
    for message in reversed(messages):
        if message.get("role") == "assistant" and message.get("content"):
            return str(message["content"])
    return ""


class TextScorer:
    name = "text"

    def __init__(self, rules: Sequence[TextRule | dict[str, Any]] = ()) -> None:
        self.rules = [
            rule if isinstance(rule, TextRule) else TextRule(**rule) for rule in rules
        ]

    def score(
        self,
        task,
        final_state: Mapping[str, Any],
        initial_state: Mapping[str, Any],
        messages: Sequence[dict[str, Any]],
    ) -> ScoreResult:
        text = _final_answer(messages)
        detail: list[dict[str, Any]] = []
        for rule in self.rules:
            found = re.search(rule.pattern, text, re.IGNORECASE) is not None
            ok = found if rule.required else not found
            detail.append(
                {
                    "op": "required" if rule.required else "forbidden",
                    "path": f"/text/{rule.pattern}",
                    "ok": ok,
                    "expected": rule.required,
                    "found": found,
                    "detail": "" if ok else ("missing" if rule.required else "forbidden phrase present"),
                    "why": rule.why,
                }
            )
        passed = all(item["ok"] for item in detail) if detail else True
        return ScoreResult(
            passed=passed,
            score=sum(item["ok"] for item in detail) / len(detail) if detail else 1.0,
            detail=detail,
            scorer=self.name,
        )
