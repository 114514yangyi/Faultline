"""Context budget.

A long trajectory eventually exceeds the model's window. Dropping the *oldest tool observations*
first is deliberate: the user's request and the most recent results are the parts an agent still
needs, while a result it already acted on is the cheapest thing to lose. Every truncation is
counted, because a run that only succeeded after 40 % of its observations were thrown away is not
the same result as one that fit.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Sequence

TRUNCATED = "[observation truncated to fit the context window]"


@dataclass
class ContextBudget:
    max_chars: int = 24_000
    keep_recent_observations: int = 4
    min_observation_chars: int = 200

    def usage(self, messages: Sequence[dict[str, Any]]) -> int:
        return len(json.dumps(list(messages), ensure_ascii=False))

    def trim(self, messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
        """Return (messages, truncations). Never drops system or the current user turn."""
        if self.max_chars <= 0 or self.usage(messages) <= self.max_chars:
            return messages, 0

        trimmed = list(messages)
        truncations = 0
        tool_indices = [
            i for i, m in enumerate(trimmed)
            if m.get("role") == "tool" and len(str(m.get("content", ""))) > self.min_observation_chars
        ]
        for index in tool_indices[: max(0, len(tool_indices) - self.keep_recent_observations)]:
            if self.usage(trimmed) <= self.max_chars:
                break
            trimmed[index] = {**trimmed[index], "content": TRUNCATED}
            truncations += 1
        return trimmed, truncations
