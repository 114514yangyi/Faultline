"""Model adapters: one interface, explicit capabilities.

Different providers differ in ways that silently corrupt a comparison if they are not written
down: some do not accept a seed, some do not support tool calling, some have a smaller context.
A harness must expose that, not average over it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, Sequence

from ..runner.client import Completion


@dataclass(frozen=True)
class Capabilities:
    tools: bool = True
    seed: bool = True
    streaming: bool = False
    max_context: int = 8192

    def to_dict(self) -> dict[str, Any]:
        return {
            "tools": self.tools,
            "seed": self.seed,
            "streaming": self.streaming,
            "max_context": self.max_context,
        }


class ModelAdapter(Protocol):
    name: str
    capabilities: Capabilities

    def complete(self, messages: Sequence[dict[str, Any]], tools: Sequence[dict[str, Any]]) -> Completion: ...
