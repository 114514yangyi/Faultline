"""Core types shared across the harness."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Mapping


class ToolError(Exception):
    """A domain-level failure that must be shown to the model.

    This is not a harness fault: the tool ran, understood the request, and refused.
    Keeping it distinct from transport faults is what lets the metrics separate
    "the tool was broken" from "the model asked for something illegal".
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message

    def to_observation(self) -> dict[str, Any]:
        return {"ok": False, "error": {"type": self.code, "message": self.message}}


class ToolTransportFault(Exception):
    """The call never reached the service. Raised by the fault injector."""

    def __init__(self, kind: str, message: str, retryable: bool = True) -> None:
        super().__init__(message)
        self.kind = kind
        self.message = message
        self.retryable = retryable


@dataclass(frozen=True)
class ToolSpec:
    """A JSON-Schema tool definition, independent of any model provider."""

    name: str
    description: str
    parameters: Mapping[str, Any]

    def to_openai(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": dict(self.parameters),
            },
        }

    def schema_hash(self) -> str:
        return str(hash(json.dumps(dict(self.parameters), sort_keys=True)))


@dataclass(frozen=True)
class TaskSpec:
    """A single evaluable scenario.

    `checks` are evaluated against the *final environment state*, never against the
    model's text. `fault_classes` lists which injections this task can host without
    destroying its ground truth. `critical_tools` lists the tools whose responses can
    actually change the outcome; faults are only injected there, so a sample is not wasted
    damaging a call nobody reads.
    """

    id: str
    domain: str
    system_prompt: str
    user_message: str
    tool_names: tuple[str, ...]
    initial_state: Mapping[str, Any]
    checks: tuple[Any, ...]
    max_steps: int = 12
    fault_classes: tuple[str, ...] = ("transport", "schema", "semantic", "conflict")
    read_only: bool = False
    critical_tools: tuple[str, ...] = ()
    follow_ups: tuple[str, ...] = ()
    text_rules: tuple[dict[str, Any], ...] = ()
    notes: str = ""

    @property
    def kind(self) -> str:
        """`refusal` tasks are correct when nothing changes; `action` tasks must change state."""
        return "refusal" if self.read_only else "action"

    @property
    def eligible_tools(self) -> tuple[str, ...]:
        return self.critical_tools or self.tool_names

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "domain": self.domain,
            "kind": self.kind,
            "user_message": self.user_message,
            "tool_names": list(self.tool_names),
            "critical_tools": list(self.eligible_tools),
            "max_steps": self.max_steps,
            "fault_classes": list(self.fault_classes),
            "follow_ups": list(self.follow_ups),
            "read_only": self.read_only,
            "notes": self.notes,
        }


@dataclass
class ToolCallRecord:
    step: int
    tool: str
    arguments: dict[str, Any]
    ok: bool
    faulted: bool
    fault_kind: str | None
    error_code: str | None
    observation: Any
    latency_ms: float = 0.0
    auto_retries: int = 0
    schema_valid: bool = True
    fault_applied: bool = False


@dataclass
class EpisodeResult:
    task_id: str
    trial: int
    success: bool
    checks: list[dict[str, Any]]
    calls: list[ToolCallRecord] = field(default_factory=list)
    messages: list[dict[str, Any]] = field(default_factory=list)
    steps: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    wall_ms: float = 0.0
    stop_reason: str = ""
    error: str | None = None
    final_state: dict[str, Any] = field(default_factory=dict)
    manifest: dict[str, Any] = field(default_factory=dict)
    score: float = 1.0
    scorer: str = ""
    scorer_detail: list[dict[str, Any]] = field(default_factory=list)
    context_truncations: int = 0
    tool_timeouts: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "trial": self.trial,
            "success": self.success,
            "checks": self.checks,
            "calls": [c.__dict__ for c in self.calls],
            "messages": self.messages,
            "steps": self.steps,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "wall_ms": self.wall_ms,
            "stop_reason": self.stop_reason,
            "error": self.error,
            "final_state": self.final_state,
            "manifest": self.manifest,
            "score": self.score,
            "scorer": self.scorer,
            "scorer_detail": self.scorer_detail,
            "context_truncations": self.context_truncations,
            "tool_timeouts": self.tool_timeouts,
        }
