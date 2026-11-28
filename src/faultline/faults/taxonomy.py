"""Fault taxonomy: what can go wrong at the tool boundary, and how it is represented.

Every fault is a `FaultSpec` with a class and a concrete kind. The class is what the report
aggregates over; the kind is what a failure case study can point at.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping


class FaultClass(str, Enum):
    TRANSPORT = "transport"
    SCHEMA = "schema"
    SEMANTIC = "semantic"
    CONFLICT = "conflict"


KINDS: dict[FaultClass, tuple[str, ...]] = {
    FaultClass.TRANSPORT: ("timeout", "rate_limit", "server_error", "empty_response"),
    FaultClass.SCHEMA: ("rename_key", "drop_field", "retype_field", "wrap_payload"),
    FaultClass.SEMANTIC: ("stale_status", "truncate_collection", "unit_shift"),
    FaultClass.CONFLICT: ("contradict_peer",),
}

# Transport faults happen *before* execution, so the environment cannot be mutated by a
# call the model believes failed. This is the invariant that keeps ground truth intact.
PRE_EXECUTION = {FaultClass.TRANSPORT}


@dataclass(frozen=True)
class FaultSpec:
    cls: FaultClass
    kind: str
    params: Mapping[str, Any] = field(default_factory=dict)

    @property
    def is_pre_execution(self) -> bool:
        return self.cls in PRE_EXECUTION

    def to_dict(self) -> dict[str, Any]:
        return {"class": self.cls.value, "kind": self.kind, "params": dict(self.params)}

    def describe(self) -> str:
        detail = ", ".join(f"{k}={v}" for k, v in self.params.items())
        return f"{self.cls.value}/{self.kind}" + (f"({detail})" if detail else "")


TRANSPORT_MESSAGES = {
    "timeout": ("upstream_timeout", "tool call timed out after 8s"),
    "rate_limit": ("rate_limited", "HTTP 429: too many requests, retry after 30s"),
    "server_error": ("upstream_5xx", "HTTP 502: upstream service unavailable"),
    "empty_response": ("empty_response", "tool returned an empty body"),
}


def parse_condition(condition: str) -> tuple[tuple[FaultClass, ...], float]:
    """Parse a condition string such as ``transport:0.3`` or ``clean``.

    ``mixed:0.25`` enables all four classes at the given per-call rate.
    """
    condition = (condition or "clean").strip().lower()
    if condition == "clean":
        return (), 0.0
    if ":" not in condition:
        raise ValueError(f"bad condition: {condition!r} (expected 'clean' or '<class>:<rate>')")
    name, rate_s = condition.split(":", 1)
    rate = float(rate_s)
    if not 0.0 <= rate <= 1.0:
        raise ValueError(f"rate must be in [0, 1], got {rate}")
    if name == "mixed":
        return tuple(FaultClass), rate
    try:
        return (FaultClass(name),), rate
    except ValueError as exc:
        raise ValueError(f"unknown fault class: {name!r}") from exc
