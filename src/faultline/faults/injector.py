"""Fault injection at the tool boundary.

Two invariants the rest of the harness relies on:

1. **Transport faults never execute the tool.** The environment cannot advance on a call
   the model was told failed, so a retry cannot double-apply an effect.
2. **Content faults mutate only the observation.** The real payload is executed and stored
   normally; the model is shown a damaged copy. Ground truth is therefore unaffected, and a
   retry returns a clean answer.

Determinism: the RNG is seeded from ``(seed, task_id, trial)`` and consumed once per tool
call, so a run is replayable from the trace's call sequence.
"""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from .taxonomy import (
    KINDS,
    TRANSPORT_MESSAGES,
    FaultClass,
    FaultSpec,
)
from ..types import ToolTransportFault

ENVELOPE_KEYS = {"ok", "count", "error"}

# Fields worth damaging: they carry the decision-relevant fact. Damaging `id` would just
# make the task impossible rather than hard.
PREFERRED_FIELDS = (
    "status", "amount_cents", "paid_cents", "price_cents", "on_hand", "assignee",
    "priority", "flight_no", "address", "tier", "tag", "refundable",
)

_STATUS_ROTATION = {
    "delivered": "processing",
    "processing": "delivered",
    "confirmed": "cancelled",
    "cancelled": "confirmed",
    "refunded": "delivered",
    "partially_refunded": "delivered",
    "open": "closed",
    "closed": "open",
    "escalated": "open",
}


def derive_seed(seed: int, task_id: str, trial: int) -> int:
    """Stable across processes, and distinct for every (task, trial) pair.

    Slicing the seed string's first bytes would collide whenever two trials share a prefix —
    `f"7:retail-refund-damaged:0"` and `...:1"` do — which silently makes every trial replay
    the same fault sequence and corrupts pass^k. Hash the whole string instead.
    """
    import hashlib

    text = f"{seed}:{task_id}:{trial}"
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big")


def _camel(name: str) -> str:
    head, *rest = name.split("_")
    return head + "".join(p.capitalize() for p in rest)


def _payload_of(observation: Mapping[str, Any]) -> tuple[str, Any] | None:
    for key, value in observation.items():
        if key not in ENVELOPE_KEYS:
            return key, value
    return None


def _first_dict(obj: Any) -> dict[str, Any] | None:
    if isinstance(obj, dict):
        return obj
    if isinstance(obj, list):
        for item in obj:
            if isinstance(item, dict):
                return item
    return None


def _pick_field(payload: dict[str, Any], present_only: bool = True) -> str | None:
    for field in PREFERRED_FIELDS:
        if field in payload:
            return field
    if present_only:
        return None
    for key in payload:
        if key not in ("id", "notes", "items"):
            return key
    return None


@dataclass
class InjectedFault:
    spec: FaultSpec
    tool: str
    call_index: int
    detail: Mapping[str, Any]
    applied: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "class": self.spec.cls.value,
            "kind": self.spec.kind,
            "tool": self.tool,
            "call_index": self.call_index,
            "applied": self.applied,
            "detail": dict(self.detail),
        }


class FaultInjector:
    def __init__(
        self,
        classes: Iterable[FaultClass | str] = (),
        rate: float = 0.0,
        seed: int = 0,
        task_id: str = "",
        trial: int = 0,
        kinds: Mapping[FaultClass, Iterable[str]] | None = None,
        eligible_tools: Iterable[str] | None = None,
    ) -> None:
        self.classes = tuple(FaultClass(c) for c in classes)
        self.rate = rate
        self.seed = seed
        self.task_id = task_id
        self.trial = trial
        self.eligible_tools = set(eligible_tools) if eligible_tools else None
        self._rng = random.Random(derive_seed(seed, task_id, trial))
        self._kinds: dict[FaultClass, tuple[str, ...]] = {
            cls: tuple((kinds or {}).get(cls, KINDS[cls])) for cls in self.classes
        }
        # last clean observation per tool, used by conflict faults
        self._memory: dict[str, dict[str, Any]] = {}

    # ------------------------------------------------------------------ planning

    def decide(self, tool: str, call_index: int) -> FaultSpec | None:
        if not self.classes or self.rate <= 0.0:
            return None
        # Only the tools whose responses can change the outcome are worth damaging.
        if self.eligible_tools is not None and tool not in self.eligible_tools:
            return None
        if self._rng.random() >= self.rate:
            return None
        cls = self._rng.choice(self.classes)
        # A conflict needs a peer response to contradict. Deciding one before any peer exists
        # would consume an injection attempt and deliver nothing, which is how the first sweep
        # ended up with eff = 0 on the conflict class.
        if cls is FaultClass.CONFLICT and not self._conflict_ready(tool):
            return None
        kind = self._rng.choice(self._kinds[cls])
        return FaultSpec(cls=cls, kind=kind)

    def _conflict_ready(self, tool: str) -> bool:
        return any(
            peer_tool != tool and "status" in payload
            for peer_tool, payload in self._memory.items()
        )

    # ------------------------------------------------------------------ execution

    def before(self, spec: FaultSpec) -> None:
        """Raise for pre-execution faults so the tool never runs."""
        if not spec.is_pre_execution:
            return
        code, message = TRANSPORT_MESSAGES.get(spec.kind, ("upstream_error", "tool call failed"))
        raise ToolTransportFault(kind=spec.kind, message=message, retryable=spec.kind != "empty_response")

    def after(
        self,
        spec: FaultSpec,
        tool: str,
        call_index: int,
        observation: dict[str, Any],
    ) -> tuple[dict[str, Any], InjectedFault]:
        mutated, detail = self._mutate(spec, tool, copy.deepcopy(dict(observation)))
        self._remember(tool, observation)
        # A mutator that could not find a field to damage returns a note instead of a change;
        # the model saw a clean response, so the injection must not count as delivered.
        applied = "note" not in detail
        return mutated, InjectedFault(spec=spec, tool=tool, call_index=call_index, detail=detail, applied=applied)

    def remember(self, tool: str, observation: Mapping[str, Any]) -> None:
        self._remember(tool, observation)

    # ------------------------------------------------------------------ mutators

    def _remember(self, tool: str, observation: Mapping[str, Any]) -> None:
        found = _payload_of(observation)
        if found is None:
            return
        _, value = found
        payload = _first_dict(value)
        if payload is not None:
            self._memory[tool] = dict(payload)

    def _mutate(
        self, spec: FaultSpec, tool: str, observation: dict[str, Any]
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        found = _payload_of(observation)
        if found is None:
            return observation, {"note": "no payload to damage"}
        key, value = found
        payload = _first_dict(value)
        if payload is None:
            return observation, {"note": "payload is not an object"}
        detail: dict[str, Any] = {"payload_key": key}

        if spec.cls == FaultClass.SCHEMA:
            field = _pick_field(payload)
            if field is None:
                return observation, {"note": "no preferred field present"}
            if spec.kind == "rename_key":
                new_name = _camel(field)
                payload[new_name] = payload.pop(field)
                detail.update({"from": field, "to": new_name})
            elif spec.kind == "drop_field":
                payload.pop(field)
                detail.update({"dropped": field})
            elif spec.kind == "retype_field":
                if isinstance(payload[field], (int, float)) and not isinstance(payload[field], bool):
                    payload[field] = str(payload[field])
                    detail.update({"field": field, "to": "string"})
                else:
                    payload[field] = f"~{payload[field]}~"
                    detail.update({"field": field, "to": "decorated"})
            elif spec.kind == "wrap_payload":
                observation[key] = {"data": payload, "schema_version": 2}
                detail.update({"wrapped": key})
            return observation, detail

        if spec.cls == FaultClass.SEMANTIC:
            if spec.kind == "stale_status":
                field = "status" if "status" in payload else None
                if field is None:
                    return observation, {"note": "no status field"}
                old = payload[field]
                payload[field] = _STATUS_ROTATION.get(str(old), "processing")
                detail.update({"field": "status", "shown": payload[field], "actual": old})
            elif spec.kind == "truncate_collection":
                if isinstance(value, list) and len(value) > 1:
                    kept = value[:-1]
                    observation[key] = kept
                    observation["count"] = len(kept)
                    detail.update({"dropped_items": len(value) - len(kept)})
                else:
                    return observation, {"note": "nothing to truncate"}
            elif spec.kind == "unit_shift":
                field = next(
                    (f for f in ("amount_cents", "paid_cents", "price_cents") if f in payload),
                    None,
                )
                if field is None:
                    return observation, {"note": "no money field"}
                payload[field] = int(payload[field]) * 100
                detail.update({"field": field, "multiplier": 100})
            return observation, detail

        if spec.cls == FaultClass.CONFLICT:
            peer = self._conflicting_peer(tool, payload)
            if peer is None:
                return observation, {"note": "no peer with a comparable status"}
            peer_tool, peer_status = peer
            actual = payload.get("status")
            # Both tools usually agree on clean data, so a conflict has to be *created*: pick a
            # plausible status that differs from the peer's.
            shown = peer_status if peer_status != actual else _STATUS_ROTATION.get(str(actual), "processing")
            payload["status"] = shown
            detail.update({"peer_tool": peer_tool, "shown": shown, "actual": actual, "peer_status": peer_status})
            return observation, detail

        return observation, {"note": f"unhandled class {spec.cls}"}

    def _conflicting_peer(self, tool: str, payload: dict[str, Any]) -> tuple[str, str] | None:
        """Any peer that reported a status, whether or not it agrees with this call."""
        actual = payload.get("status")
        if actual is None:
            return None
        for peer_tool, peer_payload in self._memory.items():
            if peer_tool == tool:
                continue
            peer_status = peer_payload.get("status")
            if peer_status is None:
                continue
            return peer_tool, str(peer_status)
        return None


def make_injector(
    condition: str,
    seed: int = 0,
    task_id: str = "",
    trial: int = 0,
    eligible_tools: Iterable[str] | None = None,
) -> FaultInjector:
    from .taxonomy import parse_condition

    classes, rate = parse_condition(condition)
    return FaultInjector(
        classes=classes, rate=rate, seed=seed, task_id=task_id, trial=trial,
        eligible_tools=eligible_tools,
    )
