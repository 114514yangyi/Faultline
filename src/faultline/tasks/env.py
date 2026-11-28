"""Environment: a JSON state dict mutated only by successful tool executions.

The design constraint that matters: a fault can change what the model *sees*, never
what the environment *is*. Every injected fault is applied to the observation after a
real execution (or before it, for transport faults, in which case nothing runs). This
keeps the ground truth intact and makes state-based scoring meaningful.
"""

from __future__ import annotations

import copy
from typing import Any

_MISSING = object()


class Environment:
    def __init__(self, state: dict[str, Any]) -> None:
        self._state = copy.deepcopy(state)
        self._initial = copy.deepcopy(state)

    @property
    def state(self) -> dict[str, Any]:
        return self._state

    def snapshot(self) -> dict[str, Any]:
        return copy.deepcopy(self._state)

    def initial_snapshot(self) -> dict[str, Any]:
        return copy.deepcopy(self._initial)

    def reset(self) -> None:
        self._state = copy.deepcopy(self._initial)

    def touched(self) -> bool:
        """True when anything other than the virtual clock changed."""
        a = self._state
        b = self._initial
        for key in a:
            if key == "clock":
                continue
            if a[key] != b.get(key, _MISSING):
                return True
        return False


def query(state: Any, path: str) -> list[Any]:
    """Resolve a dotted path, expanding `*` over lists and dict values.

    Returns every match; an absent path yields an empty list rather than raising, so a
    check can express "this must not exist" naturally.
    """
    parts = [p for p in path.strip("/").split("/") if p]
    frontier: list[Any] = [state]
    for part in parts:
        nxt: list[Any] = []
        for node in frontier:
            if part == "*":
                if isinstance(node, list):
                    nxt.extend(node)
                elif isinstance(node, dict):
                    nxt.extend(node.values())
            elif isinstance(node, dict):
                if part in node:
                    nxt.append(node[part])
            elif isinstance(node, list):
                try:
                    idx = int(part)
                except ValueError:
                    continue
                if -len(node) <= idx < len(node):
                    nxt.append(node[idx])
        frontier = nxt
        if not frontier:
            return []
    return frontier
