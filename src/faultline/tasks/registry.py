"""Tool registry and dispatcher.

Every tool is a plain function of (env, **args). Argument validation happens here, before
the implementation runs, for two reasons: an invalid call must never mutate state, and the
share of calls that fail validation is one of the reported metrics.
"""

from __future__ import annotations

import copy
from typing import Any, Callable

import jsonschema

from ..types import ToolError, ToolSpec
from .env import Environment

Impl = Callable[..., dict[str, Any]]

_REGISTRY: dict[str, tuple[ToolSpec, Impl]] = {}


def register(name: str, description: str, parameters: dict[str, Any]) -> Callable[[Impl], Impl]:
    def deco(fn: Impl) -> Impl:
        if name in _REGISTRY:
            raise RuntimeError(f"tool already registered: {name}")
        _REGISTRY[name] = (ToolSpec(name, description, parameters), fn)
        return fn

    return deco


def param(type_: str, description: str, enum: list[Any] | None = None) -> dict[str, Any]:
    p: dict[str, Any] = {"type": type_, "description": description}
    if enum is not None:
        p["enum"] = enum
    return p


def object_schema(properties: dict[str, Any], required: list[str] | None = None) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": required if required is not None else list(properties),
        "additionalProperties": False,
    }


def get_spec(name: str) -> ToolSpec:
    if name not in _REGISTRY:
        raise KeyError(f"unknown tool: {name}")
    return _REGISTRY[name][0]


def get_specs(names: tuple[str, ...] | list[str]) -> list[ToolSpec]:
    return [get_spec(n) for n in names]


def reset_registry() -> None:
    """Test helper: drop every registration."""
    _REGISTRY.clear()


def validate(name: str, args: dict[str, Any]) -> list[str]:
    spec = get_spec(name)
    validator = jsonschema.Draft202012Validator(dict(spec.parameters))
    return [
        f"{'/'.join(str(p) for p in err.absolute_path) or '<root>'}: {err.message}"
        for err in validator.iter_errors(args)
    ]


def execute(env: Environment, name: str, args: dict[str, Any]) -> dict[str, Any]:
    """Validate then run. Returns the observation; raises ToolError on domain refusal."""
    errors = validate(name, args)
    if errors:
        raise ToolError("invalid_arguments", "; ".join(errors))
    _, impl = _REGISTRY[name]
    result = impl(env, **copy.deepcopy(args))
    if not isinstance(result, dict):
        raise TypeError(f"tool {name} returned {type(result).__name__}, expected dict")
    return result
