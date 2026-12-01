from .base import Capabilities, ModelAdapter
from .hf import HFAdapter, parse_tool_calls
from .openai import OpenAIAdapter, ScriptedAdapter

KINDS = {"hf": HFAdapter, "openai": OpenAIAdapter, "scripted": ScriptedAdapter}


def build_adapter(kind: str, **kwargs):
    """Single entry point used by configs, so a run records which adapter produced it."""
    try:
        factory = KINDS[kind]
    except KeyError as exc:
        raise KeyError(f"unknown adapter {kind!r}; available: {sorted(KINDS)}") from exc
    return factory(**kwargs)


__all__ = ["Capabilities", "ModelAdapter", "HFAdapter", "OpenAIAdapter", "ScriptedAdapter", "build_adapter", "KINDS"]
