"""OpenAI-compatible adapter and the test adapter."""

from __future__ import annotations

from typing import Any, Sequence

from .base import Capabilities
from ..runner.client import Completion, OpenAIChatClient, ScriptedClient


class OpenAIAdapter:
    name = "openai"

    def __init__(
        self,
        model_name: str,
        base_url: str | None = None,
        api_key: str = "EMPTY",
        temperature: float = 0.0,
        max_tokens: int = 1024,
        seed: int | None = 0,
        supports_seed: bool = True,
    ) -> None:
        self.capabilities = Capabilities(tools=True, seed=supports_seed, max_context=32768)
        self._client = OpenAIChatClient(
            model_name=model_name,
            base_url=base_url,
            api_key=api_key,
            temperature=temperature,
            max_tokens=max_tokens,
            seed=seed if supports_seed else None,
        )
        self.model_name = model_name

    def complete(self, messages: Sequence[dict[str, Any]], tools: Sequence[dict[str, Any]]) -> Completion:
        return self._client.complete(list(messages), list(tools))


class ScriptedAdapter:
    """Deterministic adapter for tests: returns queued completions in order."""

    name = "scripted"
    capabilities = Capabilities(tools=True, seed=False, max_context=8192)

    def __init__(self, script: Sequence[dict[str, Any]], model_name: str = "scripted") -> None:
        self._client = ScriptedClient(list(script), model_name=model_name)
        self.model_name = model_name
        self.calls = self._client.calls

    def complete(self, messages: Sequence[dict[str, Any]], tools: Sequence[dict[str, Any]]) -> Completion:
        return self._client.complete(list(messages), list(tools))
