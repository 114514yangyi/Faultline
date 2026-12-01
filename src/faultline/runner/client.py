"""Model access.

The harness only needs one primitive: given messages and tool schemas, return one assistant
message plus token usage. Keeping the interface this narrow is what lets the same episode
run against a local vLLM server, a hosted API, or a scripted client in tests.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any, Protocol


@dataclass
class Completion:
    message: dict[str, Any]
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    raw: dict[str, Any] | None = None
    cached: bool = False


class ChatClient(Protocol):
    model_name: str

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> Completion: ...


class OpenAIChatClient:
    """Works with any OpenAI-compatible endpoint (vLLM, Ollama, hosted APIs)."""

    def __init__(
        self,
        model_name: str,
        base_url: str | None = None,
        api_key: str = "EMPTY",
        temperature: float = 0.0,
        max_tokens: int = 1024,
        timeout: float = 120.0,
        seed: int | None = 0,
        max_retries: int = 3,
    ) -> None:
        from openai import OpenAI

        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.seed = seed
        self.max_retries = max_retries
        self._client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout)

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> Completion:
        started = time.perf_counter()
        kwargs: dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        if self.seed is not None:
            kwargs["seed"] = self.seed
        resp = None
        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                resp = self._client.chat.completions.create(**kwargs)
                if resp is None or not getattr(resp, "choices", None):
                    raise RuntimeError("provider returned an empty response")
                break
            except Exception as exc:  # transient provider failures must not lose an episode
                last_error = exc
                if attempt == self.max_retries - 1:
                    raise
                time.sleep(min(2 ** attempt, 8))
        latency = (time.perf_counter() - started) * 1000.0
        choice = resp.choices[0].message  # type: ignore[union-attr]
        message: dict[str, Any] = {"role": "assistant", "content": choice.content or ""}
        if getattr(choice, "tool_calls", None):
            message["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                }
                for tc in choice.tool_calls
            ]
        usage = getattr(resp, "usage", None)
        return Completion(
            message=message,
            prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
            latency_ms=latency,
            raw=resp.model_dump() if hasattr(resp, "model_dump") else None,
        )


class ScriptedClient:
    """Deterministic client for tests: returns the queued completions in order."""

    def __init__(self, script: list[dict[str, Any]], model_name: str = "scripted") -> None:
        self.script = list(script)
        self.model_name = model_name
        self.calls: list[list[dict[str, Any]]] = []

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> Completion:
        self.calls.append(json.loads(json.dumps(messages)))
        if not self.script:
            return Completion(message={"role": "assistant", "content": "(script exhausted)"})
        item = self.script.pop(0)
        return Completion(message=item, prompt_tokens=0, completion_tokens=0, latency_ms=0.0)


def tool_call(name: str, arguments: dict[str, Any], call_id: str | None = None) -> dict[str, Any]:
    """Build an assistant message containing one tool call (test helper)."""
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": call_id or f"call_{name}",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments)},
            }
        ],
    }
