"""Response cache.

Keyed by the exact request: model, messages, tool schemas, temperature and max tokens. The
point is that re-running a sweep — after a crash, after adding a condition, after touching the
scorer — costs nothing for the episodes that were already generated, and returns byte-identical
output, so a diff in results is a diff in the code rather than in the model's mood.

Cache hits report zero latency. Their token counts are still recorded, because cost accounting
must not silently drop the price of a cached call.
"""

from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path
from typing import Any

from .client import ChatClient, Completion


class ResponseCache:
    def __init__(self, root: Path | str | None) -> None:
        self.root = Path(root) if root else None
        if self.root is not None:
            self.root.mkdir(parents=True, exist_ok=True)
        self.hits = 0
        self.misses = 0
        self._lock = threading.Lock()

    @staticmethod
    def key(
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        temperature: float,
        max_tokens: int,
    ) -> str:
        payload = json.dumps(
            {
                "model": model,
                "messages": messages,
                "tools": tools,
                "temperature": temperature,
                "max_tokens": max_tokens,
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _path(self, key: str) -> Path:
        assert self.root is not None
        return self.root / key[:2] / f"{key}.json"

    def get(self, key: str) -> Completion | None:
        if self.root is None:
            return None
        path = self._path(key)
        if not path.exists():
            with self._lock:
                self.misses += 1
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        with self._lock:
            self.hits += 1
        return Completion(
            message=data["message"],
            prompt_tokens=data.get("prompt_tokens", 0),
            completion_tokens=data.get("completion_tokens", 0),
            latency_ms=0.0,
            cached=True,
        )

    def put(self, key: str, completion: Completion) -> None:
        if self.root is None:
            return
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "message": completion.message,
                    "prompt_tokens": completion.prompt_tokens,
                    "completion_tokens": completion.completion_tokens,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    def stats(self) -> dict[str, int]:
        return {"hits": self.hits, "misses": self.misses}


class CachedClient:
    """Wrap a client so identical requests are served from disk."""

    def __init__(
        self,
        inner: ChatClient,
        cache: ResponseCache,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> None:
        self.inner = inner
        self.cache = cache
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.model_name = getattr(inner, "model_name", "unknown")

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> Completion:
        key = ResponseCache.key(self.model_name, messages, tools, self.temperature, self.max_tokens)
        hit = self.cache.get(key)
        if hit is not None:
            return hit
        completion = self.inner.complete(messages, tools)
        self.cache.put(key, completion)
        return completion
