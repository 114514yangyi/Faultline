"""Client wrappers for the things every real sweep needs: rate limiting.

Spacing requests is not optional against a hosted API, and it must sit *inside* the cache:
a cached response costs no request, so it should not consume the budget.

The clock and sleep are injectable so the behaviour can be tested without sleeping.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Callable

from .client import ChatClient, Completion


class RateLimiter:
    def __init__(
        self,
        per_second: float,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if per_second <= 0:
            raise ValueError("per_second must be positive")
        self.interval = 1.0 / per_second
        self._clock = clock
        self._sleep = sleep
        self._next_at = 0.0
        self._lock = threading.Lock()
        self.total_wait = 0.0

    def acquire(self) -> None:
        with self._lock:
            now = self._clock()
            wait = self._next_at - now
            self._next_at = max(now, self._next_at) + self.interval
        if wait > 0:
            self.total_wait += wait
            self._sleep(wait)


class RateLimitedClient:
    def __init__(self, inner: ChatClient, limiter: RateLimiter) -> None:
        self.inner = inner
        self.limiter = limiter
        self.model_name = getattr(inner, "model_name", "unknown")

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> Completion:
        self.limiter.acquire()
        return self.inner.complete(messages, tools)
