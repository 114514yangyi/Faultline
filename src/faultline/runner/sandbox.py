"""Tool execution sandbox.

The fault injector *simulates* a timeout by raising before execution. That tests the agent's
policy, not the harness's robustness. This module is the other half: it enforces a real wall-clock
limit on a tool call, so a tool that hangs cannot take the sweep down with it.

Limitation, stated rather than hidden: Python cannot kill a thread. A timed-out call is abandoned
and reported, but the underlying work keeps running until it finishes. Hard isolation needs a
subprocess per call (or a supervisor), which is the next step for untrusted tools.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable


class ToolTimeout(Exception):
    def __init__(self, seconds: float) -> None:
        super().__init__(f"tool call exceeded {seconds:.1f}s")
        self.seconds = seconds


@dataclass
class SandboxStats:
    calls: int = 0
    timeouts: int = 0
    abandoned_threads: int = 0
    total_wait_ms: float = 0.0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def record(self, wait_ms: float, timed_out: bool) -> None:
        with self._lock:
            self.calls += 1
            self.total_wait_ms += wait_ms
            if timed_out:
                self.timeouts += 1
                self.abandoned_threads += 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "calls": self.calls,
            "timeouts": self.timeouts,
            "abandoned_threads": self.abandoned_threads,
            "total_wait_ms": round(self.total_wait_ms, 1),
        }


class ToolSandbox:
    def __init__(self, timeout_s: float = 0.0) -> None:
        self.timeout_s = timeout_s
        self.stats = SandboxStats()

    def run(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        if self.timeout_s <= 0:
            return fn(*args, **kwargs)

        box: dict[str, Any] = {}

        def target() -> None:
            try:
                box["value"] = fn(*args, **kwargs)
            except BaseException as exc:  # noqa: BLE001 - re-raised in the caller
                box["error"] = exc

        started = time.perf_counter()
        thread = threading.Thread(target=target, daemon=True)
        thread.start()
        thread.join(self.timeout_s)
        wait_ms = (time.perf_counter() - started) * 1000.0

        if thread.is_alive():
            self.stats.record(wait_ms, timed_out=True)
            raise ToolTimeout(self.timeout_s)

        self.stats.record(wait_ms, timed_out=False)
        if "error" in box:
            raise box["error"]
        return box.get("value")
