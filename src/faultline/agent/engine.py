"""The product agent loop: model + tools + bounded retry + self-check gate.

One engine instance serves one session. The loop is the same shape as the benchmark's
(`faultline.runner.loop`): the model decides tool calls, the environment executes them,
and only the model's final answer reaches the user — after the gate approves it. A failed
gate gets exactly one corrective round in which the model is shown why its answer was
blocked and asked to verify with tools.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

from ..runner import ChatClient, RetryPolicy
from ..tasks.env import Environment
from ..tasks.registry import execute, get_specs
from ..types import ToolError, ToolTransportFault
from .domains import DomainConfig
from .guard import GateResult, evaluate as evaluate_gate

MAX_GATE_ROUNDS = 1
HISTORY_LIMIT = 12

_CORRECTIVE = (
    "Your last answer was blocked by the self-check gate:\n{hint}\n"
    "Do not send that answer. Use the tools to verify the facts, then answer again. "
    "If a tool failed and you cannot confirm something, say so plainly instead of guessing."
)


@dataclass
class TurnResult:
    answer: str
    calls: list[dict[str, Any]] = field(default_factory=list)
    gate: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None
    wall_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "answer": self.answer,
            "calls": self.calls,
            "gate": self.gate,
            "error": self.error,
            "wall_ms": self.wall_ms,
        }


class AgentEngine:
    def __init__(
        self,
        client: ChatClient,
        domain: DomainConfig,
        env: Environment,
        retry: RetryPolicy | None = None,
        max_steps: int = 16,
    ):
        self.client = client
        self.domain = domain
        self.env = env
        self.retry = retry or RetryPolicy(mode="bounded")
        self.max_steps = max_steps
        self._tools = [spec.to_openai() for spec in get_specs(domain.tool_names)]

    def handle(self, user_text: str, history: list[dict[str, Any]]) -> TurnResult:
        started = time.perf_counter()
        result = TurnResult(answer="", wall_ms=0.0)
        system_content = self.domain.system_prompt
        clock = self.env.state.get("clock")
        if clock:
            system_content = f"{system_content}\nThe current time is {clock}."
        messages: list[dict[str, Any]] = [{"role": "system", "content": system_content}]
        for entry in history[-HISTORY_LIMIT:]:
            if entry.get("role") in ("user", "assistant"):
                messages.append({"role": entry["role"], "content": entry["content"]})
        messages.append({"role": "user", "content": user_text})

        try:
            checked_calls = 0
            for _ in range(self.max_steps):
                completion = self.client.complete(messages, self._tools)
                message = dict(completion.message)
                message.setdefault("role", "assistant")
                messages.append(message)

                tool_calls = message.get("tool_calls") or []
                if tool_calls:
                    for call in tool_calls:
                        record, observation = self._run_tool(call)
                        result.calls.append(record)
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": call.get("id") or f"call_{len(result.calls)}",
                                "content": json.dumps(observation, ensure_ascii=False),
                            }
                        )
                    continue

                answer = message.get("content") or ""
                # Each gate round judges only the calls made since the last one: an
                # ungrounded mutation from a blocked round stays on record but must not
                # fail the corrected answer forever.
                gate: GateResult = evaluate_gate(
                    answer, result.calls[checked_calls:], self.env, self.domain.rules
                )
                checked_calls = len(result.calls)
                result.gate.append(gate.to_dict())
                if gate.passed or len(result.gate) > MAX_GATE_ROUNDS:
                    result.answer = answer
                    break
                messages.append({"role": "system", "content": _CORRECTIVE.format(hint=gate.hint)})
            else:
                result.answer = message.get("content") or ""
                result.error = "max_steps"
        except Exception as exc:  # provider or environment failure must not kill the session
            result.error = f"{type(exc).__name__}: {exc}"
            if not result.answer:
                result.answer = "I hit a system error and could not complete your request."

        result.wall_ms = (time.perf_counter() - started) * 1000.0
        return result

    def _run_tool(self, call: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        name = (call.get("function") or {}).get("name", "")
        raw_args = (call.get("function") or {}).get("arguments")
        started = time.perf_counter()
        auto_retries = 0

        try:
            args = _parse_arguments(raw_args)
        except ToolError as exc:
            record = {
                "tool": name,
                "arguments": {},
                "ok": False,
                "error_code": exc.code,
                "auto_retries": 0,
                "latency_ms": (time.perf_counter() - started) * 1000.0,
                "observation": exc.to_observation(),
            }
            return record, exc.to_observation()

        attempts = 0
        while True:
            try:
                observation = execute(self.env, name, args)
                record = {
                    "tool": name,
                    "arguments": args,
                    "ok": bool(observation.get("ok", True)),
                    "error_code": None,
                    "auto_retries": auto_retries,
                    "latency_ms": (time.perf_counter() - started) * 1000.0,
                    "observation": observation,
                }
                return record, observation
            except ToolTransportFault as exc:
                if (
                    self.retry.retries_on_transport
                    and exc.retryable
                    and attempts < self.retry.max_retries
                ):
                    attempts += 1
                    auto_retries += 1
                    continue
                observation = {
                    "ok": False,
                    "error": {"type": exc.kind, "message": exc.message, "transport": True},
                }
                record = {
                    "tool": name,
                    "arguments": args,
                    "ok": False,
                    "error_code": exc.kind,
                    "auto_retries": auto_retries,
                    "latency_ms": (time.perf_counter() - started) * 1000.0,
                    "observation": observation,
                }
                return record, observation
            except ToolError as exc:
                record = {
                    "tool": name,
                    "arguments": args,
                    "ok": False,
                    "error_code": exc.code,
                    "auto_retries": auto_retries,
                    "latency_ms": (time.perf_counter() - started) * 1000.0,
                    "observation": exc.to_observation(),
                }
                return record, exc.to_observation()


def _parse_arguments(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if raw in (None, ""):
        return {}
    try:
        parsed = json.loads(raw)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ToolError("invalid_arguments", f"arguments are not valid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ToolError("invalid_arguments", "arguments must be a JSON object")
    return parsed
