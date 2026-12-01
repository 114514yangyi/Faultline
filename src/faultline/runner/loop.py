"""The agent loop.

One episode = one task, one trial. Everything that could bias a comparison is handled here
and nowhere else: the same tool schemas, the same step budget, the same retry policy, the
same injection plan. A scorer downstream only reads the record.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any

from ..faults.injector import FaultInjector
from ..scorers import scorer_for
from .context import ContextBudget
from .sandbox import ToolSandbox, ToolTimeout
from ..tasks.env import Environment
from ..tasks.registry import execute, get_specs, validate
from ..types import (
    EpisodeResult,
    TaskSpec,
    ToolCallRecord,
    ToolError,
    ToolTransportFault,
)
from .client import ChatClient


@dataclass(frozen=True)
class RetryPolicy:
    """Wrapper-level retry, transparent to the model.

    `mode=none` surfaces every transport fault to the model; `bounded` retries a failed
    transport call up to `max_retries` times before reporting it. Comparing the two is how
    the harness attributes recovery to the wrapper rather than to the model.
    """

    mode: str = "none"
    max_retries: int = 2

    @property
    def retries_on_transport(self) -> bool:
        return self.mode == "bounded" and self.max_retries > 0


DEFAULT_SYSTEM = "You are a helpful assistant. Use the provided tools when they are needed."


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


def run_episode(
    task: TaskSpec,
    client: ChatClient,
    injector: FaultInjector | None = None,
    retry: RetryPolicy | None = None,
    max_steps: int | None = None,
    manifest: dict[str, Any] | None = None,
    trial: int = 0,
    scorer=None,
    tool_timeout: float = 0.0,
    context_budget: ContextBudget | None = None,
) -> EpisodeResult:
    retry = retry or RetryPolicy()
    injector = injector or FaultInjector()
    steps_limit = max_steps or task.max_steps

    env = Environment(dict(task.initial_state))
    tools = [spec.to_openai() for spec in get_specs(task.tool_names)]
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": task.system_prompt or DEFAULT_SYSTEM},
        {"role": "user", "content": task.user_message},
    ]
    follow_ups = list(task.follow_ups)
    sandbox = ToolSandbox(timeout_s=tool_timeout)
    truncations = 0
    timeouts = 0

    records: list[ToolCallRecord] = []
    prompt_tokens = 0
    completion_tokens = 0
    started = time.perf_counter()
    stop_reason = "max_steps"
    error: str | None = None
    call_index = 0

    for step in range(steps_limit):
        if context_budget is not None:
            messages, trimmed = context_budget.trim(messages)
            truncations += trimmed
        try:
            completion = client.complete(messages, tools)
        except Exception as exc:  # provider failure must not crash the sweep
            stop_reason = "client_error"
            error = f"{type(exc).__name__}: {exc}"
            break

        prompt_tokens += completion.prompt_tokens
        completion_tokens += completion.completion_tokens
        message = dict(completion.message)
        message.setdefault("role", "assistant")
        messages.append(message)

        tool_calls = message.get("tool_calls") or []
        if not tool_calls:
            # A scripted follow-up keeps the conversation alive for one more turn. It is what
            # lets a multi-turn task require the agent to ask before it can know enough.
            if follow_ups:
                messages.append({"role": "user", "content": follow_ups.pop(0)})
                continue
            stop_reason = "assistant_final"
            break

        for call in tool_calls:
            name = (call.get("function") or {}).get("name", "")
            call_id = call.get("id") or f"call_{call_index}"
            call_started = time.perf_counter()
            auto_retries = 0
            schema_valid = True
            faulted = False
            fault_applied = False
            fault_kind: str | None = None
            error_code: str | None = None

            try:
                args = _parse_arguments((call.get("function") or {}).get("arguments"))
            except ToolError as exc:
                args = {}
                observation = exc.to_observation()
                error_code = exc.code
                schema_valid = False
                _append_tool_message(messages, call_id, observation)
                records.append(
                    ToolCallRecord(
                        step=step, tool=name, arguments=args, ok=False, faulted=False,
                        fault_kind=None, error_code=error_code, observation=observation,
                        latency_ms=(time.perf_counter() - call_started) * 1000.0,
                        auto_retries=0, schema_valid=False,
                    )
                )
                call_index += 1
                continue

            spec = None
            attempts = 0
            while True:
                # Each attempt re-decides: a transient fault may clear on retry, a
                # persistent one will not. This is what makes a retry policy measurable.
                spec = injector.decide(name, call_index)
                try:
                    if spec is not None and spec.is_pre_execution:
                        injector.before(spec)
                    try:
                        observation = sandbox.run(execute, env, name, args)
                    except ToolTimeout as exc:
                        timeouts += 1
                        observation = {"ok": False, "error": {"type": "tool_timeout", "message": str(exc)}}
                        error_code = "tool_timeout"
                        schema_valid = True
                        break
                    # Remember every clean observation, not only faulted ones: a conflict fault
                    # needs a peer to contradict, and it can only exist if ordinary calls build
                    # that memory.
                    injector.remember(name, observation)
                    schema_valid = not validate(name, args)
                    break
                except ToolTransportFault as exc:
                    faulted = True
                    fault_applied = True
                    fault_kind = exc.kind
                    error_code = exc.kind
                    if retry.retries_on_transport and exc.retryable and attempts < retry.max_retries:
                        attempts += 1
                        auto_retries += 1
                        continue
                    observation = {
                        "ok": False,
                        "error": {"type": exc.kind, "message": exc.message, "transport": True},
                    }
                    break
                except ToolError as exc:
                    observation = exc.to_observation()
                    error_code = exc.code
                    break

            if spec is not None and not spec.is_pre_execution and observation.get("ok"):
                injector.remember(name, observation)
                observation, injected = injector.after(spec, name, call_index, observation)
                faulted = True
                fault_applied = injected.applied
                fault_kind = injected.spec.kind
            elif spec is not None and spec.is_pre_execution and not faulted:
                faulted = True
                fault_applied = True
                fault_kind = spec.kind

            _append_tool_message(messages, call_id, observation)
            records.append(
                ToolCallRecord(
                    step=step,
                    tool=name,
                    arguments=args,
                    ok=bool(observation.get("ok")),
                    faulted=faulted,
                    fault_kind=fault_kind,
                    error_code=error_code,
                    observation=observation,
                    latency_ms=(time.perf_counter() - call_started) * 1000.0,
                    auto_retries=auto_retries,
                    schema_valid=schema_valid,
                    fault_applied=fault_applied,
                )
            )
            call_index += 1

    judge = scorer if scorer is not None else scorer_for(task)
    result = judge.score(task, env.snapshot(), env.initial_snapshot(), messages)

    return EpisodeResult(
        task_id=task.id,
        trial=trial,
        success=result.passed,
        checks=result.detail,
        calls=records,
        messages=messages,
        steps=sum(1 for _ in messages),
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        wall_ms=(time.perf_counter() - started) * 1000.0,
        stop_reason=stop_reason,
        error=error,
        final_state=env.snapshot(),
        manifest=manifest or {},
        score=result.score,
        scorer=result.scorer,
        scorer_detail=result.detail,
        context_truncations=truncations,
        tool_timeouts=timeouts,
    )


def _append_tool_message(messages: list[dict[str, Any]], call_id: str, observation: dict[str, Any]) -> None:
    messages.append(
        {
            "role": "tool",
            "tool_call_id": call_id,
            "content": json.dumps(observation, ensure_ascii=False),
        }
    )
