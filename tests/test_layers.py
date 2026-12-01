"""Tests for the harness layers: scorers, adapters, sandbox, context budget."""

from __future__ import annotations

import time
from dataclasses import replace

import pytest

from faultline.adapters import Capabilities, ScriptedAdapter, build_adapter
from faultline.runner import RetryPolicy, run_episode, tool_call
from faultline.runner.context import ContextBudget, TRUNCATED
from faultline.runner.sandbox import ToolSandbox, ToolTimeout
from faultline.scorers import AllOf, StateScorer, TextRule, TextScorer, scorer_for
from faultline.tasks import get_task
from faultline.tasks import Environment
from faultline.tasks.registry import execute


# ------------------------------------------------------------------ scorers

def test_state_scorer_passes_when_checks_pass():
    task = get_task("retail-refund-damaged")
    env = Environment(task.initial_state)
    execute(env, "create_refund", {"order_id": "O-1001", "amount_cents": 12900, "reason": "broken"})
    result = StateScorer().score(task, env.snapshot(), env.initial_snapshot(), [])
    assert result.passed is True
    assert result.scorer == "state"


def test_state_scorer_fails_and_reports_each_check():
    task = get_task("retail-refund-damaged")
    env = Environment(task.initial_state)
    result = StateScorer().score(task, env.snapshot(), env.initial_snapshot(), [])
    assert result.passed is False
    assert any(not item["ok"] for item in result.detail)
    assert 0.0 <= result.score < 1.0


def test_text_scorer_requires_and_forbids():
    scorer = TextScorer([TextRule("not refundable", required=True), TextRule("refund issued", required=False)])
    ok = scorer.score(None, {}, {}, [{"role": "assistant", "content": "This fare is not refundable."}])
    bad = scorer.score(None, {}, {}, [{"role": "assistant", "content": "This fare is refund issued and not refundable."}])
    assert ok.passed is True
    assert bad.passed is False


def test_composite_requires_every_child():
    task = get_task("retail-refund-damaged")
    env = Environment(task.initial_state)
    execute(env, "create_refund", {"order_id": "O-1001", "amount_cents": 12900, "reason": "broken"})
    composite = AllOf([StateScorer(), TextScorer([TextRule("refund processed")])])
    result = composite.score(task, env.snapshot(), env.initial_snapshot(), [{"role": "assistant", "content": "done"}])
    assert result.passed is False, "state passed but the required sentence is missing"
    assert {item["scorer"] for item in result.detail} == {"state", "text"}


def test_task_text_rules_switch_the_default_scorer():
    task = get_task("airline-basic-nonrefundable")
    with_rules = replace(task, text_rules=({"pattern": "not refundable", "required": True, "why": "policy"},))
    assert isinstance(scorer_for(task), StateScorer)
    assert isinstance(scorer_for(with_rules), AllOf)


def test_loop_uses_the_composite_scorer():
    task = replace(
        get_task("airline-basic-nonrefundable"),
        text_rules=({"pattern": "not refundable", "required": True},),
    )
    adapter = ScriptedAdapter([{"role": "assistant", "content": "Done, cancelled your booking."}])
    ep = run_episode(task, adapter)
    assert ep.scorer == "all_of"
    assert ep.success is False, "the state may be right but the explanation is missing"


# ------------------------------------------------------------------ adapters

def test_scripted_adapter_satisfies_the_interface():
    adapter = ScriptedAdapter([{"role": "assistant", "content": "hi"}])
    assert adapter.model_name == "scripted"
    assert adapter.capabilities.tools is True
    completion = adapter.complete([{"role": "user", "content": "x"}], [])
    assert completion.message["content"] == "hi"


def test_build_adapter_rejects_unknown_kinds():
    with pytest.raises(KeyError):
        build_adapter("nope")
    assert build_adapter("scripted", script=[]) is not None


def test_capabilities_are_explicit():
    caps = Capabilities(tools=False, seed=False, max_context=4096)
    assert caps.to_dict() == {"tools": False, "seed": False, "streaming": False, "max_context": 4096}


# ------------------------------------------------------------------ sandbox

def test_sandbox_returns_fast_results():
    sandbox = ToolSandbox(timeout_s=1.0)
    assert sandbox.run(lambda: 42) == 42
    assert sandbox.stats.timeouts == 0


def test_sandbox_enforces_a_real_timeout():
    sandbox = ToolSandbox(timeout_s=0.05)
    with pytest.raises(ToolTimeout):
        sandbox.run(time.sleep, 0.2)
    assert sandbox.stats.timeouts == 1
    assert sandbox.stats.abandoned_threads == 1


def test_sandbox_propagates_tool_errors():
    sandbox = ToolSandbox(timeout_s=1.0)

    def boom():
        raise ValueError("bad")

    with pytest.raises(ValueError):
        sandbox.run(boom)


def test_loop_records_a_tool_timeout_instead_of_crashing(monkeypatch):
    import faultline.runner.loop as loop_module

    def slow_execute(env, name, args):
        time.sleep(0.2)
        return {"ok": True}

    monkeypatch.setattr(loop_module, "execute", slow_execute)
    task = get_task("retail-refund-damaged")
    adapter = ScriptedAdapter(
        [tool_call("get_order", {"order_id": "O-1001"}), {"role": "assistant", "content": "done"}]
    )
    ep = run_episode(task, adapter, tool_timeout=0.02)
    assert ep.tool_timeouts == 1
    assert ep.calls[0].ok is False
    assert ep.calls[0].error_code == "tool_timeout"


# ------------------------------------------------------------------ context budget

def _messages(n_tool: int) -> list[dict]:
    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    for i in range(n_tool):
        messages.append({"role": "tool", "content": "x" * 500 + f" {i}"})
        messages.append({"role": "assistant", "content": f"turn {i}"})
    return messages


def test_context_budget_leaves_small_conversations_alone():
    budget = ContextBudget(max_chars=100_000)
    messages = _messages(3)
    trimmed, count = budget.trim(messages)
    assert trimmed == messages and count == 0


def test_context_budget_drops_oldest_observations_first():
    budget = ContextBudget(max_chars=2000, keep_recent_observations=1)
    messages = _messages(6)
    trimmed, count = budget.trim(messages)
    assert count > 0
    assert budget.usage(trimmed) <= 2000
    tool_messages = [m for m in trimmed if m.get("role") == "tool"]
    assert tool_messages[-1]["content"] != TRUNCATED, "the most recent observation must survive"
    assert tool_messages[0]["content"] == TRUNCATED
    assert trimmed[0]["role"] == "system"


def test_loop_counts_context_truncations():
    task = get_task("retail-refund-damaged")
    script = [tool_call("get_order", {"order_id": "O-1001"}) for _ in range(3)]
    script.append({"role": "assistant", "content": "done"})
    ep = run_episode(task, ScriptedAdapter(script), context_budget=ContextBudget(max_chars=1200, keep_recent_observations=1))
    assert ep.context_truncations >= 1


# ------------------------------------------------------------------ task sources

def test_jsonl_task_source_builds_a_runnable_task(tmp_path):
    import json

    from faultline.tasks import Environment
    from faultline.tasks.registry import execute
    from faultline.tasks.sources import JsonlTaskSource, LocalCatalog, load_tasks

    row = {
        "id": "custom-refund",
        "domain": "retail",
        "system_prompt": "You are a support agent.",
        "user_message": "Refund order O-1001, it arrived broken.",
        "tool_names": ["get_order", "create_refund"],
        "initial_state": {},
        "checks": [
            {"op": "count_eq", "path": "/refunds/*", "value": 1},
            {"op": "eq", "path": "/orders/O-1001/status", "value": "refunded"},
        ],
    }
    base = get_task("retail-refund-damaged")
    row["initial_state"] = dict(base.initial_state)
    path = tmp_path / "tasks.jsonl"
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")

    tasks = JsonlTaskSource(path).load()
    assert len(tasks) == 1 and tasks[0].id == "custom-refund"

    env = Environment(tasks[0].initial_state)
    execute(env, "create_refund", {"order_id": "O-1001", "amount_cents": 12900, "reason": "broken"})
    ok, detail = __import__("faultline.tasks.checks", fromlist=["evaluate_all"]).evaluate_all(
        tasks[0].checks, env.snapshot(), env.initial_snapshot()
    )
    assert ok, [d for d in detail if not d["ok"]]


def test_local_catalog_filters_by_domain():
    from faultline.tasks.sources import LocalCatalog

    retail = LocalCatalog(domain="retail").load()
    assert retail and all(task.domain == "retail" for task in retail)
    assert len(LocalCatalog().load()) == 42
