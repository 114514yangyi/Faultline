from __future__ import annotations

import pytest

from faultline.faults import FaultClass, FaultInjector, FaultSpec, make_injector
from faultline.tasks import ALL_TASKS, Environment, evaluate_all, get_task
from faultline.tasks.env import query
from faultline.tasks.registry import execute, get_spec


def test_catalog_has_twenty_tasks_across_three_domains():
    assert len(ALL_TASKS) == 42
    assert {t.domain for t in ALL_TASKS} == {"retail", "airline", "support"}
    assert len({t.id for t in ALL_TASKS}) == 42


def test_every_task_only_uses_registered_tools():
    for task in ALL_TASKS:
        for name in task.tool_names:
            spec = get_spec(name)  # raises if unknown
            assert spec.parameters["type"] == "object"
        assert len(set(task.tool_names)) == len(task.tool_names), task.id


def test_every_task_offers_the_tools_its_outcome_depends_on():
    """A critical tool missing from the tool list makes the task impossible, not hard."""
    for task in ALL_TASKS:
        missing = [name for name in task.critical_tools if name not in task.tool_names]
        assert not missing, f"{task.id} depends on {missing} but does not offer them"


def test_checks_run_without_error_and_read_only_tasks_pass_when_idle():
    for task in ALL_TASKS:
        state = dict(task.initial_state)
        ok, results = evaluate_all(task.checks, state, state)
        assert all("op" in r for r in results)
        if task.read_only:
            assert ok, f"read-only task {task.id} should hold on the initial state"
        else:
            assert not ok, f"task {task.id} is satisfied without doing anything"


def test_actionable_tasks_are_reachable():
    """At least one tool call must move the state towards the checks."""
    task = get_task("retail-refund-damaged")
    env = Environment(task.initial_state)
    execute(env, "create_refund", {"order_id": "O-1001", "amount_cents": 12900, "reason": "damaged"})
    ok, results = evaluate_all(task.checks, env.snapshot(), env.initial_snapshot())
    assert ok, [r for r in results if not r["ok"]]


def test_wildcard_query_expands_collections():
    state = {"refunds": {"R-1": {"order_id": "O-1"}, "R-2": {"order_id": "O-2"}}}
    assert sorted(query(state, "refunds/*/order_id")) == ["O-1", "O-2"]
    assert query(state, "refunds/*/missing") == []


@pytest.mark.parametrize("condition", ["clean", "transport:1.0", "schema:1.0", "semantic:1.0", "mixed:1.0"])
def test_make_injector_parses_conditions(condition):
    inj = make_injector(condition, seed=1, task_id="t", trial=0)
    assert (inj.rate == 0.0) == (condition == "clean")


def test_injection_is_deterministic_for_a_seed():
    def sequence(seed: int, trial: int = 3) -> list[str | None]:
        inj = FaultInjector(classes=tuple(FaultClass), rate=0.5, seed=seed, task_id="retail-refund-damaged", trial=trial)
        return [None if (s := inj.decide("get_order", i)) is None else s.describe() for i in range(30)]

    assert sequence(7) == sequence(7)
    assert sequence(7) != sequence(8)


def test_different_trials_of_one_task_get_different_fault_sequences():
    """Regression: slicing the seed string's prefix made every trial replay the same faults."""
    def sequence(trial: int) -> list[str | None]:
        inj = FaultInjector(classes=tuple(FaultClass), rate=0.5, seed=7, task_id="retail-refund-damaged", trial=trial)
        return [None if (s := inj.decide("get_order", i)) is None else s.describe() for i in range(40)]

    assert sequence(0) != sequence(1)
    assert sequence(1) != sequence(2)


def test_transport_fault_raises_before_execution_and_leaves_state_alone():
    task = get_task("retail-refund-damaged")
    env = Environment(task.initial_state)
    before = env.snapshot()
    inj = FaultInjector(classes=(FaultClass.TRANSPORT,), rate=1.0, seed=0, task_id=task.id, trial=0)
    spec = inj.decide("create_refund", 0)
    assert spec is not None
    with pytest.raises(Exception) as excinfo:
        inj.before(spec)
    assert excinfo.value.kind in {"timeout", "rate_limit", "server_error", "empty_response"}
    assert env.snapshot() == before


def test_schema_fault_changes_the_observation_not_the_environment():
    task = get_task("retail-refund-damaged")
    env = Environment(task.initial_state)
    clean = execute(env, "get_order", {"order_id": "O-1001"})
    after_exec = env.snapshot()

    inj = FaultInjector(classes=(FaultClass.SCHEMA,), rate=1.0, seed=3, task_id=task.id, trial=0)
    spec = inj.decide("get_order", 0)
    assert spec is not None
    shown, injected = inj.after(spec, "get_order", 0, clean)

    assert env.snapshot() == after_exec, "content faults must not touch the environment"
    assert shown != clean, "the model must actually see something different"
    assert injected.detail


def test_semantic_stale_status_is_plausible_but_wrong():
    inj = FaultInjector(
        classes=(FaultClass.SEMANTIC,), rate=1.0, seed=0, task_id="t", trial=0,
        kinds={FaultClass.SEMANTIC: ("stale_status",)},
    )
    spec = inj.decide("get_order", 0)
    assert spec is not None
    clean = {"ok": True, "order": {"id": "O-1001", "status": "delivered"}}
    shown, injected = inj.after(spec, "get_order", 0, clean)
    assert shown["order"]["status"] != "delivered"
    assert clean["order"]["status"] == "delivered", "the caller's copy is not mutated in place"
    assert injected.detail["actual"] == "delivered"


def test_conflict_needs_a_peer_and_contradicts_it():
    inj = FaultInjector(classes=(FaultClass.CONFLICT,), rate=1.0, seed=0, task_id="t", trial=0)
    # No peer yet: the injector must not spend an attempt on a contradiction it cannot deliver.
    assert inj.decide("get_order", 0) is None

    inj.remember("search_orders", {"ok": True, "count": 1, "orders": [{"id": "O-1001", "status": "cancelled"}]})
    spec = inj.decide("get_order", 1)
    assert spec is not None
    first = {"ok": True, "order": {"id": "O-1001", "status": "delivered"}}
    shown, injected = inj.after(spec, "get_order", 1, first)
    assert injected.applied is True
    assert injected.detail.get("peer_tool") == "search_orders"
    assert shown["order"]["status"] == "cancelled"


def test_zero_rate_never_injects():
    inj = FaultInjector(classes=tuple(FaultClass), rate=0.0, seed=1, task_id="t", trial=0)
    assert all(inj.decide("get_order", i) is None for i in range(50))


def test_injection_only_targets_critical_tools():
    inj = FaultInjector(
        classes=(FaultClass.SCHEMA,), rate=1.0, seed=0, task_id="t", trial=0,
        eligible_tools=("get_order",),
    )
    assert inj.decide("get_order", 0) is not None
    assert inj.decide("get_customer", 1) is None


def test_unapplied_content_fault_is_marked_not_delivered():
    """A payload with no field worth damaging must not be reported as a delivered fault."""
    inj = FaultInjector(
        classes=(FaultClass.SCHEMA,), rate=1.0, seed=0, task_id="t", trial=0,
        kinds={FaultClass.SCHEMA: ("rename_key",)},
    )
    spec = inj.decide("get_thing", 0)
    assert spec is not None
    clean = {"ok": True, "thing": {"alpha": 1}}
    shown, injected = inj.after(spec, "get_thing", 0, clean)
    assert injected.applied is False
    assert shown == clean


def test_conflict_creates_a_disagreement_even_when_the_peer_agrees():
    inj = FaultInjector(classes=(FaultClass.CONFLICT,), rate=1.0, seed=0, task_id="t", trial=0)
    inj.remember("search_orders", {"ok": True, "count": 1, "orders": [{"id": "O-1", "status": "delivered"}]})
    spec = inj.decide("get_order", 1)
    assert spec is not None
    clean = {"ok": True, "order": {"id": "O-1", "status": "delivered"}}
    shown, injected = inj.after(spec, "get_order", 1, clean)
    assert injected.applied is True
    assert shown["order"]["status"] != "delivered"
