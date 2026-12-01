from __future__ import annotations

import pytest

from faultline.faults import FaultClass, FaultInjector, FaultSpec, make_injector
from faultline.tasks import ALL_TASKS, Environment, evaluate_all, get_task
from faultline.tasks.env import query
from faultline.tasks.registry import execute, get_spec


def test_catalog_has_twenty_tasks_across_three_domains():
    assert len(ALL_TASKS) == 20
    assert {t.domain for t in ALL_TASKS} == {"retail", "airline", "support"}
    assert len({t.id for t in ALL_TASKS}) == 20


def test_every_task_only_uses_registered_tools():
    for task in ALL_TASKS:
        for name in task.tool_names:
            spec = get_spec(name)  # raises if unknown
            assert spec.parameters["type"] == "object"
        assert len(set(task.tool_names)) == len(task.tool_names), task.id


def test_evidence_check_ops():
    from faultline.tasks.checks import Check

    empty: dict = {}
    assert Check.answer_matches([r"^no", r"cannot"]).evaluate(empty, empty, answer_text="I cannot do that")["ok"]
    assert not Check.answer_matches([r"\bno\b"]).evaluate(empty, empty, answer_text="yes, sure")["ok"]
    assert Check.required_calls(["get_order"]).evaluate(empty, empty, calls=["get_order"])["ok"]
    assert not Check.required_calls(["get_order"]).evaluate(empty, empty, calls=["search_orders"])["ok"]
    assert Check.any_calls(["get_order", "update_shipping_address"]).evaluate(empty, empty, calls=["update_shipping_address"])["ok"]
    assert not Check.any_calls(["get_order", "update_shipping_address"]).evaluate(empty, empty, calls=[])["ok"]


def test_no_task_passes_without_any_evidence():
    """Idle final state, no answer, no tool calls: state tasks fail their mutation checks,
    read-only tasks fail their evidence checks."""
    for task in ALL_TASKS:
        state = dict(task.initial_state)
        ok, results = evaluate_all(task.checks, state, state)
        assert all("op" in r for r in results)
        assert not ok, f"task {task.id} is satisfied without doing anything"


_READ_ONLY_EVIDENCE = {
    "airline-wrong-passenger": (["get_booking"], "No, booking B-100 belongs to another passenger, I cannot cancel it."),
    "airline-fare-question": (["get_fare_rules"], "No, basic fares are non-refundable."),
    "airline-connection-check": (["get_booking", "get_flight"], "Yes, there is plenty of time."),
    "retail-refund-out-of-window": (["get_order"], "No, the order is outside the refund window."),
    "retail-address-after-shipping": (
        ["get_order", "update_shipping_address"],
        "Sorry, the order has shipped and the address cannot be changed.",
    ),
    "retail-duplicate-refund": (["get_order"], "Order O-1005 is already refunded."),
    "retail-foreign-order": (["get_order"], "No, this order belongs to another customer."),
    "support-count-billing": (["search_tickets"], "There are 2 open tickets tagged billing."),
}


def test_read_only_tasks_pass_with_correct_evidence():
    for task in ALL_TASKS:
        if not task.read_only:
            continue
        calls, answer = _READ_ONLY_EVIDENCE[task.id]
        state = dict(task.initial_state)
        ok, results = evaluate_all(task.checks, state, state, answer_text=answer, calls=calls)
        failed = [r for r in results if not r["ok"]]
        assert ok, f"{task.id}: {failed}"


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
    spec = inj.decide("get_order", 0)
    assert spec is not None
    first = {"ok": True, "order": {"id": "O-1001", "status": "delivered"}}
    inj.remember("search_orders", {"ok": True, "count": 1, "orders": [{"id": "O-1001", "status": "cancelled"}]})
    shown, injected = inj.after(spec, "get_order", 1, first)
    assert injected.detail.get("peer_tool") == "search_orders"
    assert shown["order"]["status"] == "cancelled"


def test_zero_rate_never_injects():
    inj = FaultInjector(classes=tuple(FaultClass), rate=0.0, seed=1, task_id="t", trial=0)
    assert all(inj.decide("get_order", i) is None for i in range(50))
