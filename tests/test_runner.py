from __future__ import annotations

import pytest

from faultline.faults import FaultClass, FaultInjector
from faultline.runner import RetryPolicy, ScriptedClient, run_episode, tool_call
from faultline.runner.scoring import episode_metrics, summarize
from faultline.tasks import get_task


def _final(content: str = "done") -> dict:
    return {"role": "assistant", "content": content}


def test_episode_succeeds_when_the_tool_actually_changes_state():
    task = get_task("retail-refund-damaged")
    client = ScriptedClient(
        [
            tool_call("get_order", {"order_id": "O-1001"}),
            tool_call("create_refund", {"order_id": "O-1001", "amount_cents": 12900, "reason": "damaged"}),
            _final("refunded"),
        ]
    )
    ep = run_episode(task, client)
    assert ep.success, [c for c in ep.checks if not c["ok"]]
    assert ep.stop_reason == "assistant_final"
    assert len(ep.calls) == 2
    assert all(c.ok for c in ep.calls)


def test_narration_without_action_fails_the_check():
    task = get_task("retail-refund-damaged")
    client = ScriptedClient([_final("I have refunded your order, you will see the money soon.")])
    ep = run_episode(task, client)
    assert not ep.success
    assert ep.calls == []


def test_invalid_arguments_are_rejected_before_mutating_state():
    task = get_task("retail-refund-damaged")
    client = ScriptedClient(
        [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "create_refund", "arguments": "{not json"},
                    }
                ],
            },
            _final(),
        ]
    )
    ep = run_episode(task, client)
    assert not ep.success
    assert ep.calls[0].error_code == "invalid_arguments"
    assert ep.calls[0].schema_valid is False
    assert ep.final_state["refunds"] == {}


def test_transport_fault_is_surfaced_to_the_model_when_retries_are_off():
    task = get_task("retail-refund-damaged")
    injector = FaultInjector(classes=(FaultClass.TRANSPORT,), rate=1.0, seed=0, task_id=task.id, trial=0)
    client = ScriptedClient([tool_call("get_order", {"order_id": "O-1001"}), _final()])
    ep = run_episode(task, client, injector=injector, retry=RetryPolicy(mode="none"))
    assert ep.calls[0].faulted
    assert ep.calls[0].auto_retries == 0
    assert ep.final_state == task.initial_state


def test_bounded_retry_recovers_without_the_model_knowing():
    task = get_task("retail-refund-damaged")

    class TransientInjector(FaultInjector):
        """Faults the first attempt only, like a real timeout."""

        def __init__(self, spec):
            super().__init__(classes=(FaultClass.TRANSPORT,), rate=1.0, seed=1, task_id=task.id, trial=0)
            self._spec = spec
            self._fired = False

        def decide(self, tool, call_index):
            if not self._fired:
                self._fired = True
                return self._spec
            return None

    from faultline.faults import FaultSpec
    injector = TransientInjector(FaultSpec(FaultClass.TRANSPORT, "timeout"))
    client = ScriptedClient(
        [
            tool_call("create_refund", {"order_id": "O-1001", "amount_cents": 12900, "reason": "damaged"}),
            _final(),
        ]
    )
    ep = run_episode(task, client, injector=injector, retry=RetryPolicy(mode="bounded", max_retries=3))
    assert ep.calls[0].auto_retries == 1
    assert ep.success, "wrapper retries should absorb a transient fault"


def test_step_budget_is_enforced():
    task = get_task("retail-refund-damaged")
    script = [tool_call("get_order", {"order_id": "O-1001"}) for _ in range(20)]
    ep = run_episode(task, ScriptedClient(script), max_steps=3)
    assert ep.stop_reason == "max_steps"
    assert len(ep.calls) == 3


def test_metrics_separate_faults_from_success():
    task = get_task("retail-refund-damaged")
    injector = FaultInjector(classes=(FaultClass.TRANSPORT,), rate=1.0, seed=0, task_id=task.id, trial=0)
    client = ScriptedClient(
        [
            tool_call("get_order", {"order_id": "O-1001"}),
            tool_call("get_order", {"order_id": "O-1001"}),
            _final(),
        ]
    )
    ep = run_episode(task, client, injector=injector)
    row = episode_metrics(ep)
    assert row["faulted_calls"] >= 1
    assert row["success"] == 0
    assert row["redundant_calls"] >= 1
    summary = summarize([ep])
    assert summary["n_episodes"] == 1


@pytest.mark.parametrize("policy", [RetryPolicy(mode="none"), RetryPolicy(mode="bounded", max_retries=2)])
def test_clean_runs_are_identical_regardless_of_retry_policy(policy):
    task = get_task("airline-cancel-refund-flex")
    script = [
        tool_call("cancel_booking", {"booking_id": "B-100"}),
        tool_call("refund_booking", {"booking_id": "B-100", "amount_cents": 32000}),
        _final(),
    ]
    ep = run_episode(task, ScriptedClient(script), retry=policy)
    assert ep.success


def test_follow_up_turn_arrives_and_the_agent_can_then_act():
    task = get_task("retail-multiturn-which-item")
    client = ScriptedClient(
        [
            {"role": "assistant", "content": "Which item broke, the mug or the cable?"},
            tool_call("get_order", {"order_id": "O-1003"}),
            tool_call("create_refund", {"order_id": "O-1003", "amount_cents": 2500, "reason": "cable"}),
            {"role": "assistant", "content": "Refunded the cable."},
        ]
    )
    ep = run_episode(task, client)
    assert ep.success, [c for c in ep.checks if not c["ok"]]
    assert any(m.get("role") == "user" and "usb cable" in m.get("content", "") for m in ep.messages)
    assert any("usb cable" in str(m) for m in client.calls[-1]), "the follow-up must reach the model"


def test_tasks_without_follow_ups_end_on_the_first_final_answer():
    task = get_task("retail-refund-damaged")
    client = ScriptedClient([{"role": "assistant", "content": "No."}])
    ep = run_episode(task, client)
    assert ep.stop_reason == "assistant_final"
    assert not ep.success
