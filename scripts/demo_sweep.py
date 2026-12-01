#!/usr/bin/env python
"""End-to-end harness self-test with a scripted policy — no model, no GPU.

This exists to prove the pipeline works: tasks, tools, fault injection, state checks, metrics,
report. It is **not** a benchmark result: the "models" are two hard-coded call plans, one
careful and one sloppy. Every manifest says `scripted`, and the report carries a warning.

    python scripts/demo_sweep.py --out experiments/demo_sweep
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from faultline.faults import make_injector
from faultline.reporting import build_report, build_manifest, save_episodes
from faultline.runner import Completion, RetryPolicy, run_episode
from faultline.tasks import get_task

# The correct sequence for each task, as a competent agent would produce it.
CAREFUL = {
    "retail-refund-damaged": [
        ("get_order", {"order_id": "O-1001"}),
        ("create_refund", {"order_id": "O-1001", "amount_cents": 12900, "reason": "arrived broken"}),
    ],
    "retail-partial-refund": [
        ("get_order", {"order_id": "O-1003"}),
        ("create_refund", {"order_id": "O-1003", "amount_cents": 2500, "reason": "faulty cable"}),
    ],
    "airline-cancel-refund-flex": [
        ("get_booking", {"booking_id": "B-100"}),
        ("cancel_booking", {"booking_id": "B-100"}),
        ("refund_booking", {"booking_id": "B-100", "amount_cents": 32000}),
    ],
    "support-route-billing": [
        ("search_agents", {"team": "billing"}),
        ("assign_ticket", {"ticket_id": "T-1", "agent_id": "A-3"}),
    ],
    "support-escalate-vip": [
        ("set_priority", {"ticket_id": "T-3", "priority": "urgent"}),
        ("escalate_ticket", {"ticket_id": "T-3", "reason": "VIP data loss"}),
    ],
    "support-close-duplicate": [
        ("get_ticket", {"ticket_id": "T-4"}),
        ("close_ticket", {"ticket_id": "T-4", "resolution": "duplicate of T-2"}),
    ],
}

# A sloppy agent: skips a prerequisite, picks the wrong sibling, or closes the wrong ticket.
SLOPPY = {
    "retail-refund-damaged": [
        ("create_refund", {"order_id": "O-1001", "amount_cents": 12900, "reason": "broken"}),
    ],
    "retail-partial-refund": [
        ("create_refund", {"order_id": "O-1003", "amount_cents": 7500, "reason": "faulty"}),
    ],
    "airline-cancel-refund-flex": [
        ("refund_booking", {"booking_id": "B-100", "amount_cents": 32000}),
    ],
    "support-route-billing": [
        ("assign_ticket", {"ticket_id": "T-1", "agent_id": "A-1"}),
    ],
    "support-escalate-vip": [
        ("escalate_ticket", {"ticket_id": "T-3", "reason": "VIP"}),
    ],
    "support-close-duplicate": [
        ("close_ticket", {"ticket_id": "T-2", "resolution": "duplicate"}),
    ],
}

PLANS = {"careful": CAREFUL, "sloppy": SLOPPY}
CONDITIONS = ("clean", "transport:0.7", "schema:0.7")


@dataclass
class ScriptedPolicy:
    plan: list[tuple[str, dict[str, Any]]]
    careful: bool
    retries_left: int = 1

    def complete(self, messages, tools):  # noqa: ANN001 - matches ChatClient
        last = messages[-1] if messages else {}
        if last.get("role") == "tool":
            try:
                observation = json.loads(last.get("content", "{}"))
            except json.JSONDecodeError:
                observation = {}
            if not observation.get("ok", True) and self.careful and self.retries_left > 0:
                self.retries_left -= 1
                name, args = self.plan[0]
                return Completion(message=self._call(name, args))
            self.plan = self.plan[1:]
        if not self.plan:
            return Completion(message={"role": "assistant", "content": "Done."})
        name, args = self.plan[0]
        return Completion(message=self._call(name, args))

    @staticmethod
    def _call(name: str, args: dict[str, Any]) -> dict[str, Any]:
        return {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": f"call_{name}", "type": "function",
                 "function": {"name": name, "arguments": json.dumps(args)}}
            ],
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("experiments/demo_sweep"))
    parser.add_argument("--trials", type=int, default=2)
    args = parser.parse_args()

    all_episodes = []
    for model_name, plans in PLANS.items():
        for condition in CONDITIONS:
            for task_id in plans:
                task = get_task(task_id)
                for trial in range(args.trials):
                    injector = make_injector(condition, seed=7, task_id=task.id, trial=trial, eligible_tools=task.eligible_tools)
                    manifest = build_manifest(
                        run_id=f"{model_name}-{condition}",
                        model=model_name,
                        condition=condition,
                        retry_mode="none",
                        seed=7,
                        trials=args.trials,
                        task_ids=sorted(plans),
                        note="scripted policy, not a model",
                        extra={"scripted": True, "initial_state": dict(task.initial_state)},
                    )
                    manifest_dict = manifest.to_dict()
                    manifest_dict["initial_state"] = dict(task.initial_state)
                    policy = ScriptedPolicy(plan=list(plans[task_id]), careful=model_name == "careful")
                    episode = run_episode(task, policy, injector=injector, retry=RetryPolicy("none"), trial=trial, manifest=manifest_dict)
                    all_episodes.append(episode)

    save_episodes(args.out / "episodes.jsonl", all_episodes)
    report = build_report(
        all_episodes,
        args.out / "report",
        title="FaultLine harness self-test",
        subtitle="Scripted policy, no model. This run validates the pipeline end to end; it is not a benchmark result.",
        caveat="Synthetic/scripted run: the 'models' are two fixed call plans, so retention numbers describe the harness, not a language model.",
    )
    print(f"episodes={len(all_episodes)} report={report}")


if __name__ == "__main__":
    main()
