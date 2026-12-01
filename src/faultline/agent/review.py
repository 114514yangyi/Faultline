"""Online evaluation: grade production sessions with the current rule set.

Sessions store the full transcript (messages, tool calls, gate results) and the final
environment state, so the gate can be re-run offline with the rules as they are *now*.
This is the eval-in-the-loop loop: the product agent takes its own exam on its own
production conversations, rule changes show up as verdict flips, and every session
exports to the benchmark's episode format for grading with the full FaultLine tooling.

    python -m faultline.agent.review --db agent.db --out experiments/agent_review

Scheduling is left to the OS (cron, Windows Task Scheduler); the command is a single
self-contained run.

One documented difference from live gating: the offline re-grade checks the whole
transcript at once, while live gating checks each answer against the calls made since the
previous gate round. The stored gate results are the exact live record; the re-grade
answers "under today's rules, would this transcript pass?"
"""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
from typing import Any, Sequence

from ..reporting.export import save_episodes
from ..tasks.env import Environment
from ..types import EpisodeResult, ToolCallRecord
from .domains import get_domain
from .guard import GateResult, RuleSpec, evaluate as evaluate_gate
from .store import Store


def episode_from_session(
    store: Store,
    session: dict[str, Any],
    messages: list[dict[str, Any]] | None = None,
    model_name: str | None = None,
) -> EpisodeResult:
    """One session, in the benchmark's episode format. Gradeable with FaultLine offline."""
    if messages is None:
        messages = store.get_messages(session["id"])
    calls: list[ToolCallRecord] = []
    step = 0
    for message in messages:
        if message["role"] == "assistant":
            for record in message["tool_calls"] or []:
                calls.append(
                    ToolCallRecord(
                        step=step,
                        tool=record["tool"],
                        arguments=record.get("arguments", {}),
                        ok=record.get("ok", False),
                        faulted=False,
                        fault_kind=None,
                        error_code=record.get("error_code"),
                        observation=record.get("observation"),
                        latency_ms=record.get("latency_ms", 0.0),
                        auto_retries=record.get("auto_retries", 0),
                        schema_valid=True,
                    )
                )
        step += 1
    gates = [g for message in messages if message.get("gate") for g in message["gate"]]
    gate_passed = bool(gates) and gates[-1].get("passed", False)
    domain = get_domain(session["domain"])
    return EpisodeResult(
        task_id=f"agent-{session['domain']}",
        trial=0,
        success=gate_passed,
        checks=gates[-1].get("results", []) if gates else [],
        calls=calls,
        messages=[
            {"role": m["role"], "content": m["content"]}
            for m in messages
            if m["role"] in ("user", "assistant")
        ],
        steps=len(messages),
        stop_reason="",
        error=None,
        final_state=session["env_state"],
        manifest={
            "model": model_name or "agent",
            "condition": "production",
            "retry_mode": "bounded",
            "session_id": session["id"],
            "initial_state": domain.build_state(),
        },
    )


def answer_of(episode: EpisodeResult) -> str:
    for message in reversed(episode.messages):
        if message.get("role") == "assistant" and isinstance(message.get("content"), str):
            return message["content"]
    return ""


def regrade(episode: EpisodeResult, rules: Sequence[RuleSpec] | None = None) -> GateResult:
    """Re-run the gate on a stored episode with the current (or an override) rule set."""
    domain_id = episode.task_id.removeprefix("agent-")
    table = rules if rules is not None else get_domain(domain_id).rules
    calls = [
        {"tool": c.tool, "arguments": c.arguments, "observation": c.observation}
        for c in episode.calls
    ]
    env = Environment(episode.final_state)
    return evaluate_gate(answer_of(episode), calls, env, table)


def review(
    store: Store,
    out_dir: Path | None = None,
    rules: dict[str, Sequence[RuleSpec]] | None = None,
    user_id: int | None = None,
) -> dict[str, Any]:
    """Grade every session and return the summary; write report files when out_dir given."""
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

    episodes: list[EpisodeResult] = []
    rows: list[dict[str, Any]] = []
    op_failures: dict[str, int] = {}
    op_total: dict[str, int] = {}

    for session in store.list_all_sessions(user_id):
        episode = episode_from_session(store, session)
        episodes.append(episode)
        gate = regrade(episode, rules.get(session["domain"]) if rules else None)
        failed_ops = sorted({r["op"] for r in gate.results if not r["ok"]})
        for result in gate.results:
            op_total[result["op"]] = op_total.get(result["op"], 0) + 1
            if not result["ok"]:
                op_failures[result["op"]] = op_failures.get(result["op"], 0) + 1
        rows.append(
            {
                "session_id": session["id"],
                "user": session.get("user_name", "?"),
                "domain": session["domain"],
                "steps": episode.steps,
                "calls": len(episode.calls),
                "live_passed": bool(episode.success),
                "regraded_passed": gate.passed,
                "flipped": bool(episode.success) != gate.passed,
                "failed_ops": ",".join(failed_ops),
            }
        )

    if out_dir is not None:
        save_episodes(out_dir / "episodes.jsonl", episodes)
        with (out_dir / "review.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()) if rows else [])
            writer.writeheader()
            writer.writerows(rows)
        (out_dir / "REVIEW.md").write_text(_markdown(rows, op_total, op_failures), encoding="utf-8")

    return {
        "sessions": len(rows),
        "regraded_pass_rate": (sum(r["regraded_passed"] for r in rows) / len(rows)) if rows else 0.0,
        "flips": [r for r in rows if r["flipped"]],
        "rule_failures": op_failures,
        "out_dir": str(out_dir) if out_dir is not None else None,
    }


def _markdown(rows: list[dict[str, Any]], op_total: dict[str, int], op_failures: dict[str, int]) -> str:
    lines = [
        "# Agent review — production sessions graded with the current rules",
        "",
        f"Sessions: {len(rows)}. Regraded pass rate: "
        f"{sum(r['regraded_passed'] for r in rows) / len(rows):.3f}."
        if rows else "# Agent review — no sessions yet.",
        "",
        "A flip means the verdict changed between the live gate and today's rules.",
        "",
        "| session | user | domain | steps | calls | live | regraded | failed ops |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['session_id']} | {row['user']} | {row['domain']} | {row['steps']} | "
            f"{row['calls']} | {'pass' if row['live_passed'] else 'FAIL'} | "
            f"{'pass' if row['regraded_passed'] else 'FAIL'} | {row['failed_ops'] or '—'} |"
        )
    lines += ["", "## Rule-level pass rates", "", "| rule | checks | failed | pass rate |", "|---|---|---|---|"]
    for op in sorted(op_total):
        total = op_total[op]
        failed = op_failures.get(op, 0)
        lines.append(f"| {op} | {total} | {failed} | {(total - failed) / total:.3f} |")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--db", default=os.environ.get("FAULTLINE_DB", "agent.db"))
    parser.add_argument("--out", default="experiments/agent_review")
    parser.add_argument("--user-id", type=int, default=None, help="restrict to one user")
    args = parser.parse_args()

    store = Store(Path(args.db))
    try:
        summary = review(store, Path(args.out), user_id=args.user_id)
    finally:
        store.close()

    print(f"sessions: {summary['sessions']}")
    print(f"regraded pass rate: {summary['regraded_pass_rate']:.3f}")
    print(f"flips: {len(summary['flips'])}")
    for row in summary["flips"]:
        direction = "PASS->FAIL" if row["live_passed"] else "FAIL->PASS"
        print(f"- {row['session_id']} {row['domain']} {direction} ({row['failed_ops']})")
    print(f"report: {summary['out_dir']}/REVIEW.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
