#!/usr/bin/env python
"""Rescore episodes on disk with the current check definitions.

Episodes store final_state, messages and the call trace, so the strictness of the scoring
can be changed after the fact and the very same model behaviour re-graded. This prints a
before/after comparison for a set of episode files:

    python experiments/rescore.py experiments/before_fix/*/episodes.jsonl

Run with the OLD check code on PYTHONPATH to grade old episodes under the old rules, or
with the NEW code to grade them under the new rules. Never run inside the repo while a
benchmark batch is in flight (the batch imports the same modules).
"""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

from faultline.reporting.export import load_episodes
from faultline.tasks import evaluate_all, get_task


def answer_of(episode) -> str:
    for message in reversed(episode.messages):
        if message.get("role") == "assistant" and isinstance(message.get("content"), str):
            return message["content"]
    return ""


def _evaluate(task, episode, initial):
    """Grade one episode. Falls back to the pre-evidence signature when the snapshot code
    (old checker) is on PYTHONPATH, so the same script re-grades under either rule set."""
    try:
        return evaluate_all(
            task.checks,
            episode.final_state,
            initial,
            answer_text=answer_of(episode),
            calls=[call.tool for call in episode.calls],
        )
    except TypeError:
        return evaluate_all(task.checks, episode.final_state, initial)


def rescore(path: Path) -> list[dict]:
    rows = []
    for episode in load_episodes(path):
        task = get_task(episode.task_id)
        initial = episode.manifest.get("initial_state") or dict(task.initial_state)
        ok, results = _evaluate(task, episode, initial)
        rows.append(
            {
                "episode": episode,
                "task_id": episode.task_id,
                "trial": episode.trial,
                "model": episode.manifest.get("model", "?"),
                "condition": episode.manifest.get("condition", "?"),
                "retry": episode.manifest.get("retry_mode", "none"),
                "before": bool(episode.success),
                "after": ok,
                "results": results,
            }
        )
    return rows


def main() -> int:
    paths = [Path(p) for p in sys.argv[1:]]
    if not paths:
        print(__doc__)
        return 2
    rows = [row for path in paths for row in rescore(path)]
    print(f"episodes loaded: {len(rows)} from {len(paths)} file(s)\n")

    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        groups[(row["model"], row["condition"], row["retry"])].append(row)

    print("| model | condition | retry | episodes | before | after | delta |")
    print("|---|---|---|---|---|---|---|")
    for (model, condition, retry), group in sorted(groups.items()):
        before = sum(r["before"] for r in group) / len(group)
        after = sum(r["after"] for r in group) / len(group)
        print(f"| {model} | {condition} | {retry} | {len(group)} | {before:.3f} | {after:.3f} | {after - before:+.3f} |")
    print()

    flips = [r for r in rows if r["before"] != r["after"]]
    print(f"episodes flipped: {len(flips)}")
    for row in sorted(flips, key=lambda r: (r["task_id"], r["model"], r["condition"], r["trial"])):
        direction = "PASS->FAIL" if row["before"] else "FAIL->PASS"
        failed = [r for r in row["results"] if not r["ok"]]
        print(f"- {row['task_id']} t{row['trial']} {row['model']}/{row['condition']}/{row['retry']} {direction}")
        for check in failed:
            print(f"    {check['op']} {check['path']}: {check['detail']} (why: {check['why']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
