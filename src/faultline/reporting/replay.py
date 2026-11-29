"""Trace rendering.

A failed score is not an explanation. This turns one episode into a readable narrative: which
calls were made, which of them were damaged, what the model was shown, and how the final state
differs from the expected one.
"""

from __future__ import annotations

import json
from typing import Any

from ..types import EpisodeResult

MAX_ARGS = 220
MAX_OBS = 220


def _short(value: Any, limit: int) -> str:
    text = json.dumps(value, ensure_ascii=False) if not isinstance(value, str) else value
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def state_diff(initial: dict[str, Any], final: dict[str, Any]) -> list[str]:
    lines: list[str] = []
    for key in sorted(final):
        if key == "clock":
            continue
        before, after = initial.get(key), final.get(key)
        if before == after:
            continue
        if isinstance(before, dict) and isinstance(after, dict):
            for sub in sorted(set(before) | set(after)):
                if before.get(sub) == after.get(sub):
                    continue
                b, a = before.get(sub), after.get(sub)
                if isinstance(b, dict) and isinstance(a, dict):
                    changed = {k: (b.get(k), a.get(k)) for k in set(b) | set(a) if b.get(k) != a.get(k)}
                    lines.append(f"- `{key}.{sub}`: {json.dumps(changed, ensure_ascii=False)}")
                else:
                    lines.append(f"- `{key}.{sub}`: {b!r} → {a!r}")
        else:
            lines.append(f"- `{key}`: {_short(before, 120)} → {_short(after, 120)}")
    return lines


def render_trace(episode: EpisodeResult, head: bool = True) -> str:
    model = episode.manifest.get("model", "unknown")
    condition = episode.manifest.get("condition", "clean")
    lines: list[str] = []
    if head:
        mark = "PASS" if episode.success else "FAIL"
        lines.append(f"### {episode.task_id} · trial {episode.trial} · {model} · {condition} → **{mark}**")
    lines.append("")
    lines.append(f"- stop reason: `{episode.stop_reason}` · assistant turns: "
                 f"{sum(1 for m in episode.messages if m.get('role') == 'assistant')}"
                 f" · tokens: {episode.prompt_tokens + episode.completion_tokens}"
                 f" · wall: {episode.wall_ms / 1000:.1f}s")
    if episode.error:
        lines.append(f"- error: `{episode.error}`")

    failed_checks = [c for c in episode.checks if not c["ok"]]
    if failed_checks:
        lines.append("")
        lines.append("**Failed checks**")
        lines.append("")
        lines.append("| check | path | expected | found |")
        lines.append("|---|---|---|---|")
        for check in failed_checks:
            lines.append(
                f"| {check['op']} | `{check['path']}` | `{_short(check['expected'], 60)}` "
                f"| `{_short(check['found'], 60)}` |"
            )

    if episode.calls:
        lines.append("")
        lines.append("**Tool calls**")
        lines.append("")
        lines.append("| # | tool | arguments | fault | ok | ms |")
        lines.append("|---:|---|---|---|---|---:|")
        for idx, call in enumerate(episode.calls):
            fault = f"`{call.fault_kind}`" if call.faulted else ""
            lines.append(
                f"| {idx} | `{call.tool}` | `{_short(call.arguments, MAX_ARGS)}` | {fault} "
                f"| {'yes' if call.ok else 'no'} | {call.latency_ms:.0f} |"
            )

    if episode.messages:
        tool_messages = [m for m in episode.messages if m.get("role") == "tool"]
        if tool_messages:
            lines.append("")
            lines.append("**What the model saw**")
            lines.append("")
            for idx, message in enumerate(tool_messages):
                lines.append(f"{idx}. `{_short(message.get('content', ''), MAX_OBS)}`")

    diff = state_diff(episode.manifest.get("initial_state", {}), episode.final_state)
    if diff:
        lines.append("")
        lines.append("**State changes**")
        lines.append("")
        lines.extend(diff)
    lines.append("")
    return "\n".join(lines)
