"""Episode persistence.

Episodes are written as JSONL, one per line, because a sweep that dies at episode 700 should
leave 700 usable records rather than an unreadable half-written array.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from ..types import EpisodeResult, ToolCallRecord


def episode_to_dict(ep: EpisodeResult) -> dict:
    return ep.to_dict()


def episode_from_dict(data: dict) -> EpisodeResult:
    calls = [ToolCallRecord(**c) for c in data.get("calls", [])]
    return EpisodeResult(
        task_id=data["task_id"],
        trial=int(data.get("trial", 0)),
        success=bool(data["success"]),
        checks=list(data.get("checks", [])),
        calls=calls,
        messages=list(data.get("messages", [])),
        steps=int(data.get("steps", 0)),
        prompt_tokens=int(data.get("prompt_tokens", 0)),
        completion_tokens=int(data.get("completion_tokens", 0)),
        wall_ms=float(data.get("wall_ms", 0.0)),
        stop_reason=data.get("stop_reason", ""),
        error=data.get("error"),
        final_state=data.get("final_state", {}),
        manifest=data.get("manifest", {}),
    )


def save_episodes(path: Path, episodes: Iterable[EpisodeResult]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for episode in episodes:
            handle.write(json.dumps(episode_to_dict(episode), ensure_ascii=False) + "\n")
            count += 1
    return count


def load_episodes(path: Path) -> list[EpisodeResult]:
    path = Path(path)
    episodes: list[EpisodeResult] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                episodes.append(episode_from_dict(json.loads(line)))
    return episodes


def load_run(run_dir: Path) -> list[EpisodeResult]:
    """A run directory contains exactly one episodes.jsonl."""
    return load_episodes(Path(run_dir) / "episodes.jsonl")