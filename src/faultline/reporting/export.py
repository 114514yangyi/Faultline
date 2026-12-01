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
        score=float(data.get("score", 1.0)),
        scorer=data.get("scorer", ""),
        scorer_detail=list(data.get("scorer_detail", [])),
        context_truncations=int(data.get("context_truncations", 0)),
        tool_timeouts=int(data.get("tool_timeouts", 0)),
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


EpisodeKey = tuple[str, int, str, str, str]


def episode_key(ep: EpisodeResult) -> EpisodeKey:
    manifest = ep.manifest or {}
    return (
        ep.task_id,
        int(ep.trial),
        str(manifest.get("model", "")),
        str(manifest.get("condition", "")),
        str(manifest.get("retry_mode", "")),
    )


def load_done_keys(path: Path) -> set[EpisodeKey]:
    path = Path(path)
    if not path.exists():
        return set()
    keys: set[EpisodeKey] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                keys.add(episode_key(episode_from_dict(json.loads(line))))
            except (json.JSONDecodeError, KeyError):
                continue
    return keys


class EpisodeWriter:
    """Append-only writer.

    A sweep that dies at episode 700 must leave 700 usable records, and a re-run must be able
    to skip them. Buffering everything and writing once at the end satisfies neither.
    """

    def __init__(self, path: Path, resume: bool = False) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.resume = resume
        self.done = load_done_keys(self.path) if resume else set()
        mode = "a" if resume else "w"
        self._handle = self.path.open(mode, encoding="utf-8")

    def should_run(self, key: EpisodeKey) -> bool:
        return key not in self.done

    def write(self, episode: EpisodeResult) -> None:
        self._handle.write(json.dumps(episode_to_dict(episode), ensure_ascii=False) + "\n")
        self._handle.flush()
        self.done.add(episode_key(episode))

    def close(self) -> None:
        self._handle.close()

    def __enter__(self) -> "EpisodeWriter":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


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