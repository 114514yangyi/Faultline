"""Adapter from EpisodeResult to flat metric rows (CSV-friendly)."""

from __future__ import annotations

from typing import Any

from ..runner.scoring import episode_metrics
from .tables import task_kind
from ..types import EpisodeResult


def episode_rows(episodes: list[EpisodeResult]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for episode in episodes:
        row = episode_metrics(episode)
        manifest = episode.manifest or {}
        row.update(
            {
                "model": manifest.get("model", ""),
                "condition": manifest.get("condition", "clean"),
                "kind": task_kind(episode.task_id),
                "retry_mode": manifest.get("retry_mode", ""),
                "seed": manifest.get("seed", ""),
            }
        )
        rows.append(row)
    return rows
