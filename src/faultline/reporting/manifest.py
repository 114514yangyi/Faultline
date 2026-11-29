"""Run manifest: everything needed to say "this number came from exactly this setup".

A number without a manifest is an anecdote. The manifest is written once per run and copied
into every report, so a table cell can always be traced back to a model, a condition, a retry
policy, a seed and a commit.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


def _git_commit(path: str | os.PathLike[str] = ".") -> str | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=5, check=True,
        )
        return out.stdout.strip()
    except Exception:
        return None


def _git_dirty(path: str | os.PathLike[str] = ".") -> bool | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(path), "status", "--porcelain"],
            capture_output=True, text=True, timeout=5, check=True,
        )
        return bool(out.stdout.strip())
    except Exception:
        return None


@dataclass
class RunManifest:
    run_id: str
    model: str
    condition: str
    retry_mode: str = "none"
    seed: int = 0
    trials: int = 1
    task_ids: list[str] = field(default_factory=list)
    created_at: str = ""
    git_commit: str | None = None
    git_dirty: bool | None = None
    python: str = ""
    platform: str = ""
    note: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(data: dict[str, Any]) -> "RunManifest":
        known = {f for f in RunManifest.__dataclass_fields__}  # type: ignore[attr-defined]
        return RunManifest(**{k: v for k, v in data.items() if k in known})


def build_manifest(
    run_id: str,
    model: str,
    condition: str,
    retry_mode: str = "none",
    seed: int = 0,
    trials: int = 1,
    task_ids: list[str] | None = None,
    note: str = "",
    repo_path: str | os.PathLike[str] = ".",
    extra: dict[str, Any] | None = None,
) -> RunManifest:
    return RunManifest(
        run_id=run_id,
        model=model,
        condition=condition,
        retry_mode=retry_mode,
        seed=seed,
        trials=trials,
        task_ids=list(task_ids or []),
        created_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
        git_commit=_git_commit(repo_path),
        git_dirty=_git_dirty(repo_path),
        python=sys.version.split()[0],
        platform=platform.platform(),
        note=note,
        extra=dict(extra or {}),
    )


def file_sha256(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_manifest(path: Path, manifest: RunManifest) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")


def read_manifest(path: Path) -> RunManifest:
    return RunManifest.from_dict(json.loads(path.read_text(encoding="utf-8")))
