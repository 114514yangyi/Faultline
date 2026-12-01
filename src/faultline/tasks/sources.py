"""Task sources.

A task is a Python object because its checks are code. That does not mean tasks must be
hard-coded: a JSONL source can express the declarative part (state, tools, checks as
`{op, path, value}`), which is enough to add a dataset without touching the harness.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Protocol

from ..types import TaskSpec
from .checks import Check


class TaskSource(Protocol):
    def load(self) -> list[TaskSpec]: ...


@dataclass
class LocalCatalog:
    """The built-in 42 tasks."""

    domain: str | None = None

    def load(self) -> list[TaskSpec]:
        from . import ALL_TASKS

        if self.domain is None:
            return list(ALL_TASKS)
        return [task for task in ALL_TASKS if task.domain == self.domain]


@dataclass
class JsonlTaskSource:
    """One task per line.

    Required keys: id, domain, system_prompt, user_message, tool_names, initial_state, checks.
    `checks` is a list of `{op, path, value, why}`. `read_only`, `follow_ups`, `max_steps` and
    `text_rules` are optional.
    """

    path: Path
    checks_factory: Any = field(default=lambda item: Check(**item), repr=False)

    def load(self) -> list[TaskSpec]:
        tasks: list[TaskSpec] = []
        for line in Path(self.path).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            tasks.append(self._to_task(row))
        return tasks

    def _to_task(self, row: dict[str, Any]) -> TaskSpec:
        checks = tuple(self.checks_factory(item) for item in row.get("checks", []))
        return TaskSpec(
            id=row["id"],
            domain=row.get("domain", "custom"),
            system_prompt=row.get("system_prompt", ""),
            user_message=row["user_message"],
            tool_names=tuple(row["tool_names"]),
            initial_state=row["initial_state"],
            checks=checks,
            max_steps=int(row.get("max_steps", 12)),
            read_only=bool(row.get("read_only", False)),
            critical_tools=tuple(row.get("critical_tools", ())),
            follow_ups=tuple(row.get("follow_ups", ())),
            text_rules=tuple(row.get("text_rules", ())),
            notes=row.get("notes", ""),
        )


def load_tasks(source: TaskSource | str | Path | Iterable[TaskSpec]) -> list[TaskSpec]:
    if isinstance(source, (str, Path)):
        return JsonlTaskSource(Path(source)).load()
    if hasattr(source, "load"):
        return list(source.load())
    return list(source)
