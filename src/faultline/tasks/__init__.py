"""Task catalog.

Importing this package registers every domain's tools exactly once.
"""

from __future__ import annotations

from .checks import Check, evaluate_all
from .domains import airline, retail, support
from .env import Environment, query

ALL_TASKS = tuple(retail.TASKS) + tuple(airline.TASKS) + tuple(support.TASKS)
TASKS_BY_ID = {task.id: task for task in ALL_TASKS}

if len(TASKS_BY_ID) != len(ALL_TASKS):
    raise RuntimeError("duplicate task id in catalog")

DOMAINS = {
    "retail": tuple(retail.TASKS),
    "airline": tuple(airline.TASKS),
    "support": tuple(support.TASKS),
}


def get_task(task_id: str):
    try:
        return TASKS_BY_ID[task_id]
    except KeyError as exc:
        raise KeyError(f"unknown task: {task_id}") from exc


def tasks_for_domain(domain: str):
    return DOMAINS[domain]


__all__ = ["ALL_TASKS", "TASKS_BY_ID", "DOMAINS", "get_task", "tasks_for_domain", "Check", "Environment", "query", "evaluate_all"]
