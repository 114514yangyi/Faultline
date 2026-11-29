"""Sweep runner: conditions × retry policies × tasks × trials.

    python -m faultline.sweep --config configs/smoke.yaml

The runner owns only the matrix and the bookkeeping. Everything that decides an outcome —
the task, the tool schemas, the fault plan, the retry policy — is passed through unchanged,
so a sweep cannot accidentally compare two different prompts.
"""

from __future__ import annotations

import argparse
import itertools
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

from .faults import make_injector
from .reporting.export import save_episodes
from .reporting.manifest import build_manifest, write_manifest
from .reporting.report import build_report
from .runner import ChatClient, OpenAIChatClient, RetryPolicy, run_episode
from .tasks import ALL_TASKS, get_task

ClientFactory = Callable[[str, int], ChatClient]


@dataclass
class SweepConfig:
    model: str
    base_url: str | None = None
    api_key_env: str = "OPENAI_API_KEY"
    conditions: list[str] = field(default_factory=lambda: ["clean"])
    retry_modes: list[str] = field(default_factory=lambda: ["none"])
    tasks: list[str] = field(default_factory=list)   # empty means all
    trials: int = 1
    seed: int = 0
    temperature: float = 0.0
    max_tokens: int = 1024
    max_steps: int | None = None
    out_dir: str = "experiments/sweep"
    report: bool = True

    @staticmethod
    def from_dict(data: dict[str, Any]) -> "SweepConfig":
        known = set(SweepConfig.__dataclass_fields__)  # type: ignore[attr-defined]
        return SweepConfig(**{k: v for k, v in data.items() if k in known})


def load_config(path: Path) -> SweepConfig:
    import yaml

    return SweepConfig.from_dict(yaml.safe_load(Path(path).read_text(encoding="utf-8")))


def select_tasks(config: SweepConfig) -> list[Any]:
    if not config.tasks:
        return list(ALL_TASKS)
    return [get_task(task_id) for task_id in config.tasks]


def default_factory(config: SweepConfig) -> ClientFactory:
    import os

    shared = OpenAIChatClient(
        model_name=config.model,
        base_url=config.base_url,
        api_key=os.environ.get(config.api_key_env, "EMPTY"),
        temperature=config.temperature,
        max_tokens=config.max_tokens,
    )

    def factory(task_id: str, trial: int) -> ChatClient:  # one client is stateless
        return shared

    return factory


def run_sweep(
    config: SweepConfig,
    client_factory: ClientFactory | None = None,
    progress: Callable[[str], None] | None = None,
) -> Path:
    factory = client_factory or default_factory(config)
    tasks = select_tasks(config)
    out_dir = Path(config.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    episodes = []
    combos = list(itertools.product(config.conditions, config.retry_modes, tasks))
    total = len(combos) * config.trials
    done = 0
    for condition, retry_mode, task in combos:
        for trial in range(config.trials):
            injector = make_injector(condition, seed=config.seed, task_id=task.id, trial=trial)
            manifest = build_manifest(
                run_id=f"{config.model}|{condition}|{retry_mode}|seed{config.seed}",
                model=config.model,
                condition=condition,
                retry_mode=retry_mode,
                seed=config.seed,
                trials=config.trials,
                task_ids=[t.id for t in tasks],
                repo_path=Path(__file__).resolve().parents[2],
                extra={"base_url": config.base_url, "temperature": config.temperature,
                       "initial_state": dict(task.initial_state)},
            )
            manifest_dict = manifest.to_dict()
            manifest_dict["initial_state"] = dict(task.initial_state)
            episode = run_episode(
                task,
                factory(task.id, trial),
                injector=injector,
                retry=RetryPolicy(mode=retry_mode),
                max_steps=config.max_steps,
                trial=trial,
                manifest=manifest_dict,
            )
            episodes.append(episode)
            done += 1
            if progress:
                flag = "ok" if episode.success else "FAIL"
                progress(f"[{done}/{total}] {condition:16s} {retry_mode:8s} {task.id:32s} trial{trial} -> {flag}")

    save_episodes(out_dir / "episodes.jsonl", episodes)
    write_manifest(out_dir / "manifest.json", build_manifest(
        run_id=f"{config.model}|sweep",
        model=config.model,
        condition=",".join(config.conditions),
        retry_mode=",".join(config.retry_modes),
        seed=config.seed,
        trials=config.trials,
        task_ids=[t.id for t in tasks],
        repo_path=Path(__file__).resolve().parents[2],
        extra={"base_url": config.base_url},
    ))

    if config.report:
        build_report(episodes, out_dir / "report", title=f"FaultLine · {config.model}")
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None, help="override out_dir")
    parser.add_argument("--tasks", default=None, help="comma separated task ids")
    parser.add_argument("--trials", type=int, default=None)
    parser.add_argument("--no-report", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.out:
        config.out_dir = str(args.out)
    if args.tasks:
        config.tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    if args.trials is not None:
        config.trials = args.trials
    if args.no_report:
        config.report = False

    out = run_sweep(config, progress=print)
    print(f"episodes -> {out / 'episodes.jsonl'}")


if __name__ == "__main__":
    main()
