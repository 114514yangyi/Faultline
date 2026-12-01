"""Report assembly.

    python -m faultline.reporting.report --run experiments/demo --out docs/demo_report

Writes REPORT.md, the figures it references, episodes.csv and a manifest copy. Everything the
markdown claims is regenerated from the episodes on disk, so the report can always be rebuilt
from the raw records.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Iterable

from ..types import EpisodeResult
from .export import load_episodes
from .plots import fault_heatmap, recovery_cost_pareto, robustness_curve
from .replay import render_trace
from .runner_metrics import episode_rows
from .tables import condition_table, failure_cases, kind_table, markdown_table, pass_k_table

MAIN_COLUMNS = ["model", "condition", "episodes", "tasks", "success", "ci_low", "ci_high", "retention", "eff", "recovery", "declared", "avg_tokens", "p95_ms"]
KIND_COLUMNS = ["model", "condition", "kind", "tasks", "success", "ci_low", "ci_high"]
PASS_K_COLUMNS = ["model", "condition", "tasks", "trials", "pass@1", "pass^1", "pass@2", "pass^2", "pass@3", "pass^3"]


def _manifests(episodes: Iterable[EpisodeResult]) -> list[dict]:
    seen: dict[str, dict] = {}
    for ep in episodes:
        manifest = ep.manifest or {}
        key = json.dumps({k: manifest.get(k) for k in ("run_id", "model", "condition", "retry_mode", "seed")}, sort_keys=True)
        seen[key] = manifest
    return list(seen.values())


def build_report(
    episodes: list[EpisodeResult],
    out_dir: Path,
    title: str = "FaultLine report",
    subtitle: str = "",
    caveat: str = "",
    max_failures: int = 3,
    seed: int = 0,
) -> Path:
    out_dir = Path(out_dir)
    figures = out_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    main_rows = condition_table(episodes, seed=seed)
    kind_rows = kind_table(episodes, seed=seed)
    pk_rows = pass_k_table(episodes)

    heat = fault_heatmap(main_rows, figures / "heatmap.png")
    pareto = recovery_cost_pareto(main_rows, figures / "pareto.png")
    curve = robustness_curve(main_rows, figures / "robustness_curve.png")

    lines: list[str] = [f"# {title}", ""]
    if subtitle:
        lines += [subtitle, ""]
    if caveat:
        lines += [f"> **{caveat}**", ""]

    lines += [
        "## Runs",
        "",
        markdown_table(
            [
                {
                    "run": m.get("run_id", ""),
                    "model": m.get("model", ""),
                    "condition": m.get("condition", ""),
                    "retry": m.get("retry_mode", ""),
                    "seed": m.get("seed", ""),
                    "tasks": len(m.get("task_ids", []) or []),
                    "commit": (m.get("git_commit") or "")[:8],
                    "dirty": "yes" if m.get("git_dirty") else "no",
                    "note": m.get("note", ""),
                }
                for m in _manifests(episodes)
            ],
            ["run", "model", "condition", "retry", "seed", "tasks", "commit", "dirty", "note"],
        ),
        "## Main results",
        "",
        "Success is the mean over tasks; the interval is a task-level bootstrap (trials of one "
        "task are not independent). Retention divides the faulty success rate by the same "
        "model's clean rate on the same tasks. `eff` is the share of injection attempts that "
        "actually changed what the model saw; recovery and retention only make sense on "
        "delivered faults. `declared` counts failures where the agent announced or claimed an action "
        "while the environment was never touched — the failure mode state-based scoring exists "
        "to catch.",
        "",
        markdown_table(main_rows, MAIN_COLUMNS),
        "",
        "### Action versus refusal",
        "",
        "Refusal tasks are correct when nothing changes, so they are structurally easier than "
        "tasks that must edit state. Pooling them lets a model look better by refusing more.",
        "",
        markdown_table(kind_rows, KIND_COLUMNS),
        "",
    ]

    if pk_rows:
        lines += [
            "## pass@k versus pass^k",
            "",
            "`pass@k` credits at least one success in k trials; `pass^k` requires all k. The gap "
            "is the difference between \"it can work\" and \"it works\".",
            "",
            markdown_table(pk_rows, [c for c in PASS_K_COLUMNS if c in pk_rows[0]]),
            "",
        ]

    lines += ["## Figures", ""]
    for path, caption in ((heat, "Task success by model and condition."),
                          (curve, "Success as the injection rate rises, per fault class."),
                          (pareto, "Recovery rate against token cost relative to the clean run.")):
        if path:
            lines += [f"![{caption}](figures/{path.name})", "", f"*{caption}*", ""]

    failures = failure_cases(episodes, limit=max_failures)
    if failures:
        lines += ["## Failure case studies", "", "The three failures with the most injected faults, replayed from the trace.", ""]
        for episode in failures:
            lines += [render_trace(episode), ""]

    lines += [
        "## Reproducibility",
        "",
        "- Raw records: `episodes.jsonl` in this directory, one JSON object per episode.",
        "- Per-episode metrics: `episodes.csv`.",
        "- Figure inputs: regenerated from the episodes by `python -m faultline.reporting.report`.",
        "- Commit and dirty flag per run are in the run table above; a dirty tree means the numbers cannot be reproduced exactly.",
        "",
    ]
    if caveat:
        lines += [
            "## Caveats",
            "",
            caveat,
            "",
        ]

    report_path = out_dir / "REPORT.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")

    rows = episode_rows(episodes)
    if rows:
        with (out_dir / "episodes.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    (out_dir / "manifests.json").write_text(
        json.dumps(_manifests(episodes), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True, help="run directory or episodes.jsonl")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--title", default="FaultLine report")
    parser.add_argument("--subtitle", default="")
    parser.add_argument("--caveat", default="")
    parser.add_argument("--max-failures", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    path = args.run / "episodes.jsonl" if args.run.is_dir() else args.run
    episodes = load_episodes(path)
    report = build_report(
        episodes, args.out, title=args.title, subtitle=args.subtitle,
        caveat=args.caveat, max_failures=args.max_failures, seed=args.seed,
    )
    print(f"wrote {report} ({len(episodes)} episodes)")


if __name__ == "__main__":
    main()
