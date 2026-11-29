"""Figures.

All plots are written to disk as PNG so a report can be reviewed without a notebook, and the
plot functions accept plain row dicts — no pandas, no global state.
"""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

_COND = re.compile(r"^(?P<cls>[a-z]+):(?P<rate>[0-9.]+)$")


def _pivot(rows: list[dict]) -> tuple[list[str], list[str], np.ndarray]:
    models = sorted({r["model"] for r in rows})
    conditions = sorted({r["condition"] for r in rows}, key=lambda c: (c != "clean", c))
    matrix = np.full((len(models), len(conditions)), np.nan)
    for row in rows:
        i = models.index(row["model"])
        j = conditions.index(row["condition"])
        matrix[i, j] = row["success"]
    return models, conditions, matrix


def fault_heatmap(rows: list[dict], path: Path, title: str = "Task success by model and fault condition") -> Path | None:
    if len(rows) < 2:
        return None
    models, conditions, matrix = _pivot(rows)
    fig, ax = plt.subplots(figsize=(1.6 + 1.5 * len(conditions), 1.2 + 0.7 * len(models)))
    image = ax.imshow(matrix, cmap="viridis", vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(range(len(conditions)), conditions, rotation=30, ha="right")
    ax.set_yticks(range(len(models)), models)
    for i in range(len(models)):
        for j in range(len(conditions)):
            value = matrix[i, j]
            if value == value:
                ax.text(j, i, f"{value:.2f}", ha="center", va="center",
                        color="white" if value < 0.6 else "black", fontsize=9)
    ax.set_title(title, fontsize=11)
    fig.colorbar(image, ax=ax, fraction=0.035, pad=0.02, label="success")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def recovery_cost_pareto(rows: list[dict], path: Path, title: str = "Recovery vs cost") -> Path | None:
    """x = tokens relative to the same model's clean run, y = fault recovery rate."""
    clean = {
        r["model"]: r["avg_tokens"]
        for r in rows
        if r["condition"] == "clean" and r["avg_tokens"] > 0
    }
    points = [
        r for r in rows
        if r["condition"] != "clean"
        and r["recovery"] == r["recovery"]
        and r["model"] in clean
        and r["avg_tokens"] > 0
    ]
    if not points:
        return None

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    conditions = sorted({r["condition"] for r in points})
    cmap = plt.get_cmap("tab10")
    for idx, condition in enumerate(conditions):
        subset = [r for r in points if r["condition"] == condition]
        xs = [(r["avg_tokens"] / clean.get(r["model"], r["avg_tokens"])) for r in subset]
        ys = [r["recovery"] for r in subset]
        ax.scatter(xs, ys, s=70, label=condition, color=cmap(idx % 10), alpha=0.85)
        for r, x, y in zip(subset, xs, ys):
            ax.annotate(r["model"], (x, y), fontsize=7, xytext=(4, 4), textcoords="offset points")
    ax.axvline(1.0, color="grey", linestyle="--", linewidth=0.8)
    ax.set_xlabel("token cost relative to the same model's clean run")
    ax.set_ylabel("fault recovery rate")
    ax.set_title(title, fontsize=11)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def robustness_curve(rows: list[dict], path: Path, title: str = "Success vs fault rate") -> Path | None:
    """One line per model, one panel per fault class, x = injection rate."""
    parsed = []
    for row in rows:
        match = _COND.match(str(row["condition"]))
        if match:
            parsed.append((row["model"], match.group("cls"), float(match.group("rate")), row["success"]))
    classes = sorted({p[1] for p in parsed})
    if not classes:
        return None

    fig, axes = plt.subplots(1, len(classes), figsize=(3.6 * len(classes), 3.0), sharey=True, squeeze=False)
    models = sorted({p[0] for p in parsed})
    for ax, cls in zip(axes[0], classes):
        for model in models:
            series = sorted((rate, value) for m, c, rate, value in parsed if m == model and c == cls)
            if series:
                ax.plot([s[0] for s in series], [s[1] for s in series], marker="o", label=model)
        ax.set_title(cls, fontsize=10)
        ax.set_xlabel("injection rate")
        ax.set_ylim(0, 1.02)
    axes[0][0].set_ylabel("task success")
    axes[0][0].legend(fontsize=7, frameon=False)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path
