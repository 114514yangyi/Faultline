#!/usr/bin/env python
"""Merge several run directories into one report.

    python scripts/merge_runs.py --run experiments/sweep_v3 --run experiments/api_deepseek_v1 \
        --out experiments/combined

Model names come from each episode's manifest, so merging runs of different models into a
single report is safe: every table is keyed by (model, condition).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from faultline.reporting import build_report, load_episodes  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="append", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--title", default="FaultLine · combined")
    parser.add_argument("--caveat", default="")
    args = parser.parse_args()

    episodes = []
    for run in args.run:
        path = Path(run) / "episodes.jsonl" if Path(run).is_dir() else Path(run)
        loaded = load_episodes(path)
        print(f"{path}: {len(loaded)} episodes")
        episodes.extend(loaded)

    report = build_report(episodes, Path(args.out), title=args.title, caveat=args.caveat)
    print(f"wrote {report} ({len(episodes)} episodes)")


if __name__ == "__main__":
    main()
