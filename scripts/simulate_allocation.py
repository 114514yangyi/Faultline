#!/usr/bin/env python
"""Reproduce the allocation table quoted in README.md.

    python scripts/simulate_allocation.py            # markdown table
    python scripts/simulate_allocation.py --json     # machine readable

Cost: a couple of minutes on CPU. No GPU, no model, no network.
"""

from __future__ import annotations

import argparse
import json

from faultline.sampling import SimulationConfig, run

CONFIGS = [
    ("60 tasks x 4 episodes", SimulationConfig(n_tasks=60, pilot_trials=2, budget=2, delta=0.10, replicates=300, n_boot=500, seed=11)),
    ("100 tasks x 5 episodes", SimulationConfig(n_tasks=100, pilot_trials=2, budget=3, delta=0.10, replicates=300, n_boot=500, seed=11)),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    out = {}
    for label, cfg in CONFIGS:
        out[label] = run(cfg)

    if args.json:
        print(json.dumps(out, indent=2, default=str))
        return

    print("| Budget | Policy | CI coverage | Mean CI width | Verdict accuracy |")
    print("|---|---|---:|---:|---:|")
    for label, res in out.items():
        for arm in ("uniform", "adaptive", "oracle"):
            row = res[arm]
            print(
                f"| {label} | {arm} | {row['coverage']:.3f} | {row['mean_width']:.4f} | {row['decision_accuracy']:.3f} |"
            )
        print(
            f"| {label} | _oracle ceiling_ | | {res['oracle_width_reduction']:+.2%} | |"
        )


if __name__ == "__main__":
    main()
