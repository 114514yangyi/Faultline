#!/usr/bin/env python
"""Run a sweep against a local model with transformers.

    CUDA_VISIBLE_DEVICES=2 python scripts/run_local_sweep.py \
        --conditions clean transport:0.3 schema:0.3 --trials 2

Writes episodes incrementally, so `--resume` picks up after an interruption. Caching is on by
default: re-running the same prompts costs nothing.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from local_client import LocalClient  # noqa: E402

from faultline.sweep import SweepConfig, run_sweep  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/data/huyang/models/Qwen3-4B-Instruct-2507")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--conditions", nargs="+", default=["clean"])
    parser.add_argument("--retry-modes", nargs="+", default=["none"])
    parser.add_argument("--tasks", nargs="*", default=None)
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--out", default=str(ROOT / "experiments" / "local_sweep"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--no-report", action="store_true")
    parser.add_argument("--tool-timeout", type=float, default=0.0)
    parser.add_argument("--context-max-chars", type=int, default=0)
    args = parser.parse_args()

    client = LocalClient(args.model, device=args.device, max_new_tokens=args.max_new_tokens)

    config = SweepConfig(
        model=client.model_name,
        conditions=list(args.conditions),
        retry_modes=list(args.retry_modes),
        tasks=list(args.tasks or []),
        trials=args.trials,
        seed=args.seed,
        max_tokens=args.max_new_tokens,
        max_steps=args.max_steps,
        out_dir=args.out,
        report=not args.no_report,
        resume=args.resume,
        cache=not args.no_cache,
        concurrency=1,  # one GPU, one model instance
        tool_timeout=args.tool_timeout,
        context_max_chars=args.context_max_chars,
    )

    out = run_sweep(config, client_factory=lambda task_id, trial: client, progress=print)
    print(f"done -> {out}")


if __name__ == "__main__":
    main()
