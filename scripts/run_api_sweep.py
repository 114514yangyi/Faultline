#!/usr/bin/env python
"""Run a sweep against a hosted OpenAI-compatible API.

    python scripts/run_api_sweep.py --provider deepseek --model deepseek-chat \
        --conditions clean transport:0.3 --trials 3

Keys are read from the local OpenCode auth store, never printed. Concurrency is safe here
because every episode has its own client-side state; only the HTTP client is shared, and it
is thread-safe.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from faultline.runner import OpenAIChatClient  # noqa: E402
from faultline.sweep import SweepConfig, run_sweep  # noqa: E402

AUTH = Path.home() / ".local/share/opencode/auth.json"

BASE_URLS = {
    "deepseek": "https://api.deepseek.com/v1",
    "bigmodel": "https://open.bigmodel.cn/api/paas/v4",
}


def load_key(provider: str) -> str:
    auth = json.loads(AUTH.read_text())
    if provider not in auth or "key" not in auth[provider]:
        raise SystemExit(f"no key for provider {provider!r} in {AUTH}")
    return auth[provider]["key"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", default="deepseek", choices=sorted(BASE_URLS))
    parser.add_argument("--model", default="deepseek-chat")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--conditions", nargs="+", default=["clean"])
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--tasks", nargs="*", default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-tokens", type=int, default=800)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--rps", type=float, default=4.0)
    parser.add_argument("--out", default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-report", action="store_true")
    parser.add_argument("--no-seed-param", action="store_true", help="some APIs reject the seed field")
    args = parser.parse_args()

    base_url = args.base_url or BASE_URLS[args.provider]
    out = Path(args.out or ROOT / "experiments" / f"api_{args.provider}_{args.model.replace('/', '_')}")

    client = OpenAIChatClient(
        model_name=args.model,
        base_url=base_url,
        api_key=load_key(args.provider),
        temperature=0.0,
        max_tokens=args.max_tokens,
        timeout=120.0,
        seed=None if args.no_seed_param else args.seed,
    )

    config = SweepConfig(
        model=args.model,
        base_url=base_url,
        conditions=list(args.conditions),
        retry_modes=["none"],
        tasks=list(args.tasks or []),
        trials=args.trials,
        seed=args.seed,
        max_tokens=args.max_tokens,
        out_dir=str(out),
        report=not args.no_report,
        resume=args.resume,
        cache=True,
        concurrency=args.concurrency,
        requests_per_second=args.rps,
    )

    result = run_sweep(config, client_factory=lambda task_id, trial: client, progress=print)
    print(f"done -> {result}")


if __name__ == "__main__":
    main()
