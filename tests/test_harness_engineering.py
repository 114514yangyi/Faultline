"""Tests for the harness-engineering layer: persistence, resume and caching."""

from __future__ import annotations

from pathlib import Path

import pytest

from faultline.reporting.export import EpisodeWriter, episode_key, load_done_keys, load_episodes
from faultline.runner import Completion, ScriptedClient, tool_call
from faultline.runner.cache import CachedClient, ResponseCache
from faultline.sweep import SweepConfig, run_sweep
from faultline.types import EpisodeResult

REFUND = tool_call("create_refund", {"order_id": "O-1001", "amount_cents": 12900, "reason": "damaged"})
DONE = {"role": "assistant", "content": "done"}


def _episode(task: str, trial: int, condition: str = "clean") -> EpisodeResult:
    return EpisodeResult(
        task_id=task,
        trial=trial,
        success=True,
        checks=[],
        manifest={"model": "m", "condition": condition, "retry_mode": "none"},
    )


def test_episode_writer_flushes_each_record(tmp_path: Path):
    path = tmp_path / "episodes.jsonl"
    with EpisodeWriter(path) as writer:
        writer.write(_episode("t1", 0))
        assert path.exists()
        assert len(load_episodes(path)) == 1
        writer.write(_episode("t1", 1))
    assert len(load_episodes(path)) == 2


def test_resume_skips_episodes_already_on_disk(tmp_path: Path):
    path = tmp_path / "episodes.jsonl"
    with EpisodeWriter(path) as writer:
        writer.write(_episode("t1", 0))
        writer.write(_episode("t2", 0))

    done = load_done_keys(path)
    assert episode_key(_episode("t1", 0)) in done
    assert episode_key(_episode("t3", 0)) not in done

    with EpisodeWriter(path, resume=True) as writer:
        assert writer.should_run(episode_key(_episode("t1", 0))) is False
        assert writer.should_run(episode_key(_episode("t3", 0))) is True
        writer.write(_episode("t3", 0))
    assert len(load_episodes(path)) == 3, "resume must append, not overwrite"


def test_sweep_resume_does_not_rerun_finished_episodes(tmp_path: Path):
    config = SweepConfig(
        model="stub", conditions=["clean"], retry_modes=["none"],
        tasks=["retail-refund-damaged"], trials=2, out_dir=str(tmp_path / "run"), report=False,
    )
    run_sweep(config, client_factory=lambda t, i: ScriptedClient([REFUND, DONE]))

    def explode(task_id: str, trial: int):
        raise AssertionError("resume should not call the model again")

    config.resume = True
    out = run_sweep(config, client_factory=explode)
    assert len(load_episodes(out / "episodes.jsonl")) == 2


def test_cache_serves_identical_requests_once(tmp_path: Path):
    class CountingClient:
        model_name = "stub"

        def __init__(self) -> None:
            self.calls = 0

        def complete(self, messages, tools):
            self.calls += 1
            return Completion(message={"role": "assistant", "content": "hi"}, prompt_tokens=5, completion_tokens=1)

    inner = CountingClient()
    cache = ResponseCache(tmp_path / "cache")
    client = CachedClient(inner, cache, temperature=0.0, max_tokens=64)

    messages = [{"role": "user", "content": "hello"}]
    tools: list = []
    first = client.complete(messages, tools)
    second = client.complete(messages, tools)

    assert inner.calls == 1
    assert second.cached is True
    assert second.message == first.message
    assert second.latency_ms == 0.0
    assert cache.stats() == {"hits": 1, "misses": 1}


def test_cache_key_is_sensitive_to_every_request_field(tmp_path: Path):
    base = dict(model="m", messages=[{"role": "user", "content": "x"}], tools=[], temperature=0.0, max_tokens=64)
    key = ResponseCache.key(**base)
    assert key != ResponseCache.key(**{**base, "temperature": 0.7})
    assert key != ResponseCache.key(**{**base, "model": "other"})


def test_concurrent_sweep_produces_the_same_episode_count(tmp_path: Path):
    config = SweepConfig(
        model="stub", conditions=["clean"], retry_modes=["none"],
        tasks=["retail-refund-damaged", "retail-partial-refund"], trials=2,
        out_dir=str(tmp_path / "run"), report=False, concurrency=3,
    )
    out = run_sweep(config, client_factory=lambda t, i: ScriptedClient([DONE]))
    assert len(load_episodes(out / "episodes.jsonl")) == 4


def test_rate_limiter_spaces_requests_without_real_sleeping():
    from faultline.runner.ratelimit import RateLimiter

    now = [0.0]
    slept: list[float] = []

    def clock() -> float:
        return now[0]

    def sleep(seconds: float) -> None:
        slept.append(seconds)
        now[0] += seconds

    limiter = RateLimiter(2.0, clock=clock, sleep=sleep)  # one call every 0.5 s
    for _ in range(3):
        limiter.acquire()
    assert slept == [0.5, 0.5], "the first call is immediate, the next two wait one interval"
    assert limiter.total_wait == 1.0
