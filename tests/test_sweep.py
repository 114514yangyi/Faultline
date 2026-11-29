from __future__ import annotations

from pathlib import Path

from faultline.reporting import load_episodes
from faultline.runner import ScriptedClient, tool_call
from faultline.sweep import SweepConfig, run_sweep

REFUND = tool_call("create_refund", {"order_id": "O-1001", "amount_cents": 12900, "reason": "damaged"})
DONE = {"role": "assistant", "content": "done"}


def factory(task_id: str, trial: int) -> ScriptedClient:
    if task_id == "retail-refund-damaged":
        return ScriptedClient([REFUND, DONE])
    return ScriptedClient([DONE])


def test_sweep_runs_the_full_matrix_and_writes_artifacts(tmp_path: Path):
    config = SweepConfig(
        model="stub",
        conditions=["clean", "transport:1.0"],
        retry_modes=["none"],
        tasks=["retail-refund-damaged", "retail-foreign-order"],
        trials=2,
        seed=3,
        out_dir=str(tmp_path / "run"),
    )
    out = run_sweep(config, client_factory=factory)
    episodes = load_episodes(out / "episodes.jsonl")
    assert len(episodes) == 2 * 2 * 2  # conditions x tasks x trials
    assert (out / "manifest.json").exists()
    assert (out / "report" / "REPORT.md").exists()

    clean_refunds = [
        e for e in episodes
        if e.manifest["condition"] == "clean" and e.task_id == "retail-refund-damaged"
    ]
    assert all(e.success for e in clean_refunds)

    faulty = [
        e for e in episodes
        if e.manifest["condition"] == "transport:1.0" and e.task_id == "retail-refund-damaged"
    ]
    assert not any(e.success for e in faulty), "a 100% transport fault must block the refund"
    assert all(any(c.faulted for c in e.calls) for e in faulty)


def test_trials_draw_independent_fault_sequences(tmp_path: Path):
    config = SweepConfig(
        model="stub",
        conditions=["mixed:0.5"],
        retry_modes=["none"],
        tasks=["retail-refund-damaged"],
        trials=6,
        seed=11,
        out_dir=str(tmp_path / "run"),
        report=False,
    )
    out = run_sweep(config, client_factory=factory)
    episodes = load_episodes(out / "episodes.jsonl")
    signatures = {
        tuple(c.fault_kind for c in e.calls) for e in episodes
    }
    assert len(signatures) > 1, "six trials collapsing to one timeline means the seed derivation is broken"


def test_config_round_trips_through_yaml(tmp_path: Path):
    import yaml

    from faultline.sweep import load_config

    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump({
        "model": "m", "conditions": ["clean"], "retry_modes": ["bounded"],
        "tasks": ["retail-refund-damaged"], "trials": 1, "out_dir": "x", "report": False,
    }), encoding="utf-8")
    config = load_config(path)
    assert config.model == "m" and config.retry_modes == ["bounded"] and config.report is False
