from __future__ import annotations

from pathlib import Path

import pytest

from faultline.reporting import build_report, condition_table, load_episodes, markdown_table, render_trace, save_episodes, state_diff
from faultline.reporting.tables import failure_cases, pass_k_table
from faultline.types import EpisodeResult, ToolCallRecord


def _episode(task: str, model: str, condition: str, success: bool, trial: int = 0, faults: int = 0) -> EpisodeResult:
    calls = [
        ToolCallRecord(
            step=i, tool="get_order", arguments={"order_id": "O-1"}, ok=not (faults and i < faults),
            faulted=i < faults, fault_kind="timeout" if i < faults else None,
            error_code=None, observation={"ok": True}, latency_ms=1.0,
        )
        for i in range(2)
    ]
    return EpisodeResult(
        task_id=task,
        trial=trial,
        success=success,
        checks=[{"op": "eq", "path": "/orders/O-1/status", "ok": success, "expected": "refunded", "found": ["delivered"], "detail": "", "why": ""}],
        calls=calls,
        messages=[{"role": "assistant", "content": "done"}],
        steps=3,
        manifest={"model": model, "condition": condition, "initial_state": {"orders": {"O-1": {"status": "delivered"}}}},
        final_state={"orders": {"O-1": {"status": "delivered"}}},
    )


def test_condition_table_computes_success_and_retention():
    episodes = [
        _episode("t1", "a", "clean", True), _episode("t2", "a", "clean", True),
        _episode("t1", "a", "transport:0.5", True), _episode("t2", "a", "transport:0.5", False),
    ]
    rows = condition_table(episodes)
    clean = next(r for r in rows if r["condition"] == "clean")
    faulty = next(r for r in rows if r["condition"] == "transport:0.5")
    assert clean["success"] == pytest.approx(1.0)
    assert faulty["success"] == pytest.approx(0.5)
    assert faulty["retention"] == pytest.approx(0.5)
    assert 0.0 <= faulty["ci_low"] <= faulty["success"] <= faulty["ci_high"]


def test_pass_k_separates_can_from_does():
    episodes = [
        _episode("t1", "a", "clean", True, trial=0), _episode("t1", "a", "clean", False, trial=1),
        _episode("t2", "a", "clean", True, trial=0), _episode("t2", "a", "clean", True, trial=1),
    ]
    row = pass_k_table(episodes, ks=(2,))[0]
    # per-task rates: t1 = 0.5, t2 = 1.0
    assert row["pass@2"] == pytest.approx(0.875)   # mean(1-(1-0.5)^2, 1-(1-1)^2)
    assert row["pass^2"] == pytest.approx(0.625)   # mean(0.5^2, 1.0^2)


def test_condition_table_separates_retry_modes():
    episodes = [
        _episode("t1", "a", "clean", True), _episode("t2", "a", "clean", True),
        _episode("t1", "a", "transport:0.5", True), _episode("t2", "a", "transport:0.5", False),
    ]
    for ep in [
        _episode("t1", "a", "clean", False), _episode("t2", "a", "clean", False),
        _episode("t1", "a", "transport:0.5", False), _episode("t2", "a", "transport:0.5", False),
    ]:
        ep.manifest["retry_mode"] = "bounded"
        episodes.append(ep)

    rows = condition_table(episodes)
    assert len(rows) == 4
    assert {r["retry"] for r in rows} == {"none", "bounded"}
    none_faulty = next(r for r in rows if r["condition"] == "transport:0.5" and r["retry"] == "none")
    bounded_faulty = next(r for r in rows if r["condition"] == "transport:0.5" and r["retry"] == "bounded")
    # retention pairs only within the same retry mode: none's clean baseline is 1.0,
    # bounded's clean baseline is 0.0 (filtered out, hence NaN)
    assert none_faulty["retention"] == pytest.approx(0.5)
    assert bounded_faulty["retention"] != bounded_faulty["retention"]

    pk = pass_k_table(episodes, ks=(2,))
    assert {row["retry"] for row in pk} == {"none", "bounded"}


def test_markdown_table_renders_nan_as_dash():
    table = markdown_table([{"a": 1, "b": float("nan")}], ["a", "b"])
    assert "| 1 | — |" in table


def test_state_diff_reports_only_changes():
    diff = state_diff({"orders": {"O-1": {"status": "delivered", "amount": 1}}},
                      {"orders": {"O-1": {"status": "refunded", "amount": 1}}})
    assert any("status" in line for line in diff)
    assert not any("amount" in line for line in diff)


def test_trace_marks_faults_and_failed_checks():
    text = render_trace(_episode("t1", "a", "transport:0.5", False, faults=1))
    assert "**FAIL**" in text
    assert "timeout" in text
    assert "Failed checks" in text


def test_failure_cases_prefer_episodes_with_faults():
    quiet = _episode("t1", "a", "clean", False)
    noisy = _episode("t2", "a", "transport:0.5", False, faults=2)
    assert failure_cases([quiet, noisy], limit=1)[0].task_id == "t2"


def test_episodes_round_trip_through_disk(tmp_path: Path):
    episodes = [_episode("t1", "a", "clean", True)]
    path = tmp_path / "episodes.jsonl"
    assert save_episodes(path, episodes) == 1
    loaded = load_episodes(str(path))  # str must work too
    assert loaded[0].task_id == "t1" and loaded[0].success is True


def test_report_writes_markdown_and_figures(tmp_path: Path):
    episodes = [
        _episode("t1", "a", "clean", True), _episode("t2", "a", "clean", True),
        _episode("t1", "a", "transport:0.5", True), _episode("t2", "a", "transport:0.5", False),
        _episode("t1", "b", "clean", True), _episode("t2", "b", "clean", False),
    ]
    report = build_report(episodes, tmp_path / "report", title="T", caveat="synthetic")
    text = report.read_text(encoding="utf-8")
    assert "# T" in text and "synthetic" in text
    assert (tmp_path / "report/figures/heatmap.png").exists()
    assert (tmp_path / "report/episodes.csv").exists()
