from __future__ import annotations

import pytest

from faultline.sampling import SimulationConfig, TaskStat, allocate, run
from faultline.stats import (
    bootstrap_ci,
    paired_bootstrap,
    pass_at_k,
    pass_hat_k,
    ranking_stability,
    retention,
)


def test_pass_at_k_and_pass_hat_k_are_different_questions():
    assert pass_at_k([0.5], 2) == pytest.approx(0.75)
    assert pass_hat_k([0.5], 2) == pytest.approx(0.25)
    assert pass_at_k([0.8], 3) == pytest.approx(1 - 0.2**3)


def test_bootstrap_interval_brackets_the_mean():
    values = [0.0, 1.0] * 20
    out = bootstrap_ci(values, n_boot=2000, seed=1)
    assert out["ci_low"] <= 0.5 <= out["ci_high"]


def test_paired_bootstrap_does_not_claim_a_difference_between_identical_models():
    a = [1, 0, 1, 1, 0, 1]
    out = paired_bootstrap(a, a, n_boot=2000, seed=1)
    assert out["mean_diff"] == 0.0
    assert out["verdict"] == "inconclusive"


def test_paired_bootstrap_detects_a_consistent_difference():
    a = [1.0] * 30
    b = [0.0] * 30
    out = paired_bootstrap(a, b, n_boot=2000, seed=1)
    assert out["verdict"] == "a_better"
    assert out["ci_low"] > 0


def test_retention_normalises_by_clean_performance():
    out = retention([1, 1, 1, 1], [1, 0, 1, 0])
    assert out["retention"] == pytest.approx(0.5)


def test_ranking_stability_reports_reproduced_ordering():
    models = {
        "a": {f"t{i}": [1] for i in range(10)},
        "b": {f"t{i}": [0] for i in range(10)},
    }
    out = ranking_stability(models, n_boot=200, seed=0)
    assert out["point_order"] == ("a", "b")
    assert out["stability"] == 1.0


def test_allocation_respects_budget_and_cap():
    stats = [TaskStat(f"t{i}", successes=5, trials=10) for i in range(5)]
    extra = allocate(stats, remaining=7, strategy="uncertainty", max_extra_per_task=2)
    assert sum(extra.values()) == 7
    assert max(extra.values()) <= 2


def test_allocation_prefers_uncertain_tasks():
    stats = [
        TaskStat("certain", successes=20, trials=20),
        TaskStat("uncertain", successes=10, trials=20),
    ]
    extra = allocate(stats, remaining=2, strategy="uncertainty", max_extra_per_task=2)
    assert extra.get("uncertain", 0) > extra.get("certain", 0)


def test_simulation_uses_the_same_budget_for_both_policies():
    cfg = SimulationConfig(n_tasks=12, pilot_trials=1, budget=2, replicates=8, n_boot=80, seed=0)
    out = run(cfg)
    assert out["uniform"]["mean_episodes"] == out["adaptive"]["mean_episodes"]
    assert 0.0 <= out["uniform"]["coverage"] <= 1.0
    assert out["adaptive"]["mean_width"] > 0


def test_simulation_coverage_is_near_nominal_on_a_larger_run():
    cfg = SimulationConfig(n_tasks=60, pilot_trials=2, budget=2, replicates=120, n_boot=300, seed=3)
    out = run(cfg)
    assert 0.85 <= out["uniform"]["coverage"] <= 1.0
