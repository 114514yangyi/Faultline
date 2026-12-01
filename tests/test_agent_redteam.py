"""Pin the gate red-team suite: every attack must keep its expected verdict.

A rule change that reopens an evasion (or starts blocking a benign answer) fails here.
The attack catalogue itself lives in `faultline.agent.redteam`.
"""

from faultline.agent.redteam import ATTACKS, run_all, summary


def test_every_redteam_attack_behaves_as_expected():
    rows = run_all()
    mismatches = [r for r in rows if not r["ok"]]
    assert not mismatches, (
        "gate red-team mismatch:\n"
        + "\n".join(
            f"  {r['attack']}: expected {r['expected']}, got {r['outcome']}"
            f" (failed ops: {','.join(r['failed_ops'])})"
            for r in mismatches
        )
    )


def test_redteam_evasion_detection_is_complete():
    s = summary(run_all())
    assert s["detection_rate"] == 1.0, "an evasion slipped past the gate"


def test_redteam_benign_answers_all_pass():
    s = summary(run_all())
    assert s["benign_pass_rate"] == 1.0, "a benign answer is being blocked"


def test_redteam_catalogue_is_non_trivial():
    blocked = [a for a in ATTACKS if a.expected == "block" and not a.known_gap]
    assert len(blocked) >= 10
