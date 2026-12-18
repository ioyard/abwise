"""Bayesian expected loss that does not exist is reported as unavailable (issue #549).

Under the default reference prior an ARPU arm with 2 visitors has a Student-t posterior with
n - 1 = 1 degree of freedom (a Cauchy) for its mean, so every expected loss involving it
diverges: averaging finitely many draws still gives a finite, seed-dependent number. P(win)
stays well defined.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import pytest
from click.testing import CliRunner

from abwise.cli import cli


def _analyze(tmp_path: Path, rows: Sequence[tuple[str, float]], *extra: str) -> dict:
    csv = tmp_path / "s.csv"
    csv.write_text("variant,revenue\n" + "".join(f"{v},{r}\n" for v, r in rows))
    result = CliRunner().invoke(
        cli,
        [
            "analyze",
            str(csv),
            "--method",
            "bayesian",
            "--primary-metric",
            "arpu",
            "--recommend",
            "--no-config",
            *extra,
        ],
    )
    assert result.exit_code == 0, result.output
    return json.loads(result.stdout)


ISSUE_ROWS = [("c", 1000), ("c", 1002), ("t", 1020), ("t", 1022)]


def test_two_visitor_arms_report_no_expected_loss_and_do_not_ship(tmp_path):
    out = _analyze(tmp_path, ISSUE_ROWS)
    comp = out["comparisons"][0]
    # D = T - C ~ Cauchy(20, 2): P(D > 0) = 1/2 + atan(10)/pi = 0.968274...
    assert comp["probability_beats_control"] == pytest.approx(0.968274, abs=0.005)
    assert comp["expected_loss"] is None
    assert comp["multi_arm_expected_loss"] is None
    assert all(arm["multi_arm_expected_loss"] is None for arm in out["bayesian_arms"])
    rec = out["recommendation"]
    assert rec["action"] == "continue_collecting_data"
    assert "expected_loss_undefined" in rec["risk_flags"]
    assert "expected_loss_undefined" in out["risk_flags"]
    assert "Expected loss is undefined for t" in rec["rationale"]


def test_custom_nig_prior_keeps_the_loss_defined(tmp_path):
    # alpha0 > 0 gives 2 * alpha0 + n > 1 degrees of freedom for every arm.
    out = _analyze(tmp_path, ISSUE_ROWS, "--prior-nig", "1010,0.01,0.1,1")
    comp = out["comparisons"][0]
    assert comp["expected_loss"] is not None
    assert all(arm["multi_arm_expected_loss"] is not None for arm in out["bayesian_arms"])
    assert "expected_loss_undefined" not in out["risk_flags"]


def test_one_two_visitor_arm_nulls_only_the_losses_that_involve_it(tmp_path):
    rows = [
        ("c", 1000),
        ("c", 1002),
        ("c", 1001),
        ("a", 1020),
        ("a", 1022),
        ("a", 1021),
        ("b", 1020),
        ("b", 1022),
    ]
    out = _analyze(tmp_path, rows)
    by_name = {c["treatment"]: c for c in out["comparisons"]}
    # Arms with 3 visitors have t_2 posteriors, whose means exist.
    assert by_name["a"]["expected_loss"] is not None
    assert by_name["b"]["expected_loss"] is None
    # The best of all arms includes the Cauchy arm, so no multi-arm loss exists.
    assert all(c["multi_arm_expected_loss"] is None for c in out["comparisons"])
    assert all(arm["multi_arm_expected_loss"] is None for arm in out["bayesian_arms"])
    assert "expected_loss_undefined" in out["risk_flags"]
    # a still ships on its regret against control and the arms that pass the pairwise bar (b
    # does not), as a tiny noisy arm never blocks a clear winner (#305); b is named.
    assert out["recommendation"]["action"] == "ship_a"
    assert "Expected loss is undefined for b" in out["recommendation"]["rationale"]


def test_three_visitor_arms_keep_a_finite_loss(tmp_path):
    rows = [("c", 1000), ("c", 1002), ("c", 1001), ("t", 1020), ("t", 1022), ("t", 1021)]
    out = _analyze(tmp_path, rows)
    assert out["comparisons"][0]["expected_loss"] is not None
    assert "expected_loss_undefined" not in out["risk_flags"]
