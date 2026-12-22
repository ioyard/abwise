"""Regression tests for out-of-range planning inputs in ``abwise power`` and ``abwise duration``.

Each input once crashed or produced a silently wrong answer (for example clamping the planned
treatment rate or replacing ``--power 0`` with the default 0.8) and must now fail cleanly
through Click.
"""

import json
from pathlib import Path

import pytest
from conftest import invoke_fails, invoke_ok, run_cli

POWER = ["power", "--method", "fixed", "--n-per-variant", "1000"]
DURATION = ["duration", "--relative-mde", "0.05", "--daily-traffic", "1000"]


def test_power_zero_is_rejected_not_replaced_by_default():
    result = run_cli(*POWER, "--baseline-rate", "0.04", "--power", "0")
    invoke_fails(result, 1, "power must be in (0, 1)")


@pytest.mark.parametrize("rate", ["0", "nan"])
def test_power_rejects_baseline_rate_outside_unit_interval(rate: str):
    result = run_cli(*POWER, "--baseline-rate", rate)
    invoke_fails(result, 1, "baseline_rate must be in (0, 1)")


def test_power_rejects_lift_pushing_rate_outside_unit_interval():
    # 0.5 * (1 + 1.5) = 1.25: used to be clamped to 0.999999 and reported as power 1.0.
    result = run_cli(*POWER, "--baseline-rate", "0.5", "--relative-mde", "1.5")
    invoke_fails(result, 1, "treatment rate")


@pytest.mark.parametrize(("command", "tau"), [("power", "nan"), ("duration", "0")])
def test_planning_rejects_a_non_finite_or_non_positive_tau(command: str, tau: str):
    size = ["--n-per-variant", "1000"] if command == "power" else DURATION[1:]
    result = run_cli(
        command,
        "--method",
        "sequential",
        *size,
        "--baseline-rate",
        "0.04",
        "--sequential-tau",
        tau,
    )
    invoke_fails(result, 1, "sequential_tau")


BAYES = [*DURATION, "--method", "bayesian", "--baseline-rate", "0.04"]


@pytest.mark.parametrize(
    ("flag", "value", "message"),
    [
        ("--prob-threshold", "1.5", "prob_threshold must be in (0, 1)"),
        ("--assurance-target", "-1", "assurance_target must be in (0, 1)"),
        ("--max-days", "0", "max_days must be at least 1"),
    ],
)
def test_bayesian_duration_rejects_out_of_range_knobs(flag: str, value: str, message: str):
    result = run_cli(*BAYES, flag, value)
    invoke_fails(result, 1, message)


def test_bayesian_duration_rejects_out_of_range_knobs_from_input_file(tmp_path: Path):
    path = tmp_path / "plan.json"
    path.write_text(
        json.dumps(
            {
                "method": "bayesian",
                "baseline_rate": 0.04,
                "relative_mde": 0.05,
                "daily_traffic": 1000,
                "prob_threshold": 1.5,
            }
        )
    )
    result = run_cli("duration", "--input", str(path))
    invoke_fails(result, 1, "prob_threshold must be in (0, 1)")


@pytest.mark.parametrize("method", ["fixed", "sequential"])
def test_duration_with_near_perfect_cuped_never_plans_below_power_minimum(method: str):
    n = invoke_ok(
        "duration",
        "--method",
        method,
        "--baseline-rate",
        "0.04",
        "--relative-mde",
        "0.05",
        "--daily-traffic",
        "50000",
        "--cuped-r-squared",
        "0.999999",
    )["n_per_variant"]
    assert n >= 2
    invoke_ok(
        "power",
        "--method",
        method,
        "--baseline-rate",
        "0.04",
        "--n-per-variant",
        str(n),
        "--relative-mde",
        "0.05",
    )


def test_bayesian_duration_rejects_a_huge_max_days_cleanly():
    result = run_cli(*BAYES, "--max-days", "36501")
    invoke_fails(result, 1, "max_days must be at most 36,500")


def test_bayesian_conversion_plan_never_picks_a_day_with_one_per_arm():
    # Review repro: 1 visitor a day for 1 day used to plan n=1 with assurance 0.83, since only
    # control=0 / treatment=1 can ship. A plan of 1 per arm is below what power accepts.
    base = [
        *("duration", "--method", "bayesian", "--baseline-rate", ".1"),
        *("--relative-mde", "8", "--daily-traffic", "1", "--prob-threshold", ".8"),
        *("--assurance-target", ".82", "--max-expected-loss", "1"),
    ]
    plan = invoke_ok(*base, "--max-days", "1")
    assert plan["n_per_variant"] is None and plan["estimated_days"] is None

    # With room to reach 2 per arm (day 3 rounds 1.5 to 2), the plan starts there.
    assert invoke_ok(*base, "--max-days", "60")["n_per_variant"] >= 2


CONV_BAYES = [
    "duration",
    "--method",
    "bayesian",
    "--baseline-rate",
    "0.04",
    "--daily-traffic",
    "1000",
]
ARPU_BAYES = ["duration", "--method", "bayesian", "--metric", "arpu", "--daily-traffic", "1000"]


@pytest.mark.parametrize(
    "args",
    [
        [*CONV_BAYES, "--relative-mde", "-0.2"],
        [*ARPU_BAYES, "--baseline-mean", "10", "--baseline-sd", "5", "--absolute-mde", "-1"],
        [*ARPU_BAYES, "--baseline-mean", "-10", "--baseline-sd", "5", "--relative-mde", "0.1"],
    ],
)
def test_bayesian_duration_rejects_an_mde_that_makes_the_treatment_worse(args: list[str]):
    result = run_cli(*args, "--max-days", "36500")
    invoke_fails(result, 1, "lowers the treatment")


def test_bayesian_duration_plans_a_lift_on_a_negative_baseline_mean():
    plan = invoke_ok(
        *ARPU_BAYES,
        "--baseline-mean",
        "-10",
        "--baseline-sd",
        "5",
        "--relative-mde",
        "-0.1",
        "--max-days",
        "90",
    )
    assert plan["estimated_days"] is not None


@pytest.mark.parametrize(
    "args",
    [
        # Issue #527 repros: fixed conversion, Bonferroni, group-sequential ARPU, sequential.
        [
            *("duration", "--method", "fixed", "--baseline-rate", "0.08"),
            *("--relative-mde", "0.1", "--daily-traffic", "1000"),
            *("--power", "0.04", "--no-config"),
        ],
        [
            *("duration", "--method", "fixed", "--baseline-rate", "0.08"),
            *("--relative-mde", "0.1", "--daily-traffic", "1000"),
            *("--n-variants", "3", "--alpha", "0.05", "--power", "0.025", "--no-config"),
        ],
        [
            *("duration", "--method", "group-sequential", "--metric", "arpu"),
            *("--baseline-mean", "1", "--baseline-sd", "1"),
            *("--relative-mde", "0.1", "--daily-traffic", "1000"),
            *("--power", "0.025", "--no-config"),
        ],
        [
            *("power", "--method", "sequential", "--baseline-rate", "0.08"),
            *("--n-per-variant", "10000", "--power", "0.04", "--no-config"),
        ],
    ],
)
def test_planning_rejects_target_power_at_or_below_alpha_per_comparison(args: list[str]):
    result = run_cli(*args)
    invoke_fails(result, 1, "must exceed alpha_per_comparison")


def test_planning_allows_target_power_above_bonferroni_alpha_per_comparison():
    # With 3 variants and alpha=0.05, alpha_per_comparison=0.025, so power=0.03 is valid.
    for args in (
        [
            *("duration", "--method", "group-sequential", "--metric", "arpu"),
            *("--baseline-mean", "1", "--baseline-sd", "1"),
            *("--relative-mde", "0.1", "--daily-traffic", "1000"),
            *("--n-variants", "3", "--alpha", "0.05", "--power", "0.03", "--no-config"),
        ],
        [
            *("power", "--method", "sequential", "--baseline-rate", "0.08"),
            *("--n-per-variant", "10000", "--n-variants", "3"),
            *("--alpha", "0.05", "--power", "0.03", "--no-config"),
        ],
    ):
        invoke_ok(*args)


def test_power_solve_for_achieved_power_still_allows_high_alpha():
    # No target --power is passed when solving for power from --relative-mde.
    plan = invoke_ok(
        "power",
        "--method",
        "fixed",
        "--baseline-rate",
        "0.08",
        "--n-per-variant",
        "10000",
        "--relative-mde",
        "0.1",
        "--alpha",
        "0.9",
        "--no-config",
    )
    assert plan["power"] > 0.9


# The issue #523 scenario: day 1 really ships with assurance far above 0.999.
SURE_WIN = [
    *("duration", "--method", "bayesian", "--baseline-rate", ".1"),
    *("--absolute-mde", ".8", "--daily-traffic", "1000", "--max-days", "1", "--no-config"),
]


def test_bayesian_duration_rejects_assurance_target_simulation_cannot_show():
    result = run_cli(*SURE_WIN, "--assurance-target", ".999")
    invoke_fails(result, 1, "assurance_target must be in (0, 0.998]")


def test_bayesian_duration_plans_at_the_highest_accepted_assurance_target():
    assert invoke_ok(*SURE_WIN, "--assurance-target", ".998")["estimated_days"] == 1
