"""`--absolute-mde` for `abwise duration` and `abwise power` (#181)."""

import json
import math
from pathlib import Path

import pytest
from conftest import invoke_fails, invoke_ok, run_cli
from scipy import stats
from statsmodels.stats.power import TTestIndPower
from statsmodels.stats.proportion import samplesize_proportions_2indep_onetail

from abwise.planning import (
    bayesian_duration_arpu,
    fixed_horizon_duration_arpu,
    fixed_horizon_duration_conversion,
    sequential_duration_arpu,
    sequential_duration_conversion,
)
from abwise.power import power_analysis

ZERO_ARPU = ["--metric", "arpu", "--baseline-mean", "0", "--baseline-sd", "5"]


def test_issue_example_plans_a_zero_baseline_from_the_absolute_difference():
    out = invoke_ok(
        "duration", "--method", "fixed", *ZERO_ARPU, "--absolute-mde", "0.25",
        "--daily-traffic", "1000",
    )  # fmt: skip
    expected = TTestIndPower().solve_power(effect_size=0.25 / 5, alpha=0.05, power=0.8)
    assert out["n_per_variant"] == math.ceil(expected)
    assert out["assumptions"]["absolute_mde"] == 0.25
    assert out["assumptions"]["relative_mde"] is None
    assert out["diagnostics"]["absolute_delta"] == 0.25


def test_relative_mde_at_a_zero_baseline_points_to_absolute_mde():
    invoke_fails(
        run_cli(
            "duration",
            "--method",
            "fixed",
            *ZERO_ARPU,
            "--relative-mde",
            "0.05",
            "--daily-traffic",
            "1000",
        ),  # fmt: skip
        1,
        "--absolute-mde",
    )


def test_relative_and_absolute_mde_are_mutually_exclusive():
    invoke_fails(
        run_cli(
            "duration",
            "--method",
            "fixed",
            "--baseline-rate",
            "0.04",
            "--relative-mde",
            "0.05",
            "--absolute-mde",
            "0.002",
            "--daily-traffic",
            "1000",
        ),  # fmt: skip
        2,
        "not both",
    )


def test_duration_needs_one_of_relative_or_absolute_mde():
    invoke_fails(
        run_cli(
            "duration", "--method", "fixed", "--baseline-rate", "0.04", "--daily-traffic", "1000"
        ),
        2,
        "--relative-mde (or --absolute-mde)",
    )


@pytest.mark.parametrize(
    ("baseline", "absolute", "n_variants"),
    [(0.04, 0.002, 3), (0.10, -0.01, 2)],
)
def test_fixed_conversion_absolute_mde_matches_statsmodels(
    baseline: float, absolute: float, n_variants: int
):
    plan = fixed_horizon_duration_conversion(
        baseline, None, 50_000, n_variants=n_variants, absolute_mde=absolute
    )
    expected = samplesize_proportions_2indep_onetail(
        diff=absolute,
        prop2=baseline,
        power=0.8,
        ratio=1,
        alpha=0.05 / (n_variants - 1),
        alternative="two-sided",
    )
    assert plan.n_per_variant == math.ceil(expected)
    assert plan.diagnostics["p_treatment"] == baseline + absolute
    assert plan.assumptions["relative_mde"] == pytest.approx(absolute / baseline)


@pytest.mark.parametrize(
    ("mean", "sd", "absolute", "split"),
    [(12.5, 25.0, -1.0, None), (0.0, 5.0, 0.25, (0.9, 0.1))],
)
def test_fixed_arpu_absolute_mde_matches_statsmodels(mean, sd, absolute, split):
    plan = fixed_horizon_duration_arpu(
        mean, None, 50_000, baseline_sd=sd, absolute_mde=absolute, expected_split=split
    )
    assert plan.n_by_variant is not None
    if split is None:
        expected = TTestIndPower().solve_power(
            effect_size=abs(absolute) / sd, alpha=0.05, power=0.8
        )
        assert plan.n_per_variant == pytest.approx(math.ceil(expected), abs=1)
    else:
        n_c, n_t = plan.n_by_variant

        # Welch's t at the Welch-Satterthwaite df of the two arms, with one shared SD (#651).
        def welch_power(n_c: float, n_t: float) -> float:
            v_c, v_t = 1.0 / n_c, 1.0 / n_t
            df = (v_c + v_t) ** 2 / (v_c**2 / (n_c - 1) + v_t**2 / (n_t - 1))
            crit = stats.t.ppf(0.975, df)
            ncp = abs(absolute) / sd / math.sqrt(v_c + v_t)
            return float(stats.nct.sf(crit, df, ncp) + stats.nct.cdf(-crit, df, ncp))

        assert welch_power(n_c, n_t) >= 0.8 - 1e-9
        assert welch_power(n_c * 0.995, n_t * 0.995) < 0.8
    assert plan.diagnostics["mean_treatment"] == mean + absolute


def test_absolute_and_relative_give_the_same_plan_when_both_are_defined():
    for planner in (fixed_horizon_duration_conversion, sequential_duration_conversion):
        rel = planner(0.04, 0.05, 50_000)
        absolute = planner(0.04, None, 50_000, absolute_mde=0.002)
        assert absolute.n_per_variant == pytest.approx(rel.n_per_variant, abs=1)
    for planner in (fixed_horizon_duration_arpu, sequential_duration_arpu):
        rel = planner(12.5, 0.05, 50_000, baseline_sd=25.0)
        absolute = planner(12.5, None, 50_000, baseline_sd=25.0, absolute_mde=0.625)
        assert absolute.n_per_variant == rel.n_per_variant


def test_conversion_absolute_mde_must_keep_the_rate_inside_zero_one():
    with pytest.raises(ValueError, match=r"absolute_mde \+0.97.*outside \(0, 1\)"):
        fixed_horizon_duration_conversion(0.04, None, 50_000, absolute_mde=0.97)
    with pytest.raises(ValueError, match="absolute_mde must be non-zero"):
        fixed_horizon_duration_conversion(0.04, None, 50_000, absolute_mde=0.0)


def test_zero_baseline_needs_baseline_sd_not_cv():
    invoke_fails(
        run_cli(
            "duration",
            "--method",
            "fixed",
            "--metric",
            "arpu",
            "--baseline-mean",
            "0",
            "--baseline-cv",
            "2",
            "--absolute-mde",
            "0.25",
            "--daily-traffic",
            "1000",
        ),  # fmt: skip
        1,
        "--baseline-sd",
    )


def test_sequential_zero_baseline_needs_an_explicit_tau():
    base = ["duration", "--method", "sequential", *ZERO_ARPU, "--absolute-mde", "0.25"]
    invoke_fails(run_cli(*base, "--daily-traffic", "1000"), 1, "--sequential-tau")
    out = invoke_ok(*base, "--daily-traffic", "1000", "--sequential-tau", "0.5")
    assert out["assumptions"]["sequential_tau"] == 0.5
    # The same plan as any baseline with the same sd, difference and tau.
    shifted = sequential_duration_arpu(
        40.0, None, 1000, baseline_sd=5.0, absolute_mde=0.25, sequential_tau=0.5
    )
    assert out["n_per_variant"] == shifted.n_per_variant


def test_bayesian_zero_baseline_plans_with_an_absolute_loss_only():
    plan = bayesian_duration_arpu(
        0.0, None, 20_000, baseline_sd=5.0, absolute_mde=0.25, max_expected_loss=0.05, sims=200
    )
    assert plan.estimated_days is not None
    assert plan.diagnostics["mean_treatment"] == 0.25
    with pytest.raises(ValueError, match="max_relative_expected_loss needs a non-zero baseline"):
        bayesian_duration_arpu(
            0.0, None, 20_000, baseline_sd=5.0, absolute_mde=0.25, max_relative_expected_loss=0.01
        )


def test_absolute_mde_from_an_input_file_and_flag_override(tmp_path: Path):
    path = tmp_path / "plan.json"
    path.write_text(
        json.dumps(
            {
                "method": "fixed",
                "metric": "arpu",
                "baseline_mean": 0,
                "baseline_sd": 5,
                "absolute_mde": 0.25,
                "daily_traffic": 1000,
            }
        )
    )
    from_file = invoke_ok("duration", "--input", path)
    assert from_file["assumptions"]["absolute_mde"] == 0.25
    # A flag replaces the file's effect size, of either kind.
    path.write_text(
        json.dumps(
            {
                "method": "fixed",
                "baseline_rate": 0.04,
                "relative_mde": 0.05,
                "daily_traffic": 1000,
            }
        )
    )
    overridden = invoke_ok("duration", "--input", path, "--absolute-mde", "0.004")
    assert overridden["assumptions"]["absolute_mde"] == 0.004
    assert overridden["assumptions"]["relative_mde"] == pytest.approx(0.1)
    path.write_text(json.dumps({"method": "fixed", "baseline_rate": 0.04, "relative_mde": 0.05,
                                "absolute_mde": 0.002, "daily_traffic": 1000}))  # fmt: skip
    invoke_fails(run_cli("duration", "--input", path), 1, "not both")


# n 5,000, not 50,000: SciPy 1.16.0 (the lowest supported) gives a NaN noncentral t there.
@pytest.mark.parametrize(("n", "mean"), [(500, 0.0), (5_000, 100.0)])
def test_power_from_absolute_mde_matches_statsmodels(n: int, mean: float):
    res = power_analysis(
        metric="arpu",
        method="fixed",
        n_per_variant=n,
        absolute_mde=3.0,
        baseline_mean=mean,
        baseline_sd=50.0,
    )
    expected = TTestIndPower().power(effect_size=3.0 / 50.0, nobs1=n, alpha=0.05, ratio=1.0)
    assert res.power == pytest.approx(expected, abs=1e-9)
    assert res.solved_for == "power"
    assert res.absolute_mde == 3.0
    assert res.relative_mde == (None if mean == 0 else pytest.approx(0.03))


def test_power_mde_at_a_zero_baseline_is_absolute():
    out = invoke_ok("power", "--method", "fixed", *ZERO_ARPU, "--n-per-variant", "20000")
    assert out["solved_for"] == "absolute_mde"
    assert out["relative_mde"] is None
    assert out["power"] == pytest.approx(0.8, abs=1e-9)
    # statsmodels' solve_power stops at about 1e-5 relative, so check its power at our MDE.
    achieved = TTestIndPower().power(
        effect_size=out["absolute_mde"] / 5, nobs1=20_000, alpha=0.05, ratio=1.0
    )
    assert achieved == pytest.approx(0.8, abs=1e-9)
    expected = TTestIndPower().solve_power(nobs1=20_000, alpha=0.05, power=0.8, ratio=1.0)
    assert out["absolute_mde"] == pytest.approx(expected * 5, rel=1e-4)


def test_power_conversion_absolute_matches_relative():
    rel = invoke_ok("power", "--method", "fixed", "--baseline-rate", "0.08", "--n-per-variant",
                    "10000", "--relative-mde", "0.1")  # fmt: skip
    absolute = invoke_ok("power", "--method", "fixed", "--baseline-rate", "0.08", "--n-per-variant",
                         "10000", "--absolute-mde", "0.008")  # fmt: skip
    assert absolute["power"] == pytest.approx(rel["power"], rel=1e-9)
    assert absolute["relative_mde"] == pytest.approx(0.1)
    assert absolute["absolute_mde"] == pytest.approx(0.008)


def test_power_rejects_absolute_mde_with_power():
    invoke_fails(
        run_cli(
            "power",
            "--method",
            "fixed",
            "--baseline-rate",
            "0.04",
            "--n-per-variant",
            "1000",
            "--absolute-mde",
            "0.002",
            "--power",
            "0.9",
        ),  # fmt: skip
        2,
        "--power",
    )


def test_sequential_arpu_plan_does_not_depend_on_a_huge_baseline():
    # mu2 - mu1 cancelled a 0.2 difference on a 1e15 baseline: 13,179 users and power 0.51.
    baseline = 1e15
    at_zero = sequential_duration_arpu(
        0.0, None, 1000, baseline_sd=5.0, absolute_mde=0.2, sequential_tau=0.5
    )
    far = sequential_duration_arpu(
        baseline, None, 1000, baseline_sd=5.0, absolute_mde=0.2, sequential_tau=0.5
    )
    assert far.n_per_variant == at_zero.n_per_variant
    back = power_analysis(
        metric="arpu",
        method="sequential",
        n_per_variant=far.n_per_variant,
        absolute_mde=0.2,
        baseline_mean=baseline,
        baseline_sd=5.0,
        sequential_tau=0.5,
    )
    assert back.power >= 0.8


def test_a_metric_override_drops_the_files_absolute_mde(tmp_path: Path):
    # A rate difference from a conversion file is not a difference in ARPU means.
    path = tmp_path / "plan.json"
    file_req = {"metric": "conversion_rate", "baseline_rate": 0.04}
    path.write_text(json.dumps({"method": "fixed", **file_req, "absolute_mde": 0.002,
                                "daily_traffic": 50000}))  # fmt: skip
    invoke_fails(
        run_cli(
            "duration",
            "--input",
            path,
            "--metric",
            "arpu",
            "--baseline-mean",
            "10",
            "--baseline-sd",
            "20",
        ),  # fmt: skip
        1,
        "--relative-mde (or --absolute-mde)",
    )


def test_metric_arpu_keeps_a_metricless_files_arpu_columns(tmp_path: Path):
    path = tmp_path / "plan.csv"
    path.write_text("method,baseline_mean,baseline_sd,relative_mde,daily_traffic\n"
                    "fixed,10,20,0.05,50000\n")  # fmt: skip
    assumptions = invoke_ok("duration", "--input", path, "--metric", "arpu")["assumptions"]
    assert assumptions["baseline_mean"] == 10 and assumptions["baseline_sd"] == 20


def test_power_reports_a_negative_implied_relative_mde():
    out = invoke_ok("power", "--method", "fixed", "--n-per-variant", "5000",
                    "--baseline-rate", "0.2", "--absolute-mde", "-0.03")  # fmt: skip
    assert out["relative_mde"] < 0
