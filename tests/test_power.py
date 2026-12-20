"""`abwise power`: achieved power and minimum detectable effect for a fixed sample size."""

import math
from typing import Any

import numpy as np
import pytest
from click.testing import CliRunner
from scipy import stats
from scipy.optimize import brentq
from statsmodels.stats.power import TTestIndPower
from statsmodels.stats.proportion import power_proportions_2indep, proportions_ztest

from abwise.cli import cli
from abwise.planning import (
    fixed_horizon_duration_arpu,
    fixed_horizon_duration_conversion,
    sequential_duration_arpu,
)
from abwise.power import power_analysis


def run(*args: str):
    if "--method" not in args:
        args = ("--method", "fixed", *args)
    return CliRunner().invoke(cli, ["power", *args])


@pytest.mark.parametrize(("n", "d"), [(500, 0.3), (50_000, 0.02)])
def test_means_power_matches_statsmodels(n, d):
    # Cohen's d = delta / sd with baseline 100, sd 100: relative_mde == d.
    res = power_analysis(
        metric="arpu",
        method="fixed",
        n_per_variant=n,
        relative_mde=d,
        baseline_mean=100.0,
        baseline_sd=100.0,
    )
    expected = TTestIndPower().power(effect_size=d, nobs1=n, alpha=0.05, ratio=1.0)
    assert res.power == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize(("n", "mde"), [(8, 0.42023726805203676), (20, 0.2657813849462293)])
def test_small_sample_means_power_is_welch_t_power(n, mde):
    """#651: analyze runs Welch's t on means, so 8 per arm at the MDE the normal reference
    called 0.80 has power 0.741 (noncentral t at df = 2n - 2), not 0.80."""
    res = power_analysis(
        metric="arpu", method="fixed", n_per_variant=n, relative_mde=mde,
        baseline_mean=100.0, baseline_sd=30.0,
    )  # fmt: skip
    d = 100.0 * mde / 30.0
    expected = TTestIndPower().power(effect_size=d, nobs1=n, alpha=0.05, ratio=1.0)
    assert res.power == pytest.approx(expected, abs=1e-9)
    if n == 8:
        assert res.power == pytest.approx(0.741, abs=0.001)


def test_small_sample_mean_mde_holds_its_power_under_simulated_welch():
    """#651: the 8-per-arm MDE at 80% power, under analyze's Welch test of simulated arms."""
    n = 8
    res = power_analysis(
        metric="arpu", method="fixed", n_per_variant=n, power=0.8,
        baseline_mean=100.0, baseline_sd=30.0,
    )  # fmt: skip
    assert res.relative_mde is not None
    rng = np.random.default_rng(651)
    sims = 20_000
    control = rng.normal(100.0, 30.0, (sims, n))
    treatment = rng.normal(100.0 * (1 + res.relative_mde), 30.0, (sims, n))
    p = stats.ttest_ind(treatment, control, axis=1, equal_var=False).pvalue
    # Welch's df, estimated from the data, sits a little below 2n - 2, so it gives up about
    # 0.008 of the 0.80 (0.792 in 200,000 runs); the normal reference's MDE gave 0.731.
    # Seeded; the Monte Carlo SE is about 0.003.
    assert float(np.mean(p <= 0.05)) == pytest.approx(0.792, abs=0.01)


def test_conversion_power_matches_simulated_z_test():
    n, p1, mde = 4_000, 0.08, 0.2
    res = power_analysis(
        metric="conversion_rate",
        method="fixed",
        n_per_variant=n,
        relative_mde=mde,
        baseline_rate=p1,
    )
    rng = np.random.default_rng(11)
    sims = 4_000
    x1 = rng.binomial(n, p1, size=sims)
    x2 = rng.binomial(n, p1 * (1 + mde), size=sims)
    rejections = sum(
        proportions_ztest([b, a], [n, n])[1] <= 0.05 for a, b in zip(x1, x2, strict=True)
    )
    # Seeded; 4000 sims give a Monte Carlo SE <= 0.5 / sqrt(4000) ~= 0.008, so 0.025 ~ 3 SE.
    assert res.power == pytest.approx(rejections / sims, abs=0.025)


@pytest.mark.parametrize(
    ("plan", "kwargs", "method", "metric"),
    [
        (fixed_horizon_duration_conversion, {"baseline_rate": 0.08}, "fixed", "conversion_rate"),
        (
            fixed_horizon_duration_arpu,
            {"baseline_mean": 12.5, "baseline_sd": 25.0},
            "fixed",
            "arpu",
        ),
        (
            sequential_duration_arpu,
            {"baseline_mean": 12.5, "baseline_sd": 25.0},
            "sequential",
            "arpu",
        ),
    ],
)
def test_round_trips_with_duration(plan, kwargs, method, metric):
    """duration's n gives back ~80% power, and power's MDE at that n is the planned MDE."""
    n = plan(relative_mde=0.1, daily_total_traffic=10_000, **kwargs).n_per_variant
    achieved = power_analysis(
        metric=metric, method=method, n_per_variant=n, relative_mde=0.1, **kwargs
    )
    assert achieved.power == pytest.approx(0.8, abs=0.003)
    mde = power_analysis(metric=metric, method=method, n_per_variant=n, power=0.8, **kwargs)
    assert mde.relative_mde == pytest.approx(0.1, rel=0.01)
    assert mde.power == pytest.approx(0.8, abs=1e-6)


def test_small_fixed_arpu_plan_is_the_smallest_reaching_welch_power():
    """#651: 0.42 of a mean of 100 (sd 30) needed 9 per arm under the normal reference."""
    n = fixed_horizon_duration_arpu(100.0, 0.42, 16, baseline_sd=30.0).n_per_variant
    assert n == math.ceil(TTestIndPower().solve_power(effect_size=1.4, alpha=0.05, power=0.8))
    assert n == 10

    def achieved(size: int) -> float:
        return power_analysis(
            metric="arpu", method="fixed", n_per_variant=size, relative_mde=0.42,
            baseline_mean=100.0, baseline_sd=30.0,
        ).power  # fmt: skip

    assert achieved(n) >= 0.8 > achieved(n - 1)


def test_conversion_mde_near_a_rate_of_one_matches_statsmodels():
    baseline, n = 0.9999995, 10**9
    res = power_analysis(
        metric="conversion_rate", method="fixed", n_per_variant=n, power=0.8,
        baseline_rate=baseline,
    )  # fmt: skip
    expected = brentq(
        lambda d: power_proportions_2indep(d, baseline, n, return_results=False) - 0.8,
        0.0, 1e-7, xtol=1e-16,
    )  # fmt: skip
    assert res.absolute_mde == pytest.approx(expected, rel=1e-6)
    assert res.power == pytest.approx(0.8, abs=1e-6)


@pytest.mark.parametrize("sd", [1e-100, 1e-20, 1e-3, 1.0, 1e3])
def test_arpu_mde_is_minimal_at_any_scale(sd):
    """#524: the MDE search found no lift below 1e6 / 2**200 ~= 6e-55, so a tiny SD got one
    ~5e46x too large at power 1.0. The reference is SciPy's brentq on the unit-SD Welch power
    (#651), which at equal arms is Student's t at 2n - 2 df."""
    n = 1000
    res = power_analysis(
        metric="arpu", method="fixed", n_per_variant=n, power=0.8,
        baseline_mean=1.0, baseline_sd=sd,
    )  # fmt: skip
    d = brentq(
        # Bracketed below 0.3: SciPy 1.16.0's noncentral t is NaN past ncp ~10 at df 1998.
        lambda d: TTestIndPower().power(effect_size=d, nobs1=n, alpha=0.05) - 0.8, 1e-6, 0.3,
        xtol=1e-15,
    )  # fmt: skip
    # abs=0: pytest.approx's default abs=1e-12 would accept 6e-55 for 1e-101.
    assert res.relative_mde == pytest.approx(d * sd, rel=1e-6, abs=0)
    assert res.absolute_mde == pytest.approx(d * sd, rel=1e-6, abs=0)
    assert res.power == pytest.approx(0.8, abs=1e-6)
    if sd == 1e-100:
        assert res.relative_mde == pytest.approx(1.25350808902017e-101, rel=1e-6, abs=0)


@pytest.mark.parametrize("sd", [1e-100, 1e3])
def test_sequential_arpu_mde_scales_with_the_sd(sd):
    # With tau scaled too, the plan is unit-free: the MDE in SDs matches the unit-SD plan.
    def plan(scale):
        return power_analysis(
            metric="arpu", method="sequential", n_per_variant=1000, power=0.8,
            baseline_mean=1.0, baseline_sd=scale, sequential_tau=0.1 * scale,
        )  # fmt: skip

    res = plan(sd)
    assert res.relative_mde / sd == pytest.approx(plan(1.0).relative_mde, rel=1e-9)
    assert res.power == pytest.approx(0.8, abs=1e-6)


def test_mde_below_the_planning_floor_is_a_clean_error():
    # At n = 1e300 a lift of one ulp already has power ~1: no honest minimum exists.
    with pytest.raises(ValueError, match="below what floating point can plan"):
        power_analysis(
            metric="conversion_rate", method="fixed", n_per_variant=10**300, power=0.8,
            baseline_rate=0.5,
        )  # fmt: skip


def test_sequential_conversion_mde_near_a_rate_of_one_solves():
    res = power_analysis(
        metric="conversion_rate", method="sequential", n_per_variant=10**9, power=0.8,
        baseline_rate=0.9999995,
    )  # fmt: skip
    assert res.power == pytest.approx(0.8, abs=1e-6)
    assert 0.9999995 + res.absolute_mde < 1


def test_bonferroni_lowers_power_for_more_variants():
    two, four = (
        power_analysis(
            metric="conversion_rate",
            method="fixed",
            n_per_variant=10_000,
            relative_mde=0.1,
            baseline_rate=0.08,
            n_variants=k,
        ).power
        for k in (2, 4)
    )
    assert four < two


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (
            [
                "--baseline-rate",
                "0.08",
                "--n-per-variant",
                "100",
                "--relative-mde",
                "0.1",
                "--power",
                "0.9",
            ],
            "not both",
        ),
        (
            ["--baseline-rate", "0.08", "--n-per-variant", "100", "--sequential-tau", "0.01"],
            "only applies to --method sequential",
        ),
        (
            ["--metric", "arpu", "--baseline-mean", "10", "--n-per-variant", "100"],
            "one of --baseline-sd or --baseline-cv",
        ),
    ],
)
def test_cli_usage_errors(args, message):
    res = run(*args)
    assert res.exit_code == 2
    assert message in res.output


def test_unreachable_power_is_a_clean_error():
    res = run("--baseline-rate", "0.5", "--n-per-variant", "3")
    assert res.exit_code == 1
    assert "increase the sample size" in res.output


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"n_variants": 1}, "n_variants must be at least 2"),
        ({"alpha": 1.0}, "alpha must be in"),
        ({"n_per_variant": 1}, "n_per_variant must be at least 2"),
        ({"n_total": 20_000}, "exactly one of n_per_variant or n_total"),
        ({"baseline_rate": None}, "baseline_rate is required"),
        ({"method": "sequential", "sequential_tau": -1.0}, "sequential_tau must be positive"),
    ],
)
def test_power_analysis_rejects_invalid_arguments(overrides: dict[str, Any], message: str) -> None:
    kwargs: dict[str, Any] = {
        "metric": "conversion_rate",
        "method": "fixed",
        "n_per_variant": 10_000,
        "relative_mde": 0.1,
        "baseline_rate": 0.05,
        **overrides,
    }
    with pytest.raises(ValueError, match=message):
        power_analysis(**kwargs)
