"""CUPED conversion plans use the unpooled residual variance of the test CUPED analysis runs (#522).

CUPED analysis runs Welch on residual arm moments (fixed) and the mSPRT on unpooled residual
moments (sequential), never the pooled two-proportion null variance. The references below are
the same asymptotic normal approximation as the planner, evaluated with scipy on that variance.
"""

from __future__ import annotations

import json
import math

import pytest
from click.testing import CliRunner
from scipy import integrate
from scipy.stats import norm

from abwise.cli import cli
from abwise.group_sequential import group_sequential_duration
from abwise.planning import fixed_horizon_duration_conversion, sequential_duration_conversion
from abwise.power import power_analysis


def _unpooled_fixed_power(p1: float, p2: float, n_c: int, n_t: int, r2: float) -> float:
    """Two-sided power of the unpooled z-test on CUPED residuals, alpha .05 (issue #522)."""
    v = (p1 * (1 - p1) / n_c + p2 * (1 - p2) / n_t) * (1 - r2)
    z = abs(p2 - p1) / math.sqrt(v)
    crit = norm.isf(0.025)
    return norm.sf(crit - z) + norm.cdf(-crit - z)


def test_fixed_cuped_power_on_an_uneven_split_is_the_unpooled_test_power() -> None:
    result = power_analysis(
        metric="conversion_rate",
        method="fixed",
        baseline_rate=0.01,
        relative_mde=1.0,
        n_total=99_283,
        expected_split=[0.99, 0.01],
        cuped_r_squared=1e-8,
    )
    reference = _unpooled_fixed_power(0.01, 0.02, 98_290, 993, 1e-8)
    assert reference == pytest.approx(0.612254233576957, rel=1e-12)
    assert result.power == pytest.approx(reference, rel=1e-9)


def test_fixed_cuped_power_with_a_real_r_squared_is_the_unpooled_test_power() -> None:
    result = power_analysis(
        metric="conversion_rate",
        method="fixed",
        baseline_rate=0.01,
        relative_mde=1.0,
        n_total=100_000,
        expected_split=[0.99, 0.01],
        cuped_r_squared=0.3,
    )
    reference = _unpooled_fixed_power(0.01, 0.02, 99_000, 1_000, 0.3)
    assert reference == pytest.approx(0.7681984474849669, rel=1e-12)
    assert result.power == pytest.approx(reference, rel=1e-9)


def test_fixed_cuped_duration_on_an_uneven_split_plans_for_the_unpooled_test() -> None:
    plan = fixed_horizon_duration_conversion(
        0.01, 1.0, 1_000, expected_split=[0.99, 0.01], cuped_r_squared=1e-8
    )
    assert plan.n_by_variant is not None and plan.n_total is not None
    n_c, n_t = plan.n_by_variant
    # The continuous answer is 154,623.6 users (issue #522), not the 99,283 the pooled null
    # variance gave. Rounding the 1% arm up to whole users adds less than 1 / 0.01 users.
    assert 154_623 < plan.n_total < 154_623 + 100
    assert plan.n_by_variant == [153_104, 1_547]
    assert _unpooled_fixed_power(0.01, 0.02, n_c, n_t, 1e-8) >= 0.8


def _unpooled_msprt_power(
    p1: float, p2: float, n_c: int, n_t: int, r2: float, tau: float, alpha: float = 0.05
) -> float:
    """Power of the normal-mixture SPRT at its final look on unpooled CUPED residual variance.

    It rejects once the mixture likelihood ratio sqrt(v / (v + tau^2)) exp(tau^2 d^2 /
    (2 v (v + tau^2))) reaches 1 / alpha, i.e. |d| >= c with the c below.
    """
    v = (p1 * (1 - p1) / n_c + p2 * (1 - p2) / n_t) * (1 - r2)
    c = math.sqrt(
        2 * v * (v + tau**2) / tau**2 * (math.log(1 / alpha) + 0.5 * math.log1p(tau**2 / v))
    )
    sd = math.sqrt(v)
    delta = p2 - p1
    return norm.sf((c - delta) / sd) + norm.cdf((-c - delta) / sd)


def test_sequential_cuped_power_drops_the_pooled_null_variance() -> None:
    # A 1% control arm makes the pooled variance the larger one, which max(pooled, unpooled)
    # used to plan with although CUPED analysis never uses it.
    result = power_analysis(
        metric="conversion_rate",
        method="sequential",
        baseline_rate=0.01,
        relative_mde=1.0,
        n_total=100_000,
        expected_split=[0.01, 0.99],
        cuped_r_squared=0.3,
        sequential_tau=0.01,
    )
    reference = _unpooled_msprt_power(0.01, 0.02, 1_000, 99_000, 0.3, 0.01)
    assert result.power == pytest.approx(reference, rel=1e-9)


def test_sequential_cuped_duration_drops_the_pooled_null_variance() -> None:
    plan = sequential_duration_conversion(
        0.01,
        1.0,
        1_000,
        sequential_tau=0.01,
        expected_split=[0.01, 0.99],
        cuped_r_squared=0.3,
    )
    assert plan.n_by_variant is not None and plan.n_total is not None
    n_c, n_t = plan.n_by_variant
    assert _unpooled_msprt_power(0.01, 0.02, n_c, n_t, 0.3, 0.01) >= 0.8
    # The smallest plan: a total about 1% smaller falls short of 80%.
    smaller = int(plan.n_total * 0.99)
    assert (
        _unpooled_msprt_power(0.01, 0.02, smaller // 100, smaller - smaller // 100, 0.3, 0.01) < 0.8
    )


def _unpooled_two_look_power(
    p1: float, p2: float, n_c: int, n_t: int, r2: float, critical: list[float]
) -> float:
    """Power of a two-look group-sequential z-test on unpooled CUPED residual variance.

    Looks at half and all of the sample: Z1 and Z2 are standard normals with correlation
    sqrt(1/2) and means theta * sqrt(1/2) and theta, theta the drift at the full sample.
    """
    v = (p1 * (1 - p1) / n_c + p2 * (1 - p2) / n_t) * (1 - r2)
    theta = (p2 - p1) / math.sqrt(v)
    rho = math.sqrt(0.5)
    c1, c2 = critical
    m1 = theta * rho
    cond_sd = math.sqrt(1 - rho**2)

    def continue_past_both(z1: float) -> float:
        m2 = theta + rho * (z1 - m1)
        return norm.pdf(z1 - m1) * (norm.cdf((c2 - m2) / cond_sd) - norm.cdf((-c2 - m2) / cond_sd))

    no_rejection, _ = integrate.quad(continue_past_both, -c1, c1, epsabs=1e-12)
    return 1.0 - no_rejection


def test_group_sequential_cuped_duration_drops_the_pooled_null_variance() -> None:
    fixed = fixed_horizon_duration_conversion(
        0.01, 1.0, 1_000, expected_split=[0.01, 0.99], cuped_r_squared=0.3
    )
    plan = group_sequential_duration(
        fixed, looks=2, spending="obrien-fleming", daily_total_traffic=1_000
    )
    critical = plan.diagnostics["critical_values"]
    assert plan.n_by_variant is not None and plan.n_total is not None
    n_c, n_t = plan.n_by_variant
    assert _unpooled_two_look_power(0.01, 0.02, n_c, n_t, 0.3, critical) >= 0.8
    # The smallest plan: a total about 1% smaller falls short of 80%.
    smaller = int(plan.n_total * 0.99)
    short = _unpooled_two_look_power(
        0.01, 0.02, smaller // 100, smaller - smaller // 100, 0.3, critical
    )
    assert short < 0.8


def test_cli_duration_and_power_agree_on_the_unpooled_cuped_test() -> None:
    common = ["--method", "fixed", "--baseline-rate", ".01", "--relative-mde", "1"]
    common += ["--expected-split", ".99,.01", "--cuped-r-squared", "1e-8", "--no-config"]
    duration = CliRunner().invoke(cli, ["duration", *common, "--daily-traffic", "1000"])
    assert duration.exit_code == 0, duration.output
    plan = json.loads(duration.stdout)
    assert plan["n_by_variant"] == [153_104, 1_547]

    power = CliRunner().invoke(cli, ["power", *common, "--n-total", str(plan["n_total"])])
    assert power.exit_code == 0, power.output
    achieved = json.loads(power.stdout)["power"]
    assert achieved == pytest.approx(_unpooled_fixed_power(0.01, 0.02, 153_104, 1_547, 1e-8))
    assert achieved >= 0.8
