"""Numerical edge cases that returned a wrong conclusion or hung (#407).

Every expected value comes from scipy or an exact closed form computed here, never from an
abwise helper.
"""

from __future__ import annotations

import math
from decimal import Decimal, localcontext
from fractions import Fraction

import pytest
import scipy
from scipy import stats

from abwise.frequentist import (
    msprt_statistic,
    student_t_ppf,
    student_t_two_sided_p,
    two_proportion_test,
)
from abwise.stats import chi2_survival, f_survival


@pytest.mark.parametrize("df", [1, 2])
def test_chi2_survival_at_infinity_is_zero(df: int) -> None:
    assert chi2_survival(math.inf, df) == stats.chi2.sf(math.inf, df) == 0.0


def test_chi2_survival_propagates_nan() -> None:
    assert math.isnan(chi2_survival(math.nan, 3))


def _msprt_log_closed_form(delta_hat: float, se: float, tau: float) -> float:
    """log of sqrt(v / (v + t2)) * exp(d^2 t2 / (2 v (v + t2))), to 60 digits."""
    with localcontext() as ctx:
        ctx.prec = 60
        d, v, t2 = Decimal(delta_hat), Decimal(se) ** 2, Decimal(tau) ** 2
        return float((v / (v + t2)).ln() / 2 + d * d * t2 / (2 * v * (v + t2)))


@pytest.mark.parametrize(
    ("delta_hat", "se", "tau"),
    [
        # The exponent a^2 / 2 just below and just above the cap of 700, with shrink 1 / sqrt(2).
        (37.41 * math.sqrt(2.0), 1.0, 1.0),
        (37.43 * math.sqrt(2.0), 1.0, 1.0),
    ],
)
def test_msprt_statistic_matches_closed_form_where_shrink_and_effect_are_extreme(
    delta_hat: float, se: float, tau: float
) -> None:
    log_e = _msprt_log_closed_form(delta_hat, se, tau)
    expected = math.exp(min(log_e, 700.0))
    assert msprt_statistic(delta_hat, se, tau) == pytest.approx(expected, rel=1e-9)


def test_msprt_statistic_propagates_nan() -> None:
    assert math.isnan(msprt_statistic(math.nan, 1.0, 1.0))


def _two_proportion_exact(x1: int, n1: int, x2: int, n2: int) -> tuple[float, float]:
    """Pooled z and unpooled SE from exact rational arithmetic."""
    p1, p2 = Fraction(x1, n1), Fraction(x2, n2)
    pooled = Fraction(x1 + x2, n1 + n2)
    var = pooled * (1 - pooled) * (Fraction(1, n1) + Fraction(1, n2))
    z = float(p2 - p1) / math.sqrt(var)
    unpooled_var = p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2
    return z, math.sqrt(unpooled_var)


@pytest.mark.parametrize(
    ("x1", "n1", "x2", "n2"),
    [
        (480, 1000, 530, 1000),
    ],
)
def test_two_proportion_test_matches_exact_arithmetic(x1: int, n1: int, x2: int, n2: int) -> None:
    exact_z, exact_unpooled_se = _two_proportion_exact(x1, n1, x2, n2)
    p_value, z, unpooled_se = two_proportion_test(x1, n1, x2, n2)
    assert z == pytest.approx(exact_z, rel=1e-12)
    assert p_value == pytest.approx(2.0 * stats.norm.sf(abs(exact_z)), rel=1e-12)
    assert unpooled_se == pytest.approx(exact_unpooled_se, rel=1e-12)


# scipy agrees with a 60-digit mpmath betainc to 3e-9 across this grid. 3.9e6 and 4e6
# straddle the switch from the incomplete beta to the shifted chi-square limit. scipy
# before 1.17 computes stats.f.sf wrongly at df2 >= 1e10, so the lowest-deps job skips this.
@pytest.mark.skipif(
    tuple(int(part) for part in scipy.__version__.split(".")[:2]) < (1, 17),
    reason="scipy < 1.17 is inaccurate for stats.f.sf at huge df2",
)
@pytest.mark.parametrize(
    ("df1", "df2", "f"),
    [
        (1, 3.9e6, 2.0),
        (2, 3.9e6, 0.5),
        (5, 4e6, 5.0),
        (20, 4e6, 30.0),
        (2, 1e10, 2.0),
        (5, 1e12, 5.0),
    ],
)
def test_f_survival_matches_scipy_at_huge_denominator_df(df1: int, df2: float, f: float) -> None:
    assert f_survival(f, df1, df2) == pytest.approx(stats.f.sf(f, df1, df2), rel=2e-8)


def test_f_survival_tends_to_the_chi_square_limit() -> None:
    assert f_survival(5.0, 5, 1e18) == pytest.approx(stats.chi2.sf(25.0, 5), rel=1e-10)


@pytest.mark.parametrize("df", [0.0, -1.0, math.nan])
def test_student_t_ppf_rejects_non_positive_df(df: float) -> None:
    with pytest.raises(ValueError, match="df"):
        student_t_ppf(0.975, df)


@pytest.mark.parametrize(("t", "df"), [(math.nan, 10.0), (1.0, math.nan)])
def test_student_t_two_sided_p_propagates_nan(t: float, df: float) -> None:
    assert math.isnan(student_t_two_sided_p(t, df))
