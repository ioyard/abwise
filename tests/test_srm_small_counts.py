"""The SRM check stays near its 0.001 false-alarm rate when an arm expects few visitors (#570).

The chi-square tail is an approximation that runs well above the nominal rate when an expected
count is small: a correctly split 99/1 canary of 50 users was flagged 14 times as often as
``p < 0.001`` promises. Below ``SRM_SMALL_EXPECTED`` expected visitors in some arm, two arms use
the exact binomial test (``scipy.stats.binomtest``) and three or more a Monte Carlo test of the
chi-square statistic under the expected split. The exact test holds its false-alarm rate at or
below the cutoff at any count; the seeded Monte Carlo test holds it at the cutoff up to Monte
Carlo error.
"""

from __future__ import annotations

import itertools
import math

import pytest
from scipy.stats import binom, binomtest, chi2, chisquare, multinomial

from abwise.frequentist import SRM_SMALL_EXPECTED, SRM_THRESHOLD, evaluate_srm
from abwise.models import VariantInput


def _arms(*visitors: int) -> list[VariantInput]:
    return [
        VariantInput(name=f"arm{i}", visitors=n, is_control=i == 0) for i, n in enumerate(visitors)
    ]


def test_issue_canary_is_not_flagged() -> None:
    """``abwise srm --visitors 47,3 --expected-split 99,1``: exact p = 0.0138, not 0.00038."""
    assert chisquare([47, 3], [49.5, 0.5]).pvalue < SRM_THRESHOLD
    result = evaluate_srm(_arms(47, 3), [99, 1])
    assert result.test == "exact_binomial"
    assert result.p_value == pytest.approx(binomtest(3, 50, 0.01).pvalue, rel=1e-9)
    assert result.passed is True
    assert "exact binomial test" in result.reason


@pytest.mark.parametrize(
    ("visitors", "split"),
    [
        ((47, 3), (99, 1)),
        ((3, 47), (1, 99)),
        ((50, 0), (99, 1)),
        ((40, 10), (99, 1)),
        ((1, 0), (1, 1)),
        ((7, 3), (1, 1)),
        ((10, 10), (1, 1)),
        ((180, 20), (9, 1)),
        ((170, 30), (9, 1)),
        ((950, 50), (95, 5)),
        ((4920, 80), (99, 1)),
        ((900, 899), (1, 1)),
        ((99_990, 10), (99_990, 10)),
        ((99_970, 30), (99_990, 10)),
    ],
)
def test_two_arm_p_value_matches_scipy_binomtest(
    visitors: tuple[int, int], split: tuple[int, int]
) -> None:
    result = evaluate_srm(_arms(*visitors), list(split))
    n = sum(visitors)
    share = split[1] / sum(split)
    reference = float(binomtest(visitors[1], n, share).pvalue)
    assert result.test == "exact_binomial"
    assert result.p_value == pytest.approx(reference, rel=1e-9, abs=1e-300)
    assert result.passed is (reference >= SRM_THRESHOLD)


def test_large_expected_counts_keep_the_chi_square_test() -> None:
    visitors, split = (99_000, 1_000), [99.0, 1.0]
    result = evaluate_srm(_arms(*visitors), split)
    expected = [100_000 * 0.99, 100_000 * 0.01]
    assert min(expected) >= SRM_SMALL_EXPECTED
    assert result.test == "chi_square"
    assert result.p_value == pytest.approx(chisquare(visitors, expected).pvalue, rel=1e-9)


def _false_alarm_rate(n: int, share: float, n_strata: int = 1) -> float:
    """P(a correctly split two-arm check fails), summed exactly over Binomial(n, share)."""
    return float(
        sum(
            binom.pmf(small, n, share)
            for small in range(n + 1)
            if not evaluate_srm(
                _arms(n - small, small), [1 - share, share], n_strata=n_strata
            ).passed
        )
    )


@pytest.mark.parametrize(
    ("n", "share", "chi_square_rate"),
    [(50, 0.01, 0.0138), (100, 0.1, 0.0020), (200, 0.05, 0.0012), (1000, 0.01, 0.0015)],
)
def test_two_arm_false_alarm_rate_is_at_most_the_cutoff(
    n: int, share: float, chi_square_rate: float
) -> None:
    """The issue's table: the chi-square rate first, then abwise's, both exact sums."""
    x = list(range(n + 1))
    e = n * share
    chi_square_flags = [
        k for k in x if chi2.sf((k - e) ** 2 / e + (k - e) ** 2 / (n - e), 1) < SRM_THRESHOLD
    ]
    assert binom.pmf(chi_square_flags, n, share).sum() == pytest.approx(chi_square_rate, abs=5e-5)
    assert _false_alarm_rate(n, share) <= SRM_THRESHOLD


def test_stratum_false_alarm_rate_is_at_most_its_cutoff() -> None:
    """``docs/methods.md`` measured 0.004 at 100 strata of 200 users on a 90/10 split."""
    n_strata = 100
    per_stratum = _false_alarm_rate(200, 0.1, n_strata)
    assert per_stratum <= SRM_THRESHOLD / n_strata
    assert 1 - (1 - per_stratum) ** n_strata <= SRM_THRESHOLD


def _exact_multinomial_p(observed: tuple[int, ...], split: tuple[float, ...]) -> float:
    """P(chi-square statistic >= observed) under Multinomial(n, split), by enumeration."""
    n = sum(observed)
    expected = [n * p for p in split]

    def statistic(counts: tuple[int, ...]) -> float:
        return sum((o - e) ** 2 / e for o, e in zip(counts, expected, strict=True))

    observed_stat = statistic(observed)
    total = 0.0
    for head in itertools.product(range(n + 1), repeat=len(observed) - 1):
        if sum(head) > n:
            continue
        counts = (*head, n - sum(head))
        if statistic(counts) >= observed_stat * (1 - 1e-12):
            total += float(multinomial.pmf(counts, n, split))
    return total


@pytest.mark.parametrize(
    ("observed", "split"),
    [
        ((95, 4, 1), (0.98, 0.01, 0.01)),
        ((94, 5, 1), (0.98, 0.01, 0.01)),
        ((90, 7, 3), (0.9, 0.05, 0.05)),
        ((30, 25, 5), (0.4, 0.4, 0.2)),
        ((4, 3, 3), (1 / 3, 1 / 3, 1 / 3)),
        ((80, 10, 10), (0.8, 0.1, 0.1)),
    ],
)
def test_multi_arm_p_value_tracks_the_exact_multinomial_tail(
    observed: tuple[int, ...], split: tuple[float, ...]
) -> None:
    result = evaluate_srm(_arms(*observed), list(split))
    exact = _exact_multinomial_p(observed, split)
    assert result.test == "monte_carlo"
    assert "Monte Carlo" in result.reason
    # Besag-Clifford stops at 1000 exceedances, so the relative error is about 1 / sqrt(1000);
    # with fewer, every draw ran and the binomial count error dominates.
    tolerance = 5 * max(exact / math.sqrt(1000), math.sqrt(exact / 1_000_000))
    assert result.p_value == pytest.approx(exact, abs=tolerance)
    assert result.passed is (result.p_value >= SRM_THRESHOLD)


def test_multi_arm_small_canary_is_not_flagged() -> None:
    """Chi-square p = 3.1e-4 on a 98/1/1 split of 100 users; the exact tail is 0.007."""
    observed, split = (94, 5, 1), (0.98, 0.01, 0.01)
    assert chisquare(observed, [100 * p for p in split]).pvalue < SRM_THRESHOLD
    result = evaluate_srm(_arms(*observed), list(split))
    assert result.passed is True


def test_multi_arm_mismatch_still_fails() -> None:
    result = evaluate_srm(_arms(80, 20, 0), [0.98, 0.01, 0.01])
    assert result.test == "monte_carlo"
    assert result.passed is False
    assert result.p_value < SRM_THRESHOLD
    assert "Potential sample ratio mismatch" in result.reason


def test_monte_carlo_p_value_is_reproducible() -> None:
    first = evaluate_srm(_arms(90, 7, 3), [0.9, 0.05, 0.05])
    second = evaluate_srm(_arms(90, 7, 3), [0.9, 0.05, 0.05])
    assert first == second


def test_multi_arm_large_expected_counts_keep_the_chi_square_test() -> None:
    observed = (10_000, 10_100, 9_800, 10_050)
    result = evaluate_srm(_arms(*observed))
    assert result.test == "chi_square"
    assert result.p_value == pytest.approx(chisquare(observed).pvalue, rel=1e-9)


def test_monte_carlo_floor_is_reported_as_a_bound() -> None:
    """No draw was as extreme as the split, so p is only known to be at most 1 / (M + 1)."""
    result = evaluate_srm(_arms(80, 20, 0), [0.98, 0.01, 0.01])
    assert result.p_value == pytest.approx(1 / 1_000_001)
    assert result.reason.startswith("Potential sample ratio mismatch: p <= 1e-06 < 0.001")


def test_monte_carlo_p_above_the_floor_is_reported_as_a_value() -> None:
    result = evaluate_srm(_arms(94, 5, 1), [0.98, 0.01, 0.01])
    assert result.p_value > 1e-5
    assert "p = " in result.reason
    assert "p <=" not in result.reason


@pytest.mark.parametrize("visitors", [(0, 0), (0, 0, 0), (0, 0, 0, 0)])
def test_all_zero_counts_pass_with_p_one(visitors: tuple[int, ...]) -> None:
    """No visitors is no evidence of a mismatch, with two arms or more."""
    result = evaluate_srm(_arms(*visitors))
    assert result.p_value == 1.0
    assert result.passed is True
