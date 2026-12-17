"""Exchangeable arms whose Beta draws round to 0 or 1 still split ~50/50 (#543).

With a tiny Beta prior and an all-converted (or zero-converted) arm, most Monte Carlo draws
round to exactly 1.0 (or 0.0). Identical arms then tie on most draws, and a tie is a lost
digit, not a real equality: each arm's posterior is continuous, so exchangeability gives
P(T > C) = 0.5 and probability_best = 1 / k per arm.
"""

from __future__ import annotations

import pytest

from abwise.engine import analyze
from abwise.models import AnalysisInput, BayesianPriors, BetaPrior, VariantInput

# Monte Carlo SE of a 0.5 probability at 50,000 draws is ~0.0022; the bug is off by >= 0.11.
TOL = 0.02


def _inp(prior: float, conversions: int, arms: int = 2, rope=None) -> AnalysisInput:
    return AnalysisInput(
        experiment_name="extreme_ties",
        method="bayesian",
        primary_metric="conversion_rate",
        variants=[
            VariantInput(name=f"arm{i}", visitors=1000, conversions=conversions, is_control=i == 0)
            for i in range(arms)
        ],
        priors=BayesianPriors(beta=BetaPrior(alpha_prior=prior, beta_prior=prior)),
        samples=50_000,
        random_seed=42,
        rope=rope,
    )


@pytest.mark.parametrize(
    ("prior", "conversions"),
    [(0.001, 1000), (0.01, 1000), (0.001, 0)],
    ids=["all_converted_prior_0.001", "all_converted_prior_0.01", "zero_converted_prior_0.001"],
)
def test_identical_extreme_arms_are_a_coin_flip(prior: float, conversions: int) -> None:
    res = analyze(_inp(prior, conversions))
    comp = res.comparisons[0]
    assert comp.probability_beats_control == pytest.approx(0.5, abs=TOL)
    assert res.bayesian_arms is not None
    for arm in res.bayesian_arms:
        assert arm.probability_best == pytest.approx(0.5, abs=TOL)


def test_three_identical_extreme_arms_share_probability_best() -> None:
    res = analyze(_inp(0.001, 1000, arms=3))
    assert res.bayesian_arms is not None
    probs = [arm.probability_best for arm in res.bayesian_arms]
    assert sum(probs) == pytest.approx(1.0, abs=1e-12)
    for p in probs:
        assert p == pytest.approx(1.0 / 3.0, abs=TOL)


def test_rope_starting_at_zero_splits_rounding_ties() -> None:
    # A ROPE of [0, 0.01] asks P(diff < 0); a tie hides the sign, so half of it is below.
    comp = analyze(_inp(0.001, 1000, rope=(0.0, 0.01))).comparisons[0]
    assert comp.probability_below_rope == pytest.approx(0.5, abs=TOL)
    assert comp.probability_in_rope == pytest.approx(0.5, abs=TOL)
    assert comp.probability_above_rope == 0.0


def test_identical_arms_tie_on_every_draw_still_coin_flip() -> None:
    # At prior 1e-7 every draw of an all-converted arm rounds to 1.0, so the draws look like a
    # point mass; the Beta posterior is still continuous, so the tie is still lost precision.
    res = analyze(_inp(1e-7, 1000))
    assert res.comparisons[0].probability_beats_control == pytest.approx(0.5, abs=TOL)
    assert res.bayesian_arms is not None
    for arm in res.bayesian_arms:
        assert arm.probability_best == pytest.approx(0.5, abs=TOL)
