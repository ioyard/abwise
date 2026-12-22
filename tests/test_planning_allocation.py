"""allocate_split and apportion_n on skewed splits and totals above 2**53 (issue #404)."""

import math
import random

import pytest

from abwise.planning import allocate_split, apportion_n, fixed_horizon_duration_conversion


def _old_apportion(n_total: int, proportions: list[float]) -> list[int]:
    """apportion_n before #404, kept to pin results for ordinary totals."""
    exact = [n_total * p for p in proportions]
    floors = [math.floor(x) for x in exact]
    remainder = n_total - sum(floors)
    order = sorted(range(len(proportions)), key=lambda i: (exact[i] - floors[i], -i), reverse=True)
    for i in order[:remainder]:
        floors[i] += 1
    return floors


def _old_allocate(n_total_required: float, proportions: list[float]) -> list[int]:
    """allocate_split before #404: step the total by one until every arm gets its share."""
    n_total = max(math.ceil(n_total_required), 2 * len(proportions))
    while True:
        arms = _old_apportion(n_total, proportions)
        if all(n >= max(2.0, n_total_required * p) for n, p in zip(arms, proportions, strict=True)):
            return arms
        n_total += 1


def _proportions(weights: list[float]) -> list[float]:
    total = sum(weights)
    return [w / total for w in weights]


@pytest.mark.parametrize("weights", [[0.9, 0.1], [0.6, 0.3, 0.1]])
def test_apportion_is_unchanged_for_ordinary_totals(weights):
    proportions = _proportions(weights)
    for n_total in range(4, 200):
        assert apportion_n(n_total, proportions) == _old_apportion(n_total, proportions)


def test_apportion_ties_still_go_to_the_lower_index():
    # 5 * 0.9 = 4.5 and 5 * 0.1 = 0.5 tie on remainder.
    assert apportion_n(5, [0.9, 0.1]) == [5, 0]


def test_allocate_split_matches_the_old_search_on_random_splits():
    rng = random.Random(404)
    for _ in range(30):
        k = rng.randint(2, 4)
        weights = [rng.choice([1, rng.random(), 1e-2, 1e-3]) * rng.uniform(1, 2) for _ in range(k)]
        proportions = _proportions(weights)
        required = rng.choice([1.0, rng.random() * 100, rng.random() * 1e4])
        assert allocate_split(required, proportions) == _old_allocate(required, proportions)


def test_allocate_split_stays_fast_and_valid_on_skewed_multi_arm_splits():
    proportions = _proportions([1e6, 1, 1])
    arms = allocate_split(50.0, proportions)
    assert all(n >= max(2.0, 50.0 * p) for n, p in zip(arms, proportions, strict=True))
    # Splitting the planned total again, as `abwise power` does, gives the same arms.
    assert apportion_n(sum(arms), proportions) == arms


def test_fixed_duration_on_a_billion_to_one_split_returns():
    plan = fixed_horizon_duration_conversion(
        0.1, 0.2, 10_000, n_variants=2, expected_split=[1_000_000_000, 1]
    )
    assert plan.n_by_variant is not None and plan.n_total is not None
    assert plan.n_by_variant[1] >= 2
    assert plan.n_total == sum(plan.n_by_variant)
