"""Ratio metrics must not lose their variance when values sit far from zero (#402).

``sum(y^2)`` of ``y = 1e9 + {0, 1}`` is about 5e20 for 500 units, whose float64 spacing (65536)
dwarfs the centred sum of squares (about 125). Row-level input holds the raw values and centres
them; aggregate sums cannot, so they are rejected instead of reporting p = 0 with a zero-width
interval. The reference is the closed-form Delta method (Deng, Knoblich & Lu 2018) in exact
rational arithmetic.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from conftest import run_cli
from scipy import stats as scipy_stats

from abwise.connectors import build_payload_from_rows
from abwise.engine import analyze, parse_payload
from abwise.stats import row_ratio_centred_sums

EPS = float(np.finfo(float).eps)
ARM_NAMES = ("control", "treatment")


def _arms(offset: int, n: int, seed: int = 0) -> dict[str, tuple[list[int], list[int]]]:
    """Issue #402's A/A data: numerator and denominator are ``offset + Bernoulli(0.5)``."""
    rng = np.random.default_rng(seed)
    arms = {}
    for name in ARM_NAMES:
        num = [offset + int(b) for b in rng.binomial(1, 0.5, n)]
        den = [offset + int(b) for b in rng.binomial(1, 0.5, n)]
        arms[name] = (num, den)
    return arms


def _region(i: int) -> str:
    return "eu" if i % 3 else "us"


def _rows(
    arms: Mapping[str, tuple[Sequence[float], Sequence[float]]], *, strata: bool = False
) -> list[dict[str, Any]]:
    rows = []
    for name, (num, den) in arms.items():
        for i, (y, x) in enumerate(zip(num, den, strict=True)):
            row = {"arm": name, "numerator": repr(float(y)), "denominator": repr(float(x))}
            if strata:
                row["region"] = _region(i)
            rows.append(row)
    return rows


def _run(rows: list[dict[str, Any]], method: str, **defaults: Any) -> dict[str, Any]:
    if method == "sequential":
        defaults.setdefault("sequential_tau", 1e-9)
    payload = build_payload_from_rows(
        rows, defaults={"method": method, "primary_metric": "ratio", **defaults}
    )
    return analyze(parse_payload(payload)).to_dict()


def _centred(num_values: Sequence[float], den_values: Sequence[float]) -> tuple[Fraction, ...]:
    """Exact ``(n, y_bar, x_bar, s_yy, s_xx, s_xy)`` of one arm's float64 values."""
    n = len(num_values)
    num = [Fraction.from_float(y) for y in num_values]
    den = [Fraction.from_float(x) for x in den_values]
    y_bar, x_bar = sum(num, Fraction(0)) / n, sum(den, Fraction(0)) / n
    s_yy = sum((y - y_bar) ** 2 for y in num)
    s_xx = sum((x - x_bar) ** 2 for x in den)
    s_xy = sum((y - y_bar) * (x - x_bar) for y, x in zip(num, den, strict=True))
    return Fraction(n), y_bar, x_bar, Fraction(s_yy), Fraction(s_xx), Fraction(s_xy)


def _delta(num: Sequence[float], den: Sequence[float]) -> tuple[Fraction, Fraction]:
    """Exact ratio and Delta-method variance ``(s_Y^2 - 2R s_XY + R^2 s_X^2) / (n X_bar^2)``."""
    n, y_bar, x_bar, s_yy, s_xx, s_xy = _centred(num, den)
    ratio = y_bar / x_bar
    return ratio, (s_yy - 2 * ratio * s_xy + ratio**2 * s_xx) / (n - 1) / (n * x_bar**2)


def _z_reference(
    control: tuple[Fraction, Fraction], treatment: tuple[Fraction, Fraction], alpha: float = 0.05
) -> tuple[float, float, float, float]:
    """Two-sided z-test p-value and interval for the difference, as ``(diff, p, low, high)``."""
    diff = float(treatment[0] - control[0])
    se = math.sqrt(float(control[1] + treatment[1]))
    p = float(2.0 * scipy_stats.norm.sf(abs(diff) / se))
    z = float(scipy_stats.norm.ppf(1.0 - alpha / 2.0))
    return diff, p, diff - z * se, diff + z * se


@pytest.mark.parametrize(("offset", "n"), [(0, 500), (10**9, 500)])
def test_row_level_fixed_matches_exact_delta_method(offset: int, n: int) -> None:
    arms = _arms(offset, n)
    comp = _run(_rows(arms), "fixed")["comparisons"][0]
    diff, p, low, high = _z_reference(_delta(*arms["control"]), _delta(*arms["treatment"]))
    # Each float64 ratio is rounded to about 1 ulp, so the difference of two ratios near 1
    # carries a few ulps: compare it within that, and the interval's width relatively.
    tol = max(1e-6 * (high - low), 4 * EPS * float(_delta(*arms["control"])[0]))
    assert comp["absolute_lift"] == pytest.approx(diff, abs=tol)
    assert comp["ci_low"] == pytest.approx(low, abs=tol)
    assert comp["ci_high"] == pytest.approx(high, abs=tol)
    assert comp["ci_high"] - comp["ci_low"] == pytest.approx(high - low, rel=1e-6)
    assert comp["p_value"] == pytest.approx(p, rel=1e-5, abs=1e-9)


def test_real_spread_far_from_one_matches_exact_delta_method() -> None:
    # Revenue near 3e9 over order counts near 1e6: a ratio near 3000 with real spread.
    rng = np.random.default_rng(7)
    arms = {
        name: (
            [float(v) for v in 3e9 + rng.lognormal(3.0 + 0.05 * k, 1.0, 3000)],
            [float(v) for v in 1e6 + rng.poisson(4.0, 3000)],
        )
        for k, name in enumerate(ARM_NAMES)
    }
    comp = _run(_rows(arms), "fixed")["comparisons"][0]
    diff, p, low, high = _z_reference(_delta(*arms["control"]), _delta(*arms["treatment"]))
    assert comp["absolute_lift"] == pytest.approx(diff, rel=1e-6)
    assert comp["ci_high"] - comp["ci_low"] == pytest.approx(high - low, rel=1e-6)
    assert comp["p_value"] == pytest.approx(p, rel=1e-5)


@pytest.mark.parametrize("method", ("sequential", "bayesian"))
def test_every_method_keeps_the_variance(method: str) -> None:
    arms = _arms(10**9, 500)
    result = _run(_rows(arms), method)
    comp = result["comparisons"][0]
    _, _, low, high = _z_reference(_delta(*arms["control"]), _delta(*arms["treatment"]))
    assert comp["ci_high"] - comp["ci_low"] > 0.5 * (high - low)
    if method == "bayesian":
        assert 0.05 < comp["probability_beats_control"] < 0.95
    else:
        assert comp["significant"] is False


def _stratum_arms(
    arms: dict[str, tuple[list[int], list[int]]],
) -> dict[str, dict[str, tuple[list[int], list[int]]]]:
    """The arms split as :func:`_rows` assigns ``region``."""
    out: dict[str, dict[str, tuple[list[int], list[int]]]] = {"eu": {}, "us": {}}
    for name, (num, den) in arms.items():
        for region in out:
            keep = [i for i in range(len(num)) if _region(i) == region]
            out[region][name] = ([num[i] for i in keep], [den[i] for i in keep])
    return out


def _stratified_delta(
    weights: dict[str, Fraction], arms: list[tuple[list[int], list[int]]]
) -> tuple[Fraction, Fraction]:
    """Exact stratum-weighted ratio and its Delta-method variance for one arm."""
    parts = [(w, _centred(*arm)) for w, arm in zip(weights.values(), arms, strict=True)]
    y_strat = sum(w * c[1] for w, c in parts)
    x_strat = sum(w * c[2] for w, c in parts)
    ratio = y_strat / x_strat
    var = sum(
        (w * w / n) * (s_yy - 2 * ratio * s_xy + ratio**2 * s_xx) / (n - 1) / x_strat**2
        for w, (n, _, _, s_yy, s_xx, s_xy) in parts
    )
    return ratio, var


def test_stratified_row_level_matches_exact_delta_method() -> None:
    arms = _arms(10**9, 600, seed=1)
    result = _run(_rows(arms, strata=True), "fixed", stratum_column="region")
    strata = _stratum_arms(arms)
    for stratum in result["stratified"]["strata"]:
        by_arm = strata[stratum["name"]]
        comp = stratum["comparisons"][0]
        _, p, low, high = _z_reference(_delta(*by_arm["control"]), _delta(*by_arm["treatment"]))
        assert comp["ci_high"] - comp["ci_low"] == pytest.approx(high - low, rel=1e-6)
        assert comp["p_value"] == pytest.approx(p, rel=1e-4, abs=1e-9)
    total = sum(len(by_arm[a][0]) for by_arm in strata.values() for a in ARM_NAMES)
    weights = {
        region: Fraction(sum(len(by_arm[a][0]) for a in ARM_NAMES), total)
        for region, by_arm in strata.items()
    }
    control = _stratified_delta(weights, [strata[r]["control"] for r in weights])
    treatment = _stratified_delta(weights, [strata[r]["treatment"] for r in weights])
    _, p, low, high = _z_reference(control, treatment)
    overall = result["stratified"]["overall"][0]
    assert overall["ci_high"] - overall["ci_low"] == pytest.approx(high - low, rel=1e-6)
    assert overall["p_value"] == pytest.approx(p, rel=1e-4, abs=1e-9)


def _aggregated(arms: dict[str, tuple[list[Any], list[Any]]]) -> dict[str, Any]:
    """The five ratio sums of each arm, exact and then rounded once to float64."""

    def exact(values: Any) -> float:
        return float(sum(Fraction(v) for v in values))

    variants = []
    for name, (num, den) in arms.items():
        variants.append(
            {
                "name": name,
                "is_control": name == "control",
                "visitors": len(num),
                "numerator_sum": exact(num),
                "numerator_sum_squares": exact(Fraction(y) ** 2 for y in num),
                "denominator_sum": exact(den),
                "denominator_sum_squares": exact(Fraction(x) ** 2 for x in den),
                "numerator_denominator_sum": exact(
                    Fraction(y) * Fraction(x) for y, x in zip(num, den, strict=True)
                ),
            }
        )
    return {"experiment_name": "ratio-offset", "primary_metric": "ratio", "variants": variants}


@pytest.mark.parametrize("method", ("fixed",))
@pytest.mark.parametrize("offset", [10**9])
def test_aggregated_sums_that_lose_the_variance_are_rejected(
    tmp_path: Path, method: str, offset: int
) -> None:
    path = tmp_path / "ratio.json"
    path.write_text(json.dumps(_aggregated(_arms(offset, 500))))
    result = run_cli("analyze", path, "--method", method)
    assert result.exit_code == 1, result.output
    assert "ratio sums cannot resolve the variance" in result.output
    assert "row-level" in result.output


def test_aggregated_sums_at_a_small_offset_are_accepted() -> None:
    arms = _arms(1000, 500)
    comp = analyze(parse_payload({**_aggregated(arms), "method": "fixed"})).comparisons[0]
    _, p, _, _ = _z_reference(_delta(*arms["control"]), _delta(*arms["treatment"]))
    assert comp.p_value == pytest.approx(p, rel=1e-6)


@pytest.mark.parametrize("price", [9.99])
def test_proportional_sums_are_accepted(price: float) -> None:
    # Numerator = price x denominator in every unit: real spread, but the Delta-method spread is
    # exactly zero. The sums resolve it, so the arms are equal with no uncertainty.
    rng = np.random.default_rng(3)
    arms = {}
    for name in ARM_NAMES:
        den = [float(v) for v in rng.poisson(4.0, 5000) + 1]
        arms[name] = ([price * x for x in den], den)
    payload = _aggregated(arms)
    comp = analyze(parse_payload({**payload, "method": "fixed"})).comparisons[0]
    assert comp.significant is False


def test_near_proportional_rows_that_lose_the_variance_are_rejected() -> None:
    # Issue #515: the residuals are 1e-9 beside values near 1, so their squares (1e-18) are below
    # the rounding of the three terms they are the difference of. This was p = 0.
    arms = {
        "control": ([1.000000001, 1.999999999, 3.000000001, 3.999999999], [1.0, 2.0, 3.0, 4.0]),
        "treatment": ([1.000000002, 2.0, 3.000000002, 4.0], [1.0, 2.0, 3.0, 4.0]),
    }
    with pytest.raises(ValueError, match="nearly proportional.*cannot resolve the variance"):
        _run(_rows(arms), "fixed")


def test_near_proportional_strata_that_lose_the_variance_are_rejected() -> None:
    residuals = {"control": (-2, -1, 1, 2), "treatment": (-1, 0, 2, 3)}
    den = [1, 2, 3, 4] * 2
    rows = _rows(
        {
            name: ([10**9 * x + r for x, r in zip(den, e * 2, strict=True)], den)
            for name, e in residuals.items()
        }
    )
    for i, row in enumerate(rows):
        row["region"] = "a" if i % 8 < 4 else "b"
    with pytest.raises(ValueError, match="nearly proportional"):
        _run(rows, "fixed", stratum_column="region")


def test_one_price_in_both_arms_is_not_a_difference() -> None:
    # Every unit costs 0.1, so the ratios differ by float64 rounding alone.
    rng = np.random.default_rng(1)
    arms = {}
    for name in ARM_NAMES:
        den = [float(x) for x in rng.poisson(4.0, 20) + 1]
        arms[name] = ([0.1 * x for x in den], den)
    comp = _run(_rows(arms), "fixed")["comparisons"][0]
    assert comp["p_value"] == pytest.approx(1.0)
    assert comp["significant"] is False


@pytest.mark.parametrize("method", ("fixed", "sequential", "bayesian"))
def test_a_tie_with_a_remnant_of_variance_is_not_a_difference(method: str) -> None:
    # An A/A test at one price stored as float32. The ratios tie to within rounding, and the
    # residual variance of these sums rounds to a remnant far below the truth: p was 1e-16.
    # Given as sums, so no BLAS dot product (whose rounding varies by thread count) is involved.
    fields = (
        "numerator_sum",
        "numerator_sum_squares",
        "denominator_sum",
        "denominator_sum_squares",
        "numerator_denominator_sum",
    )
    sums = {
        "control": (
            9998671.07649231,
            249876483.50176573,
            1000868.0,
            2503770.0,
            25012661.655593872,
        ),
        "treatment": (
            9984954.807525635,
            249207723.1378034,
            999495.0,
            2497069.0,
            24945718.670906067,
        ),
    }

    def variants(copies: int) -> list[dict[str, Any]]:
        return [
            {
                "name": name,
                "is_control": name == "control",
                "visitors": copies * 500_000,
                **{f: copies * v for f, v in zip(fields, values, strict=True)},
            }
            for name, values in sums.items()
        ]

    payload = {
        "experiment_name": "one-price",
        "primary_metric": "ratio",
        "method": method,
        "variants": variants(2),
        "strata": [{"name": name, "variants": variants(1)} for name in ("web", "app")],
    }
    result = analyze(parse_payload(payload))
    assert result.stratified is not None
    comps = [*result.comparisons, *result.stratified.overall]
    comps += [c for stratum in result.stratified.strata for c in stratum.comparisons]
    assert len(comps) == 4
    for comp in comps:
        if method == "bayesian":
            assert comp.probability_beats_control is not None
            assert 0.05 < comp.probability_beats_control < 0.95
        else:
            assert comp.p_value is not None
            assert comp.p_value > 0.5


def test_one_price_in_both_arms_is_not_a_bayesian_guardrail_regression() -> None:
    # Issue #830: every item costs 19.99, and the two ratios differ in their last digit.
    def arm(name: str, visitors: int, y: float, yy: float, x: int, xx: int, xy: float) -> dict:
        return {
            "name": name,
            "visitors": visitors,
            "numerator_sum": y,
            "numerator_sum_squares": yy,
            "denominator_sum": x,
            "denominator_sum_squares": xx,
            "numerator_denominator_sum": xy,
        }

    payload = {
        "experiment_name": "flat-price",
        "method": "bayesian",
        "primary_metric": "conversion_rate",
        "variants": [
            {"name": "control", "is_control": True, "visitors": 5000, "conversions": 500},
            {"name": "treatment", "visitors": 4900, "conversions": 490},
        ],
        "guardrails": [
            {
                "name": "price_per_item",
                "metric": "ratio",
                "direction": "increase",
                "max_relative_change": 0,
                "variants": [
                    arm("control", 5000, 297091.38, 21497686.179799996, 14862, 53798, 1075422.02),
                    arm("treatment", 4900, 291134.36, 21081302.875599995, 14564, 52756, 1054592.44),
                ],
            }
        ],
    }
    (guardrail,) = analyze(parse_payload(payload)).guardrails
    assert guardrail.outcome == "inconclusive"


def test_centred_sums_of_a_few_distinct_values_do_not_drift() -> None:
    # Whole items at one price. A BLAS dot product was off by hundreds of ulps here, and by a
    # different amount per thread count, which hid the variance the sums are combined into.
    n, twos = 10**6, 300_001
    den = np.ones(n)
    den[np.random.default_rng(0).permutation(n)[:twos]] = 2.0
    s_yy, s_xx, s_xy = row_ratio_centred_sums(9.95 * den, den)
    step = Fraction(9.95 * 2.0) - Fraction(9.95)
    spread = Fraction(twos * (n - twos), n)
    for value, exact in ((s_yy, step**2 * spread), (s_xx, spread), (s_xy, step * spread)):
        assert value == pytest.approx(float(exact), rel=16 * EPS)


def test_sums_added_in_row_order_at_large_n_are_rejected() -> None:
    # A SQL SUM adds row by row: at 1e6 rows near 1.3e5 the sums of squares carry about 2n ulps,
    # enough to move the standard error by tens of percent.
    rng = np.random.default_rng(11)
    variants = []
    for name in ARM_NAMES:
        num = 1.3e5 + rng.binomial(1, 0.5, 10**6).astype(float)
        den = 1.3e5 + rng.binomial(1, 0.5, 10**6).astype(float)

        def in_order(values: np.ndarray) -> float:
            return float(np.cumsum(values)[-1])

        variants.append(
            {
                "name": name,
                "is_control": name == "control",
                "visitors": num.size,
                "numerator_sum": in_order(num),
                "numerator_sum_squares": in_order(num * num),
                "denominator_sum": in_order(den),
                "denominator_sum_squares": in_order(den * den),
                "numerator_denominator_sum": in_order(num * den),
            }
        )
    payload = {"experiment_name": "in-order", "primary_metric": "ratio", "method": "fixed"}
    with pytest.raises(ValueError, match="ratio sums cannot resolve"):
        analyze(parse_payload({**payload, "variants": variants}))


def test_constant_arms_at_different_ratios_are_accepted() -> None:
    # Every unit has the same numerator and denominator: zero variance is real here, and the
    # rounding the guard allows for is negligible beside a difference in ratios of 0.5.
    arms = {
        "control": ([2 * 10**6] * 400, [10**6] * 400),
        "treatment": ([25 * 10**5] * 400, [10**6] * 400),
    }
    comp = analyze(parse_payload({**_aggregated(arms), "method": "fixed"})).comparisons[0]
    assert comp.absolute_lift == pytest.approx(0.5)


def test_secondary_ratio_sums_that_lose_the_variance_are_rejected() -> None:
    lost = _aggregated(_arms(10**9, 500))
    payload = {
        "experiment_name": "ratio-offset",
        "method": "fixed",
        "variants": [
            {"name": "control", "is_control": True, "visitors": 500, "conversions": 50},
            {"name": "treatment", "visitors": 500, "conversions": 55},
        ],
        "secondary_metrics": [
            {
                "name": "per_session",
                "metric": "ratio",
                "variants": [
                    {k: v for k, v in arm.items() if k != "is_control"} for arm in lost["variants"]
                ],
            }
        ],
    }
    with pytest.raises(ValueError, match="ratio sums cannot resolve"):
        analyze(parse_payload(payload))


def test_json_cannot_supply_centred_ratio_sums() -> None:
    payload = _aggregated(_arms(1000, 50))
    payload["input_interpretation"] = {"_ratio_row_moments": {"control": [1.0, 1.0, 0.0]}}
    with pytest.raises(ValueError, match="reserved"):
        parse_payload(payload)
    payload = _aggregated(_arms(1000, 50))
    payload["variants"][0]["ratio_centred_sums"] = [1.0, 1.0, 0.0]
    with pytest.raises(ValueError, match="internal"):
        parse_payload(payload)
