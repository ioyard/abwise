"""``ci_level`` says what level each interval is at, and the interval is at that level (#632)."""

from __future__ import annotations

import math

import pytest
from scipy import stats
from statsmodels.stats.proportion import confint_proportions_2indep

from abwise.engine import analyze, parse_payload
from abwise.reporting import build_markdown_report

COUNTS = {"control": 3000, "a": 3240, "b": 3100}
STRATA = {
    "ios": {"control": 800, "a": 900, "b": 830},
    "android": {"control": 1000, "a": 1050, "b": 1020},
    "web": {"control": 1200, "a": 1290, "b": 1250},
}


def _arms(counts, visitors):
    return [
        {"name": n, "visitors": visitors, "conversions": x, "is_control": n == "control"}
        for n, x in counts.items()
    ]


def _result(method, **overrides):
    payload = {
        "experiment_name": "levels",
        "method": method,
        "variants": _arms(COUNTS, 60_000),
        "guardrails": [
            {
                "name": "refunds",
                "metric": "conversion_rate",
                "direction": "decrease",
                "max_relative_change": 0.05,
                "variants": [{"name": n, "conversions": x // 2} for n, x in COUNTS.items()],
            }
        ],
        "secondary_metrics": [
            {
                "name": "signup",
                "metric": "conversion_rate",
                "variants": [{"name": n, "conversions": x * 2} for n, x in COUNTS.items()],
            }
        ],
        "strata": [{"name": s, "variants": _arms(c, 20_000)} for s, c in STRATA.items()],
        **overrides,
    }
    return analyze(parse_payload(payload))


def _msprt_level(half: float, se: float, tau: float) -> float:
    """The level whose always-valid radius (Johari et al. 2017) is ``half``."""
    h = math.hypot(se, tau)
    return 1.0 - h / se * math.exp(-0.5 * (half * tau / (se * h)) ** 2)


@pytest.mark.parametrize(
    ("method", "correction", "primary", "guardrail", "contrast"),
    [
        ("fixed", "bonferroni", 0.975, 0.9, 1 - 0.05 / 6),
        ("fixed", "none", 0.95, 0.9, 0.95),
        ("sequential", "holm", 0.975, 0.9, 1 - 0.05 / 6),
        ("bayesian", "none", 0.95, 0.95, 0.95),
    ],
)
def test_each_interval_carries_the_level_it_is_at(method, correction, primary, guardrail, contrast):
    out = _result(method, correction=correction)
    rows = {
        "primary": out.comparisons,
        "secondary": out.secondary_metrics[0].comparisons,
        "overall": out.stratified.overall,
        "stratum": out.stratified.strata[0].comparisons,
        "guardrail": [g.comparison for g in out.guardrails],
    }
    for where, comps in rows.items():
        expected = guardrail if where == "guardrail" else primary
        assert [c.ci_level for c in comps] == pytest.approx([expected] * 2), where
    contrasts = [c for i in out.stratified.interactions for c in i.contrasts]
    assert [c.ci_level for c in contrasts] == pytest.approx([contrast] * 6)

    if method == "fixed":
        for row, x in ((rows["primary"][0], COUNTS["a"]), (rows["guardrail"][0], 1620)):
            x0 = COUNTS["control"] if row is rows["primary"][0] else 1500
            reference = confint_proportions_2indep(
                x, 60_000, x0, 60_000, method="newcomb", alpha=1 - row.ci_level
            )
            assert (row.ci_low, row.ci_high) == pytest.approx(reference, abs=1e-12)
    for c in contrasts:
        half = (c.ci_high - c.ci_low) / 2
        if method == "fixed":
            assert 1 - 2 * stats.norm.sf(half / c.se) == pytest.approx(c.ci_level)
        elif method == "sequential":
            assert _msprt_level(half, c.se, c.sequential_tau) == pytest.approx(c.ci_level)


def test_a_missing_interval_has_no_level():
    # Nobody converts in "web", so its contrasts go untested and leave one tested contrast.
    counts = {**STRATA, "web": dict.fromkeys(COUNTS, 0)}
    totals = {n: sum(c[n] for c in counts.values()) for n in COUNTS}
    out = _result(
        "fixed",
        variants=_arms(totals, 60_000),
        strata=[{"name": s, "variants": _arms(c, 20_000)} for s, c in counts.items()],
    )
    tested, *untested = out.stratified.interactions[0].contrasts
    assert tested.ci_level == pytest.approx(0.975)
    assert [(c.ci_low, c.ci_level) for c in untested] == [(None, None)] * 2


@pytest.mark.parametrize(("method", "name"), [("fixed", ""), ("sequential", "always-valid ")])
def test_the_report_prints_each_intervals_level(method, name):
    report = build_markdown_report(_result(method))
    primary, _, guardrails = report.partition("## Guardrails")
    assert primary.count(f"  - 97.5% {name}confidence interval (absolute lift): [") == 2
    assert guardrails.count("  - 90% interval (absolute lift): [") == 2
    assert guardrails.count(f"  - 97.5% {name}confidence interval (absolute lift): [") == 2
    stratified = primary.partition("## Stratified Analysis")[2]
    assert "| 97.5% " in stratified
    assert "Intervals are at the 97.5% level." in stratified
    assert stratified.count("] (99.17%) |") == 6
