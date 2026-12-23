"""``test`` names what produced each p-value, and ``diagnostics`` marks weak data behind a
secondary metric or guardrail without changing a verdict (#642)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest
from conftest import invoke_ok
from scipy import stats
from statsmodels.stats.proportion import proportions_ztest
from test_schema import validate_json_schema

from abwise.schemas import COMPARISON_TESTS, get_schema

METHODS_DOC = Path(__file__).resolve().parents[1] / "docs" / "methods.md"


def _conversion(n, *counts):
    return [{"visitors": n, "conversions": x} for x in counts]


def _revenue(n, *means):
    return [
        {"visitors": n, "revenue_sum": n * m, "revenue_sum_squares": n * (m * m + 4 * m)}
        for m in means
    ]


def _ratio(n, *rates):
    """``n`` rows of 8 or 12 members, whose outcomes sit one above or below the rate."""
    d = np.tile([8.0, 12.0, 8.0, 12.0], n // 4)
    out = []
    for r in rates:
        y = r * d + np.tile([1.0, 1.0, -1.0, -1.0], n // 4)
        out.append(
            {
                "visitors": n,
                "numerator_sum": y.sum(),
                "numerator_sum_squares": y @ y,
                "denominator_sum": d.sum(),
                "denominator_sum_squares": d @ d,
                "numerator_denominator_sum": y @ d,
            }
        )
    return out


def _arms(arms, *, sub=False):
    names = ["control", "a", "b"]
    return [
        {"name": n, **arm} if sub else {"name": n, "is_control": n == "control", **arm}
        for n, arm in zip(names, arms, strict=False)
    ]


def _analyze(method, metric, arms, *args, **extra):
    payload = {"experiment_name": "t", "primary_metric": metric, "variants": _arms(arms), **extra}
    out = invoke_ok("analyze", "-", "--method", method, *args, stdin=json.dumps(payload))
    assert validate_json_schema(out, get_schema("analyze-output")) == []
    return out


def _pooled(strata):
    return [{k: sum(s[i][k] for s in strata) for k in strata[0][i]} for i in range(len(strata[0]))]


def test_every_name_is_reached_documented_and_null_only_without_a_p_value(tmp_path):
    covariate = {"covariate_sum": 800, "covariate_sum_squares": 2400, "outcome_covariate_sum": 1000}
    cuped = [{**arm, **covariate} for arm in _revenue(400, 2.0, 2.2)]
    values = [{"values": list(np.linspace(0, 10 + i, 200))} for i in range(2)]
    quantile = [{"name": "p50", "metric": "quantile", "quantile": 0.5}]
    quantile[0]["variants"] = _arms(values, sub=True)
    outputs = [
        _analyze("fixed", "arpu", cuped),
        _analyze("fixed", "conversion_rate", _conversion(200, 20, 30), secondary_metrics=quantile),
        _analyze(
            "group-sequential",
            "arpu",
            _revenue(400, 2.0, 2.2),
            "--max-n-total",
            "1600",
            "--state",
            tmp_path / "state.json",
        ),
    ]
    for metric, strata in (
        ("conversion_rate", [_conversion(400, 40, 60), _conversion(400, 50, 60)]),
        ("conversion_rate", [_conversion(400, 0, 3), _conversion(400, 1, 3)]),
        ("arpu", [_revenue(400, 2.0, 2.2), _revenue(400, 3.0, 3.1)]),
        ("ratio", [_ratio(40, 0.3, 0.4), _ratio(40, 0.3, 0.35)]),
    ):
        named = [{"name": f"s{i}", "variants": _arms(s)} for i, s in enumerate(strata)]
        for method in ("fixed", "sequential", "bayesian"):
            outputs.append(_analyze(method, metric, _pooled(strata), strata=named))

    rows = []
    for out in outputs:
        overall = out["stratified"]["overall"] if out["stratified"] else []
        assert all((r["test"] or "stratified_").startswith("stratified_") for r in overall)
        rows += out["comparisons"] + overall
        rows += [r for sec in out["secondary_metrics"] for r in sec["comparisons"]]
    assert all((r["test"] is None) == (r["p_value"] is None) for r in rows)
    assert {r["test"] for r in rows} - {None} == set(COMPARISON_TESTS)

    section = METHODS_DOC.read_text().split("## Which test produced each p-value")[1]
    documented = re.findall(r"^\| `(\w+)` \|", section.split("\n## ")[0], flags=re.M)
    assert documented[1:] == list(COMPARISON_TESTS)  # after the header row


def test_the_name_follows_the_test_each_arm_got():
    # Against 1 of 400, 7 events leave an expected cell of 4 and 40 do not.
    dense, sparse = 40, 7
    rows = _analyze("fixed", "conversion_rate", _conversion(400, 1, dense, sparse))["comparisons"]
    assert [r["test"] for r in rows] == ["pooled_z", "fisher_exact"]
    assert rows[0]["raw_p_value"] == pytest.approx(proportions_ztest([dense, 1], [400, 400])[1])
    fisher = stats.fisher_exact([[sparse, 400 - sparse], [1, 399]])[1]
    assert rows[1]["raw_p_value"] == pytest.approx(fisher)


def _guardrail(name, metric, arms):
    return {
        "name": name,
        "metric": metric,
        "direction": "decrease",
        "max_relative_change": 0.0,
        "variants": _arms(arms, sub=True),
    }


def _whale(n):
    """One buyer of 100 among ``n`` visitors: a coefficient of variation of sqrt(n)."""
    return {"visitors": n, "revenue_sum": 100.0, "revenue_sum_squares": 1e4}


def test_a_guardrail_that_blocks_on_sparse_data_says_so_and_still_blocks(tmp_path):
    report = tmp_path / "r.md"
    refunds = _conversion(400, 1, 7)
    out = _analyze(
        "fixed",
        "conversion_rate",
        _conversion(400, 40, 44),
        "--recommend",
        "--report",
        report,
        guardrails=[
            _guardrail("refunds", "conversion_rate", refunds),
            {**_guardrail("latency", None, []), "control": 1.0, "treatment": 1.0}
            | dict.fromkeys(("metric", "variants")),
        ],
        secondary_metrics=[
            {"name": "refunds", "metric": "conversion_rate", "variants": _arms(refunds, sub=True)},
            {"name": "spend", "metric": "arpu", "variants": _arms([_whale(400)] * 2, sub=True)},
        ],
    )
    blocked, threshold = out["guardrails"]
    assert (blocked["outcome"], blocked["diagnostics"]) == ("regressed", ["sparse_conversions"])
    assert threshold["diagnostics"] is None
    assert [s["diagnostics"] for s in out["secondary_metrics"]] == [
        ["sparse_conversions"],
        ["heavy_tailed_revenue"],
    ]
    assert out["risk_flags"] == ["guardrail_failure"]
    assert out["recommendation"]["action"] == "do_not_ship"
    text = report.read_text()
    assert "  - diagnostics: `sparse_conversions`" in text
    assert "- Diagnostics: `heavy_tailed_revenue`" in text


@pytest.mark.parametrize(
    ("method", "metric", "arms", "expected"),
    [
        ("fixed", "conversion_rate", _conversion(400, 1, 40, 7), [[], ["sparse_conversions"]]),
        ("sequential", "conversion_rate", _conversion(400, 1, 40, 7), [[], ["sparse_conversions"]]),
        ("bayesian", "conversion_rate", _conversion(400, 1, 40, 7), [[], []]),
        (
            "fixed",
            "arpu",
            [*_revenue(400, 2.0, 2.0), _whale(400)],
            [[], ["heavy_tailed_revenue"]],
        ),
        # Arm a's mean is negative, so the metric is signed and a high CV says nothing.
        (
            "fixed",
            "arpu",
            [*_revenue(400, 2.0), {**_whale(400), "revenue_sum": -100.0}, _whale(400)],
            [[], []],
        ),
        ("fixed", "ratio", _ratio(16, 0.3, 0.3, 0.4), [["few_clusters"], ["few_clusters"]]),
    ],
)
def test_guardrail_diagnostics_are_about_that_arm(method, metric, arms, expected):
    n = arms[0]["visitors"]
    out = _analyze(
        method,
        "conversion_rate",
        _conversion(n, n // 2, n // 2, n // 2),
        guardrails=[_guardrail("g", metric, arms)],
    )
    assert [g["diagnostics"] for g in out["guardrails"]] == expected
