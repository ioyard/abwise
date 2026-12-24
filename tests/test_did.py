"""`abwise did`: difference-in-differences on geo and switchback panels."""

from __future__ import annotations

import csv
import json
import math
import tracemalloc

import numpy as np
import pytest
from conftest import EXAMPLES, invoke_ok, run_cli
from scipy import stats as sps
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.weightstats import CompareMeans
from test_schema import validate_json_schema

from abwise.did import PANEL_ROLES, Panel, analyze_panel, build_panel, validate_panel
from abwise.reporting import render_did_report
from abwise.schemas import get_schema

HEADERS = {role: role for role in PANEL_ROLES}
GEO_CSV = str(EXAMPLES / "geo_panel.csv")
GEO_ARGS = ["did", GEO_CSV, "--columns", "unit=region,period=week,outcome=sales,treated=live"]


def _panel(outcome: np.ndarray, treated: np.ndarray) -> Panel:
    n_units, n_periods = outcome.shape
    return Panel(
        [f"u{i}" for i in range(n_units)],
        [str(t + 1) for t in range(n_periods)],
        np.asarray(outcome, dtype=float),
        np.asarray(treated, dtype=bool),
    )


def _geo(rng, n_treated=6, n_control=8, pre=6, post=4, effect=3.0, noise=1.0, trend=0.0):
    n, t = n_treated + n_control, pre + post
    z = np.arange(n) < n_treated
    d = np.outer(z, np.arange(t) >= pre)
    y = rng.normal(100, 20, (n, 1)) + rng.normal(0, 5, (1, t)) + effect * d
    y = y + noise * rng.standard_normal((n, t)) + trend * np.outer(z, np.arange(t))
    return _panel(y, d)


def _switchback(rng, n=8, t=12, effect=2.0):
    d = rng.integers(0, 2, (n, t)).astype(bool)
    y = rng.normal(50, 10, (n, 1)) + rng.normal(0, 3, (1, t)) + effect * d
    return _panel(y + rng.standard_normal((n, t)) * np.linspace(0.5, 2.0, n)[:, None], d)


def _dense_cr2(panel: Panel) -> tuple[float, float, float]:
    """Dummy-variable OLS with CR2 and Bell-McCaffrey df, built from the full hat matrix."""
    n, t = panel.outcome.shape
    x = np.column_stack(
        [
            panel.treated.ravel().astype(float),
            np.repeat(np.eye(n), t, axis=0),
            np.tile(np.eye(t), (n, 1))[:, 1:],
        ]
    )
    y = panel.outcome.ravel()
    bread = np.linalg.inv(x.T @ x)
    beta = bread @ x.T @ y
    maker = np.eye(n * t) - x @ bread @ x.T
    residual = maker @ y
    vectors = []
    for i in range(n):
        rows = slice(i * t, (i + 1) * t)
        values, eigen = np.linalg.eigh(maker[rows, rows])
        inverse_root = np.where(values > 1e-10, 1 / np.sqrt(np.clip(values, 1e-10, None)), 0.0)
        adjust = eigen @ np.diag(inverse_root) @ eigen.T
        weight = adjust @ (x[rows] @ bread[:, 0])
        vectors.append(maker[:, rows] @ weight)
    scores = np.array([v @ y for v in vectors])
    assert np.allclose(maker @ residual, residual)
    p = np.array([[a @ b for b in vectors] for a in vectors])
    return beta[0], math.sqrt(np.sum(scores**2)), np.trace(p) ** 2 / np.sum(p * p)


@pytest.mark.parametrize("make", [_geo, _switchback], ids=["geo", "switchback"])
def test_matches_dense_dummy_regression(make):
    panel = make(np.random.default_rng(0))
    effect = analyze_panel(panel)["effect"]
    beta, se, df = _dense_cr2(panel)
    assert effect["estimate"] == pytest.approx(beta, rel=1e-10)
    assert effect["standard_error"] == pytest.approx(se, rel=1e-8)
    assert effect["df"] == pytest.approx(df, rel=1e-8)
    assert effect["p_value"] == pytest.approx(2 * sps.t.sf(abs(beta / se), df), rel=1e-6)
    half = sps.t.ppf(0.975, df) * se
    assert effect["ci_low"] == pytest.approx(beta - half, rel=1e-8)
    assert effect["ci_high"] == pytest.approx(beta + half, rel=1e-8)


def test_recovers_the_true_effect_with_large_unit_offsets():
    panel = _geo(np.random.default_rng(5), effect=3.0)
    shifted = _panel(panel.outcome + 1e9 * np.arange(len(panel.units))[:, None], panel.treated)
    near, far = analyze_panel(panel)["effect"], analyze_panel(shifted)["effect"]
    assert near["ci_low"] < 3.0 < near["ci_high"]
    assert far["estimate"] == pytest.approx(near["estimate"], rel=1e-5)
    assert far["standard_error"] == pytest.approx(near["standard_error"], rel=1e-5)


def test_cluster_robust_errors_differ_from_naive_ones_under_serial_correlation():
    rng = np.random.default_rng(3)
    panel = _geo(rng, pre=20, post=20, noise=0.0)
    walk = np.cumsum(rng.standard_normal(panel.outcome.shape), axis=1)
    panel = _panel(panel.outcome + walk, panel.treated)
    effect = analyze_panel(panel)["effect"]
    n, t = panel.outcome.shape
    d = panel.treated - panel.treated.mean(axis=1, keepdims=True)
    d = d - d.mean(axis=0)
    y = panel.outcome - panel.outcome.mean(axis=1, keepdims=True)
    y = y - y.mean(axis=0)
    residual = y - effect["estimate"] * d
    naive = math.sqrt(np.sum(residual**2) / (n * t - n - t) / np.sum(d**2))
    assert effect["standard_error"] > 2 * naive


def test_pre_trend_flags_a_diverging_panel():
    result = analyze_panel(_geo(np.random.default_rng(2), trend=1.0))
    assert result["pre_trend"]["status"] == "failed"
    assert result["pre_trend"]["slope_difference"] == pytest.approx(1.0, abs=0.3)
    assert "pre_trend_violation" in result["risk_flags"]


def test_pre_trend_joint_test_catches_a_one_period_jump():
    panel = _geo(np.random.default_rng(4), n_treated=15, n_control=15, noise=0.5)
    y = panel.outcome.copy()
    y[:15, 2:4] += np.array([4.0, -4.0])  # no linear slope to speak of
    report = analyze_panel(_panel(y, panel.treated))["pre_trend"]
    assert report["joint_p_value"] < 1e-6 and report["status"] == "failed"


def test_pre_trend_joint_test_needs_enough_units():
    report = analyze_panel(_geo(np.random.default_rng(2), 9, 9, pre=6))["pre_trend"]
    assert report["joint_p_value"] is None
    assert report["reason"] is not None


def test_pre_trend_needs_two_periods():
    result = analyze_panel(_geo(np.random.default_rng(2), pre=1))
    assert result["pre_trend"]["status"] == "not_testable"
    assert "pre_trend_untested" in result["risk_flags"]


def _relabel(panel: Panel, labels: list[str]) -> Panel:
    return Panel(panel.units, labels, panel.outcome, panel.treated)


@pytest.mark.parametrize(
    "labels",
    [
        [str(10 * t) for t in range(1, 11)],
        [f"2024-03-{d:02d}T00:00:00" for d in range(1, 11)],
    ],
    ids=["tens", "daily-datetimes"],
)
def test_pre_trend_on_evenly_spaced_labels_is_unchanged(labels):
    """#307: the slope is per average pre-period step, so even spacing reads as before."""
    panel = _geo(np.random.default_rng(2), trend=1.0)
    relabeled = _relabel(panel, labels[:10])
    assert analyze_panel(relabeled)["pre_trend"] == analyze_panel(panel)["pre_trend"]


@pytest.mark.parametrize(
    "labels",
    [
        ["1", "2", "5", "6", "9", "13", "14", "15", "16", "17"],
        [
            "2024-01-01",
            "2024-01-02",
            "2024-01-08",
            "2024-01-09",
            "2024-01-20",
            "2024-01-21",
            "2024-01-22",
            "2024-01-23",
            "2024-01-24",
            "2024-01-25",
        ],
    ],
    ids=["numbers", "dates"],
)
def test_pre_trend_slope_uses_the_spacing_of_uneven_pre_periods(labels):
    """#307: each unit's slope is the OLS slope on elapsed time, in average pre-period steps."""
    from datetime import date

    def elapsed(label: str) -> float:
        if "-" in label:
            return float((date.fromisoformat(label) - date.fromisoformat(labels[0])).days)
        return float(label) - float(labels[0])

    times = np.array([elapsed(label) for label in labels])
    pre = 6
    rng = np.random.default_rng(8)
    n_treated, n_control = 6, 8
    z = np.arange(n_treated + n_control) < n_treated
    d = np.outer(z, np.arange(10) >= pre)
    y = rng.normal(100, 20, (z.size, 1)) + 3.0 * d + rng.standard_normal((z.size, 10))
    y = y + 0.5 * np.outer(z, times)  # a trend in elapsed time, not in period index
    report = analyze_panel(Panel([f"u{i}" for i in range(z.size)], labels, y, d))["pre_trend"]

    step = times[pre - 1] / (pre - 1)
    slopes = np.array([np.polyfit(times[:pre] / step, row[:pre], 1)[0] for row in y])
    assert report["slope_difference"] == pytest.approx(
        slopes[z].mean() - slopes[~z].mean(), rel=1e-9
    )
    assert report["slope_difference"] == pytest.approx(0.5 * step, abs=0.3)
    welch = sps.ttest_ind(slopes[z], slopes[~z], equal_var=False)
    se = abs((slopes[z].mean() - slopes[~z].mean()) / welch.statistic)
    n1, n2 = n_treated, n_control
    df = (1 / n1 + 1 / n2) ** 2 / (1 / (n1 * n1 * (n1 - 1)) + 1 / (n2 * n2 * (n2 - 1)))
    expected = 2 * sps.t.sf(abs(slopes[z].mean() - slopes[~z].mean()) / se, df)
    assert report["slope_p_value"] == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize(
    ("n_treated", "n_control", "pre", "level"),
    [(6, 6, 6, 0.05), (2, 4, 6, 0.05), (8, 8, 4, 0.025)],
    ids=["slope-only", "two-treated-units", "joint-test-halves-the-level"],
)
def test_minimum_detectable_slope_has_the_stated_power(n_treated, n_control, pre, level):
    """#633: scipy's noncentral t gives 80% power at the reported slope, at the level used."""
    panel = _geo(np.random.default_rng(4), n_treated, n_control, pre=pre)
    report = analyze_panel(panel)["pre_trend"]
    slopes = np.polyfit(np.arange(pre), panel.outcome[:, :pre].T, 1)[0]
    welch = sps.ttest_ind(slopes[:n_treated], slopes[n_treated:], equal_var=False)
    se = (slopes[:n_treated].mean() - slopes[n_treated:].mean()) / welch.statistic
    assert report["slope_standard_error"] == pytest.approx(se, rel=1e-9)
    assert report["minimum_detectable_slope_alpha"] == level
    assert report["minimum_detectable_slope_power"] == 0.8

    v1, v2 = 1 / n_treated, 1 / n_control
    df = (v1 + v2) ** 2 / (v1**2 / (n_treated - 1) + v2**2 / (n_control - 1))
    crit = sps.t.ppf(1 - level / 2, df)
    ncp = report["minimum_detectable_slope"] / se
    assert sps.nct.sf(crit, df, ncp) == pytest.approx(0.8, abs=1e-6)  # the far tail is < 1e-6


@pytest.mark.parametrize(
    ("days", "live"),
    [
        ([1, 2, 5, 6, 9, 13, 20, 30, 31, 50], range(6, 10)),
        (list(range(1, 11)), range(3, 5)),
    ],
    ids=["uneven-spacing", "on-then-off"],
)
def test_effect_bias_is_the_shift_a_trend_of_that_size_causes(days, live):
    """#633: add the detectable trend to the treated units and the estimate moves by it."""
    z = np.arange(12) < 6
    d = np.outer(z, np.isin(np.arange(10), live))
    y = np.random.default_rng(6).normal(100, 1, (12, 10))
    units, labels = [f"u{i}" for i in range(12)], [str(day) for day in days]
    before = analyze_panel(Panel(units, labels, y, d))
    report = before["pre_trend"]
    pre = min(live)
    steps = np.array(days) / ((days[pre - 1] - days[0]) / (pre - 1))
    trend = report["minimum_detectable_slope"] * np.outer(z, steps)
    after = analyze_panel(Panel(units, labels, y + trend, d))
    shift = after["effect"]["estimate"] - before["effect"]["estimate"]
    assert report["effect_bias_at_minimum_detectable_slope"] == pytest.approx(abs(shift), rel=1e-9)


def test_detectable_trend_is_null_when_the_slope_test_cannot_say():
    rng = np.random.default_rng(2)
    names = [
        "minimum_detectable_slope",
        "minimum_detectable_slope_power",
        "minimum_detectable_slope_alpha",
        "effect_bias_at_minimum_detectable_slope",
    ]
    for panel, se in [(_geo(rng, pre=1), None), (_switchback(rng), None), (_geo(rng, noise=0), 0)]:
        result = analyze_panel(panel)
        assert [result["pre_trend"][name] for name in names] == [None] * 4
        assert result["pre_trend"]["slope_standard_error"] == se
        assert validate_json_schema(result, get_schema("did-output")) == []
        assert "estimated to miss a linear trend" not in render_did_report(result)


def _days(first: str, n: int, fmt: str) -> list[str]:
    from datetime import date, timedelta

    start = date.fromisoformat(first)
    return [(start + timedelta(days=k)).strftime(fmt) for k in range(n)]


def test_yyyymmdd_labels_are_read_as_dates():
    """#589: 20260131 -> 20260201 is one day, as 2026-01-31 -> 2026-02-01 is, not 70."""
    first = "2024-02-25"
    panel = _geo(np.random.default_rng(2), trend=1.0)
    iso = analyze_panel(_relabel(panel, _days(first, 10, "%Y-%m-%d")))
    compact = analyze_panel(_relabel(panel, _days(first, 10, "%Y%m%d")))
    assert compact["pre_trend"] == iso["pre_trend"] == analyze_panel(panel)["pre_trend"]
    assert compact["panel"]["first_period"] == first.replace("-", "")


@pytest.mark.parametrize(
    "spell",
    [
        lambda labels: [labels[0][:6] + "00", *labels[1:]],  # 20260100 is no date
        lambda labels: [f"{label}.0" for label in labels],  # not 8 digits as written
    ],
    ids=["invalid-date", "decimal-point"],
)
def test_numeric_labels_that_are_not_all_yyyymmdd_dates_stay_numbers(spell):
    """#754 keys numeric periods on their exact value; that holds unless all are dates."""
    panel = _geo(np.random.default_rng(2), trend=1.0)
    days = _days("2026-01-27", 10, "%Y%m%d")  # 20260131 -> 20260201 crosses a month end
    labels = spell(days)
    # The same numbers less 20,000,000: six digits, so certainly read as plain numbers.
    numbers = [str(int(float(label)) - 20_000_000) for label in labels]
    assert (
        analyze_panel(_relabel(panel, labels))["pre_trend"]
        == (analyze_panel(_relabel(panel, numbers))["pre_trend"])
    )
    assert (
        analyze_panel(_relabel(panel, numbers))["pre_trend"]
        != (analyze_panel(_relabel(panel, days))["pre_trend"])
    )


def test_an_invalid_post_period_date_makes_the_pre_periods_plain_numbers():
    """#633: one label that is not a date makes every label a number, wherever it falls."""
    panel = _geo(np.random.default_rng(2), trend=1.0)
    days = _days("2026-01-29", 9, "%Y%m%d")  # the pre-periods cross a month end
    labels = [*days, "20260230"]
    numbers = [str(int(label) - 20_000_000) for label in labels]
    assert (
        analyze_panel(_relabel(panel, labels))["pre_trend"]
        == analyze_panel(_relabel(panel, numbers))["pre_trend"]
    )


def test_noise_free_panel_reports_zero_variance_but_still_judges_the_trend():
    flat = analyze_panel(_geo(np.random.default_rng(0), noise=0.0))
    assert flat["effect"]["estimate"] == pytest.approx(3.0)
    assert flat["effect"]["p_value"] is None and "zero_variance" in flat["risk_flags"]
    assert flat["pre_trend"]["status"] == "passed"
    assert (
        analyze_panel(_geo(np.random.default_rng(0), noise=0.0, trend=1.0))["pre_trend"]["status"]
        == "failed"
    )


@pytest.mark.slow
def test_false_positive_rates_hold_with_few_treated_units():
    # Two treated regions against twelve controls, four pre-periods: the fewest units and the
    # cheapest panel that still exercises the small-cluster correction.
    treated, control, pre = 2, 12, 4
    rng = np.random.default_rng(treated * 100 + control)
    effect = trend = 0
    runs = 2000
    for _ in range(runs):
        panel = _geo(rng, treated, control, pre=pre, effect=0.0)
        walk = np.cumsum(rng.standard_normal(panel.outcome.shape), axis=1)
        result = analyze_panel(_panel(panel.outcome + 0.5 * walk, panel.treated))
        effect += result["effect"]["significant"]
        trend += result["pre_trend"]["status"] == "failed"
    assert effect / runs < 0.065
    assert trend / runs < 0.07


@pytest.mark.slow
def test_switchback_false_positive_rate_holds():
    rng = np.random.default_rng(11)
    hits = sum(
        analyze_panel(_switchback(rng, effect=0.0))["effect"]["significant"] for _ in range(2000)
    )
    assert hits / 2000 < 0.07


def _without(panel: Panel, unit: str) -> Panel:
    keep = [i for i, name in enumerate(panel.units) if name != unit]
    names = [panel.units[i] for i in keep]
    return Panel(names, panel.periods, panel.outcome[keep], panel.treated[keep])


def _statsmodels_twfe(panel: Panel) -> float:
    """The treatment coefficient of an OLS on unit and period dummies, fitted by statsmodels."""
    n, t = panel.outcome.shape
    x = np.column_stack(
        [
            panel.treated.ravel().astype(float),
            np.repeat(np.eye(n), t, axis=0),
            np.tile(np.eye(t), (n, 1))[:, 1:],
        ]
    )
    return float(OLS(panel.outcome.ravel(), x).fit().params[0])


def _geo_example() -> Panel:
    with open(GEO_CSV, newline="") as handle:
        rows = list(csv.DictReader(handle))
    columns = {"unit": "region", "period": "week", "outcome": "sales", "treated": "live"}
    return build_panel(rows, columns)


def _repeated_schedules(panel: Panel) -> Panel:
    """Each switchback schedule twice, the copies in other positions, with fresh outcomes."""
    order = [0, 1, 2, 3, 2, 0, 3, 1]
    noise = np.random.default_rng(11).standard_normal((len(order), len(panel.periods)))
    return _panel(panel.outcome[order] + noise, panel.treated[order])


@pytest.mark.parametrize(
    "panel",
    [
        _geo(np.random.default_rng(3), n_treated=3, n_control=5),
        _repeated_schedules(_switchback(np.random.default_rng(5), n=4)),
    ],
    ids=["geo", "switchback-repeated-schedules"],
)
def test_each_refit_matches_statsmodels_on_the_reduced_panel(panel):
    alpha = 0.1
    loo = analyze_panel(panel, alpha=alpha)["leave_one_out"]
    assert loo["n_refits"] + len(loo["skipped_units"]) == len(panel.units)
    assert [refit["unit"] for refit in loo["refits"]] == [
        unit for unit in panel.units if unit not in loo["skipped_units"]
    ]
    for refit in loo["refits"]:
        reduced = _without(panel, refit["unit"])
        assert refit["estimate"] == pytest.approx(_statsmodels_twfe(reduced), rel=1e-9)
        beta, se, df = _dense_cr2(reduced)
        assert refit["standard_error"] == pytest.approx(se, rel=1e-8)
        assert refit["df"] == pytest.approx(df, rel=1e-8)
        assert refit["p_value"] == pytest.approx(2 * sps.t.sf(abs(beta / se), df), rel=1e-6)
        half = sps.t.ppf(1 - alpha / 2, df) * se
        assert refit["ci_low"] == pytest.approx(beta - half, rel=1e-8)
        assert refit["ci_high"] == pytest.approx(beta + half, rel=1e-8)
        assert refit["significant"] == (refit["p_value"] < alpha)
        if panel.treated[:, 0].any():
            continue
        # One treatment window: CR2 is the unpooled two-sample standard error of unit changes.
        ever = reduced.treated.any(axis=1)
        start = int(np.argmax(reduced.treated[ever][0]))
        change = reduced.outcome[:, start:].mean(axis=1) - reduced.outcome[:, :start].mean(axis=1)
        compare = CompareMeans.from_data(change[ever], change[~ever])
        assert refit["standard_error"] == pytest.approx(compare.std_meandiff_separatevar)


def test_leave_one_out_visits_every_unit_when_unique_returns_a_column_inverse(monkeypatch):
    # NumPy 2.0.0 gives np.unique(axis=0, return_inverse=True) an (n, 1) inverse. Sorting that
    # as it is visits unit 0 every time and reports every other unit as skipped (PR #280).
    panel = _geo_example()
    expected = analyze_panel(panel)["leave_one_out"]
    unique = np.unique

    def numpy_200_unique(*args, **kwargs):
        result = unique(*args, **kwargs)
        if kwargs.get("return_inverse") and kwargs.get("axis") is not None:
            return result[0], result[1].reshape(-1, 1)
        return result

    monkeypatch.setattr(np, "unique", numpy_200_unique)
    assert analyze_panel(panel)["leave_one_out"] == expected


def test_leave_one_out_memory_does_not_grow_with_the_number_of_schedules():
    # A random switchback gives nearly every unit its own schedule. Holding the weights of every
    # schedule kept one (N-1) x T matrix per unit, about 140 panels' worth here (PR #280 review).
    panel = _switchback(np.random.default_rng(91), n=120, t=20)
    assert len(np.unique(panel.treated, axis=0)) == len(panel.units)
    tracemalloc.start()
    try:
        analyze_panel(panel)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 30 * panel.outcome.nbytes


def test_leave_one_out_on_the_example_panel():
    result = analyze_panel(_geo_example())
    loo = result["leave_one_out"]
    assert validate_json_schema(result, get_schema("did-output")) == []
    assert loo["n_refits"] == 12 and loo["skipped_units"] == []
    estimates = [refit["estimate"] for refit in loo["refits"]]
    assert (loo["estimate_min"], loo["estimate_max"]) == (min(estimates), max(estimates))
    assert loo["estimate_min"] == pytest.approx(7.4598, abs=1e-4)
    assert loo["estimate_max"] == pytest.approx(8.1596, abs=1e-4)
    shifts = {
        refit["unit"]: abs(refit["estimate"] - result["effect"]["estimate"])
        for refit in loo["refits"]
    }
    assert loo["most_influential_unit"] == max(shifts, key=shifts.__getitem__) == "dover"
    assert loo["estimate_without_most_influential"] == loo["estimate_max"]
    assert not loo["sign_changes"] and not loo["significance_changes"]
    assert loo["overturning_units"] == [] and result["risk_flags"] == []


def _one_unit_driven(shock: float) -> Panel:
    """Five treated and eight untreated units, where treated unit ``big`` has a local event."""
    change = np.array([shock, 0.2, 0.1, 0.15, 0.15, -0.2, 0.1, -0.1, 0.2, 0.0, -0.05, 0.05, 0.1])
    n = change.size
    after = np.arange(6) >= 4
    period = np.array([0.0, 0.5, -0.2, 0.3, 1.0, 0.7])
    wobble = np.outer(np.cos(np.arange(n)), [0.1, -0.1, 0.05, -0.05, 0.0, 0.0])
    y = 100 + 10 * np.arange(n)[:, None] + period + np.outer(change, after) + wobble
    d = np.outer(np.arange(n) < 5, after)
    units = ["big", *(f"u{i}" for i in range(1, n))]
    return Panel(units, [str(t + 1) for t in range(6)], y, d)


def test_leave_one_out_finds_the_unit_that_drives_the_estimate():
    result = analyze_panel(_one_unit_driven(shock=2.0))
    effect, loo = result["effect"], result["leave_one_out"]
    # The other treated units change by 0.15 on average and the untreated by 0.0125, so the
    # effect without "big" is 0.1375; its change of 2 pulls the estimate up to 0.5075.
    assert effect["estimate"] == pytest.approx(0.5075)
    assert loo["most_influential_unit"] == "big"
    assert loo["estimate_without_most_influential"] == pytest.approx(0.1375)
    assert loo["estimate_min"] == pytest.approx(0.1375)
    # The shock widens the interval as much as it moves the estimate, so the full panel is
    # inconclusive while the panel without "big" is significant.
    without_big = loo["refits"][0]
    assert not effect["significant"] and without_big["significant"]
    assert loo["significance_changes"] and not loo["sign_changes"]
    # The conclusion hinges on one unit in this direction too (#310): the full estimate
    # lies outside the interval without "big", so "big" is named and the result flagged.
    assert not without_big["ci_low"] <= effect["estimate"] <= without_big["ci_high"]
    assert loo["overturning_units"] == ["big"] and "influential_unit" in result["risk_flags"]
    assert "without `big` the estimate becomes significant" in render_did_report(result)


def test_an_outlier_that_masks_a_real_effect_is_flagged():
    # #310: a real effect of 8, hidden by a -60 local event in one treated unit.
    base = _geo(
        np.random.default_rng(0), n_treated=10, n_control=10, pre=1, post=1, effect=8.0, noise=3.0
    )
    outcome = base.outcome.copy()
    outcome[9, 1] -= 60.0
    result = analyze_panel(_panel(outcome, base.treated))
    effect, loo = result["effect"], result["leave_one_out"]
    assert validate_json_schema(result, get_schema("did-output")) == []
    assert not effect["significant"]
    assert loo["overturning_units"] == ["u9"] and "influential_unit" in result["risk_flags"]
    assert "without `u9` the estimate becomes significant" in render_did_report(result)


def test_a_borderline_null_that_one_refit_tips_over_alpha_is_not_flagged():
    # No true effect: dropping one ordinary unit nudges p below alpha, but that refit's
    # interval still contains the full-panel estimate, so the result does not rest on it.
    result = analyze_panel(_geo(np.random.default_rng(2), effect=0.0))
    effect, loo = result["effect"], result["leave_one_out"]
    significant = [refit for refit in loo["refits"] if refit["significant"]]
    assert not effect["significant"] and [refit["unit"] for refit in significant] == ["u10"]
    assert significant[0]["ci_low"] <= effect["estimate"] <= significant[0]["ci_high"]
    assert loo["overturning_units"] == [] and "influential_unit" not in result["risk_flags"]


def test_a_significant_result_that_rests_on_one_unit_is_flagged():
    base = _geo(np.random.default_rng(40), effect=1.0)
    outcome = base.outcome.copy()
    outcome[0, 6:] += 4.0  # a local event in one treated region after launch
    result = analyze_panel(_panel(outcome, base.treated))
    effect, loo = result["effect"], result["leave_one_out"]
    assert validate_json_schema(result, get_schema("did-output")) == []
    assert effect["significant"] and "influential_unit" in result["risk_flags"]
    assert loo["most_influential_unit"] == "u0" and loo["overturning_units"] == ["u6"]
    margin = effect["ci_high"] - effect["estimate"]
    for refit in loo["refits"]:
        overturned = not refit["significant"] and abs(refit["estimate"]) < margin
        assert overturned == (refit["unit"] == "u6")
    # Without u0 the estimate falls but so does its standard error: the result still stands.
    assert loo["refits"][0]["significant"]
    assert "the result rests on one unit: without `u6` the estimate" in render_did_report(result)


def test_several_units_that_each_overturn_the_result_are_named_as_alternatives():
    outcome = np.array(
        [
            [77.8013, 75.3834, 76.7672, 75.6223],
            [73.4308, 79.5162, 83.8410, 80.7145],
            [77.3750, 78.3321, 79.3702, 80.3928],
            [94.5805, 92.7406, 92.1947, 93.4184],
            [135.4312, 131.8972, 139.8539, 141.9494],
            [61.9726, 74.7133, 72.6906, 71.4554],
            [118.2200, 123.2487, 125.3435, 126.8899],
            [124.0469, 131.7734, 135.0980, 137.4856],
            [96.8643, 101.2604, 104.5148, 101.7376],
            [89.5969, 90.4146, 92.9778, 95.3050],
        ]
    )
    treated = np.outer(np.arange(10) < 5, np.arange(4) >= 1)
    result = analyze_panel(_panel(outcome, treated))
    loo = result["leave_one_out"]
    assert result["effect"]["significant"]
    assert loo["overturning_units"] == ["u0", "u3", "u5", "u7"]
    by_unit = {refit["unit"]: refit for refit in loo["refits"]}
    assert not any(by_unit[unit]["significant"] for unit in loo["overturning_units"])
    report = render_did_report(result)
    assert "rests on one unit" not in report
    assert "without any one of `u0`, `u3`, `u5` or `u7` the estimate is no longer" in report


def test_losing_a_cluster_alone_does_not_flag_the_result():
    # Three treated units: dropping any one leaves two and a much wider interval, but the
    # estimates without each unit stay well away from zero.
    result = analyze_panel(_geo(np.random.default_rng(1), n_treated=3, effect=3.0, noise=1.0))
    loo = result["leave_one_out"]
    assert result["effect"]["significant"]
    margin = result["effect"]["ci_high"] - result["effect"]["estimate"]
    assert all(abs(refit["estimate"]) > margin for refit in loo["refits"])
    assert loo["overturning_units"] == [] and "influential_unit" not in result["risk_flags"]


def test_one_unit_moves_a_common_timing_estimate_by_at_most_one_standard_error():
    rng = np.random.default_rng(0)
    panel = _geo(rng, n_treated=int(rng.integers(3, 7)), n_control=int(rng.integers(3, 7)))
    outcome = panel.outcome.copy()
    outcome[rng.integers(len(panel.units)), 6:] += rng.normal(0, 20)  # any one unit's shock
    result = analyze_panel(_panel(outcome, panel.treated), alpha=0.3)
    effect, refits = result["effect"], result["leave_one_out"]["refits"]
    for refit in refits:
        assert abs(refit["estimate"] - effect["estimate"]) <= effect["standard_error"] * (1 + 1e-9)
        assert effect["ci_low"] <= refit["estimate"] <= effect["ci_high"]
    assert not (effect["significant"] and result["leave_one_out"]["sign_changes"])


def test_a_move_to_or_from_zero_is_not_a_sign_change():
    change = np.array([1.0, -1.0, 0.0, 0.0, 0.0, 0.0])
    treated = np.zeros((6, 2), dtype=bool)
    treated[:3, 1] = True
    noise = np.array([0.0, 0.0, 0.0, 0.1, -0.1, 0.0])
    result = analyze_panel(_panel(np.column_stack([np.zeros(6), change + noise]), treated))
    assert result["effect"]["estimate"] == pytest.approx(0.0, abs=1e-12)
    assert not result["leave_one_out"]["sign_changes"]


def test_a_sign_change_is_found_at_any_scale():
    change = np.array([5.0, -1.0, -2.0, 0.0, 0.0])
    treated = np.zeros((5, 2), dtype=bool)
    treated[:3, 1] = True
    result = analyze_panel(_panel(np.column_stack([np.zeros(5), change]), treated))
    loo = result["leave_one_out"]
    assert result["effect"]["estimate"] == pytest.approx(2 / 3)
    assert loo["refits"][0]["estimate"] == pytest.approx(-3 / 2)
    assert loo["sign_changes"]


def test_units_that_cannot_be_dropped_are_skipped():
    panel = _geo(np.random.default_rng(4), n_treated=2, n_control=4)
    loo = analyze_panel(panel)["leave_one_out"]
    assert loo["skipped_units"] == ["u0", "u1"]
    assert [refit["unit"] for refit in loo["refits"]] == ["u2", "u3", "u4", "u5"]

    result = analyze_panel(_geo(np.random.default_rng(4), n_treated=2, n_control=2))
    assert validate_json_schema(result, get_schema("did-output")) == []
    loo = result["leave_one_out"]
    assert loo["n_refits"] == 0 and loo["skipped_units"] == ["u0", "u1", "u2", "u3"]
    assert loo["estimate_min"] is None and loo["most_influential_unit"] is None
    assert not loo["sign_changes"] and not loo["significance_changes"]
    assert "influential_unit" not in result["risk_flags"]
    assert "- Refits: 0 (skipped: `u0`, `u1`, `u2`, `u3`)" in render_did_report(result)


def _rows(panel: Panel, dates: bool = False) -> list[dict[str, object]]:
    return [
        {
            "unit": unit,
            "period": f"2026-01-{int(period):02d}" if dates else period,
            "outcome": repr(float(panel.outcome[i, j])),
            "treated": int(panel.treated[i, j]),
        }
        for j, period in reversed(list(enumerate(panel.periods)))
        for i, unit in enumerate(panel.units)
    ]


def test_rows_in_any_order_build_the_same_panel():
    panel = _geo(np.random.default_rng(6), pre=8, post=4)
    built = build_panel(_rows(panel, dates=True), HEADERS)
    assert analyze_panel(built)["effect"] == analyze_panel(panel)["effect"]
    assert built.periods == sorted(built.periods)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda r: r[:-1], "unbalanced"),
        (lambda r: [*r, r[0]], "more than one row"),
        (lambda r: [{**r[0], "treated": "maybe"}, *r[1:]], "'treated' must be 0 or 1"),
        (lambda r: [{"unit": "a"}], "missing column"),
    ],
)
def test_bad_rows_are_rejected(change, message):
    rows = _rows(_geo(np.random.default_rng(6)))
    with pytest.raises(ValueError, match=message):
        build_panel(change(rows), HEADERS)


def test_treated_that_only_rounds_to_binary_is_rejected():
    rows = _rows(_geo(np.random.default_rng(6)))
    with pytest.raises(ValueError, match="'treated' must be 0 or 1"):
        build_panel([{**rows[0], "treated": "1.0000000000000001"}, *rows[1:]], HEADERS)


def test_treated_written_as_an_exact_decimal_is_accepted():
    panel = _geo(np.random.default_rng(6))
    rows = [{**r, "treated": "1.000" if r["treated"] else "0.0"} for r in _rows(panel)]
    assert np.array_equal(build_panel(rows, HEADERS).treated, panel.treated)


def _design_error(treated: list[list[int]], message: str) -> None:
    d = np.array(treated, dtype=bool)
    y = np.random.default_rng(0).standard_normal(d.shape)
    with pytest.raises(ValueError, match=message):
        analyze_panel(_panel(y, d))


def test_unsupported_designs_are_rejected():
    off = [0, 0, 0, 0]
    _design_error(
        [[0, 1, 1, 1], [0, 0, 1, 1], off, off],
        "Staggered.*--comparison-group.*See 'Staggered rollouts'",
    )
    _design_error([off] * 4, "No row is treated")
    _design_error(
        [[1] * 4, [1] * 4, off, off],
        "never changes within a unit, so there is no before/after contrast. If the test "
        "started in the first period, add periods from before launch",
    )
    _design_error([[0, 0, 1, 1]] * 4, "same 'treated' schedule.*One market randomized over time")
    _design_error([[0, 0, 1, 1], off, off, off], "alone determines.*synthetic control")
    _design_error(
        [[0, 0, 1, 1], [0, 0, 1, 1], [0, 0, 1, 1], off],
        "Unit 'u3' is the only never-treated unit.*add more untreated units as controls",
    )
    _design_error(
        [[0, 0, 1, 1], [0, 0, 1, 1], off], "at least 4 units.*One market randomized over time"
    )


def _write_csv(path, rows, headers=("unit", "period", "outcome", "treated")):
    lines = [",".join(headers)] + [",".join(str(r[k]) for k in PANEL_ROLES) for r in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_cli_reads_mapped_csv_stdin_and_xlsx(tmp_path):
    from openpyxl import Workbook

    rows = _rows(_geo(np.random.default_rng(8)))
    names = ("region", "week", "sales", "live")
    path = tmp_path / "panel.csv"
    _write_csv(path, rows, names)
    mapping = "unit=region,period=week,outcome=sales,treated=live"
    result = invoke_ok("did", str(path), "--columns", mapping)
    assert validate_json_schema(result, get_schema("did-output")) == []
    assert invoke_ok("did", "-", "--columns", mapping, stdin=path.read_text()) == result

    book = Workbook()
    sheet = book.active
    sheet.title = "Panel"
    sheet.append(list(PANEL_ROLES))
    for row in rows:
        sheet.append(
            [row["unit"], int(str(row["period"])), float(str(row["outcome"])), row["treated"]]
        )
    book.save(tmp_path / "panel.xlsx")
    from_xlsx = invoke_ok("did", str(tmp_path / "panel.xlsx"), "--sheet", "Panel")
    # openpyxl stores 16 significant digits.
    assert from_xlsx["effect"]["estimate"] == pytest.approx(result["effect"]["estimate"], rel=1e-12)


@pytest.mark.parametrize(
    ("args", "code", "message"),
    [
        (["--alpha", "2"], 1, "--alpha"),
        (["--columns", "unit=nope"], 2, "nope"),
    ],
)
def test_cli_errors(tmp_path, args, code, message):
    path = tmp_path / "panel.csv"
    _write_csv(path, _rows(_geo(np.random.default_rng(8))))
    res = run_cli("did", str(path), *args)
    assert res.exit_code == code and message in res.output


def test_pathological_leave_one_out_is_refused_before_any_fit():
    # 3,201^2 x 100 cells: one refit per unit, whether the units share a schedule or not.
    panel = _geo(np.random.default_rng(0), n_treated=1600, n_control=1601, pre=50, post=50)
    for run in (analyze_panel, validate_panel):
        with pytest.raises(ValueError, match=r"1,024,640,100 cells in all\), over the limit"):
            run(panel)


def test_cli_exits_1_when_the_panel_is_over_the_leave_one_out_limit(monkeypatch):
    monkeypatch.setattr("abwise.did.MAX_LEAVE_ONE_OUT_CELLS", 100)
    for extra in ([], ["--validate-only"]):
        res = run_cli(*GEO_ARGS, *extra)
        assert res.exit_code == 1
        assert "leave-one-out" in res.output and "Traceback" not in res.output


def test_staggered_rollback_is_rejected_but_a_crossover_is_not():
    off, on = [0, 0, 0, 0], [1, 1, 1, 1]
    _design_error([[1, 0, 0, 0], [1, 1, 0, 0], off, off], "Staggered")
    _design_error([[1, 1, 0, 0], [1, 1, 1, 0], on, off], "Staggered")
    crossover = np.array([[0, 1], [0, 1], [1, 0], [1, 0]], dtype=bool)
    y = np.random.default_rng(0).standard_normal(crossover.shape)
    result = analyze_panel(_panel(y, crossover))
    assert result["design"] == "switchback"
    assert result["panel"]["negative_weight_share"] == 0.0


@pytest.mark.parametrize("rollback", [False, True], ids=["rollout", "rollback"])
def test_staggered_rollout_with_one_glitch_is_rejected_naming_the_unit(rollback):
    # Two units launch in period 2, four in period 4, four never do; u0 drops out in period 7,
    # as an outage or a data glitch would give. The extra switch must not make it a switchback.
    off = [0] * 8
    early, late = [0, 1, 1, 1, 1, 1, 1, 1], [0, 0, 0, 1, 1, 1, 1, 1]
    glitch = [0, 1, 1, 1, 1, 1, 0, 1]
    treated = np.array([glitch, early, late, late, late, late, off, off, off, off])
    if rollback:  # the mirror: units stop treatment once, at different times
        treated[:6] = 1 - treated[:6]
    _design_error(
        treated.tolist(),
        r"Staggered adoption or rollback is not supported.*'2', '4'.*'u0' switches more than once",
    )


def test_staggered_rollout_with_an_outage_across_the_early_cohort_is_rejected():
    # Both pilot units launch in period 2 and drop out in period 8, so neither switches once.
    pilot, late = [0, 1, 1, 1, 1, 1, 1, 0], [0, 0, 0, 0, 0, 1, 1, 1]
    _design_error([pilot, pilot, *[late] * 3, *[[0] * 8] * 4], "Staggered.*'u0' and 'u1'")


def test_always_treated_units_with_one_cohort_and_an_outage_are_rejected():
    late, outage = [0, 0, 0, 1, 1, 1, 1, 1], [0, 0, 0, 1, 1, 0, 1, 1]
    _design_error([*[[1] * 8] * 2, outage, *[late] * 3, *[[0] * 8] * 4], "Staggered.*'u2'")


def test_unequal_groups_taking_turns_are_a_switchback():
    first, second = [0, 1, 1, 1, 0, 0, 0], [0, 0, 0, 0, 1, 1, 1]
    d = np.array([*[first] * 2, *[second] * 4, *[[0] * 7] * 2], dtype=bool)
    y = np.random.default_rng(0).standard_normal(d.shape)
    assert analyze_panel(_panel(y, d))["design"] == "switchback"


@pytest.mark.parametrize(
    "treated",
    [
        # Units toggle every period on shifted schedules; u0 switches once.
        [[0, 0, 0, 1, 1, 1], *([[0, 1, 0, 1, 0, 1], [1, 0, 1, 0, 1, 0]] * 3)],
        # A crossover: units switch once at the same time; u0 switches back and forth.
        [[0, 1, 0, 1, 0, 1], *([[0, 0, 0, 1, 1, 1], [1, 1, 1, 0, 0, 0]] * 3)],
        # Most units switch once at differing times, but split between on and off, as in a
        # short randomized switchback; u0 toggles.
        [[0, 1, 0], [0, 0, 1], [0, 1, 1], [1, 0, 0], [1, 1, 0], [0, 0, 1], [1, 0, 0]],
    ],
    ids=["toggling", "crossover", "short-random"],
)
def test_a_switchback_with_one_irregular_unit_is_not_rejected(treated):
    d = np.array(treated, dtype=bool)
    y = np.random.default_rng(0).standard_normal(d.shape)
    assert analyze_panel(_panel(y, d))["design"] == "switchback"


def test_irregular_switchback_flags_negative_weights():
    starts = [1, 1, 3, 3, 5, 5, 8, 8]
    d = np.array([[t >= s for t in range(8)] for s in starts])
    for i, s in enumerate(starts[:6]):
        d[i, s + 1] = False  # every launched unit pauses once, so none switches only once
    y = np.random.default_rng(0).standard_normal(d.shape)
    result = analyze_panel(_panel(y, d))
    assert result["panel"]["negative_weight_share"] > 0.05
    assert "negative_weights" in result["risk_flags"]


def test_many_periods_do_not_build_a_period_by_period_matrix():
    panel = _switchback(np.random.default_rng(0), n=4, t=20_000)
    tracemalloc.start()
    analyze_panel(panel)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 100e6


def test_constant_never_treated_unit_does_not_null_relative_lift():
    # #530: a huge constant never-treated unit cancels from the unit fixed effects and never enters
    # treated_mean, so it must not push the positive counterfactual below the relative_lift floor.
    treated = np.array([[0, 1], [0, 1], [0, 0], [0, 0]], dtype=bool)
    outcome = np.array([[0.0, 10.0], [0.0, 12.0], [0.0, 1.0], [1e14, 1e14]])
    zero = np.array([[0.0, 10.0], [0.0, 12.0], [0.0, 1.0], [0.0, 0.0]])
    effect = analyze_panel(_panel(outcome, treated))["effect"]
    expected = analyze_panel(_panel(zero, treated))["effect"]
    assert effect["estimate"] == pytest.approx(10.5)
    assert effect["treated_mean"] == pytest.approx(11.0)
    assert effect["counterfactual_mean"] == pytest.approx(0.5)
    assert effect["relative_lift"] == pytest.approx(21.0)
    assert effect["relative_lift"] == pytest.approx(expected["relative_lift"], rel=1e-12)


@pytest.mark.parametrize(
    ("outcome", "treated"),
    [
        # Exact zero counterfactual.
        (
            np.array([[0.0, 10.0], [0.0, 12.0], [0.0, 0.0], [0.0, 0.0]]),
            np.array([[0, 1], [0, 1], [0, 0], [0, 0]], dtype=bool),
        ),
        # Cancellation inside treated_mean with zero estimate (float noise around 0).
        (
            np.array(
                [
                    [100.3, 100.3],
                    [-100.0, -100.0],
                    [-0.2, -0.2],
                    [-0.1, -0.1],
                    [0.0, 0.0],
                    [0.0, 0.0],
                ]
            ),
            np.array([[0, 1], [0, 1], [0, 1], [0, 1], [0, 0], [0, 0]], dtype=bool),
        ),
    ],
    ids=["exact-zero", "treated-cancellation"],
)
def test_zero_counterfactual_still_nulls_relative_lift(outcome, treated):
    assert analyze_panel(_panel(outcome, treated))["effect"]["relative_lift"] is None


def test_constant_control_baseline_does_not_corrupt_pre_trend():
    # #529: a constant control-unit baseline cancels in y = raw - raw[:, :1] and must not inflate
    # the pre-trend rounding floor above a real nonzero sampling SE.
    treated = np.array([[0, 0, 1], [0, 0, 1], [0, 0, 0], [0, 0, 0]], dtype=bool)
    outcome = np.array(
        [
            [0.0, 3.0, 8.0],
            [0.0, 4.0, 10.0],
            [1e16, 1e16, 1e16],
            [0.0, 1.0, 1.0],
        ]
    )
    zero = outcome.copy()
    zero[2] = 0.0
    result = analyze_panel(_panel(outcome, treated))
    expected = analyze_panel(_panel(zero, treated))
    pre_trend = result["pre_trend"]
    reference_p = 2.0 * sps.t.sf(3.0 / math.sqrt(0.5), 2.0)
    assert pre_trend["slope_difference"] == pytest.approx(3.0)
    assert pre_trend["slope_p_value"] == pytest.approx(reference_p, rel=1e-12)
    assert pre_trend["p_value"] == pytest.approx(reference_p, rel=1e-12)
    assert pre_trend["status"] == "passed"
    assert "pre_trend_violation" not in result["risk_flags"]
    assert pre_trend == expected["pre_trend"]


def test_constant_control_baseline_does_not_disable_pre_trend_joint_test():
    base = _geo(np.random.default_rng(12), n_treated=5, n_control=5, pre=3, post=1, noise=0.5)
    outcome = base.outcome.copy()
    outcome[-1, :] = 1e16
    zero = base.outcome.copy()
    zero[-1, :] = 0.0
    shifted = analyze_panel(_panel(outcome, base.treated))["pre_trend"]
    expected = analyze_panel(_panel(zero, base.treated))["pre_trend"]
    assert shifted["joint_p_value"] is not None
    assert shifted["joint_p_value"] == pytest.approx(expected["joint_p_value"], rel=1e-12)
    assert shifted["slope_p_value"] == pytest.approx(expected["slope_p_value"], rel=1e-12)
    assert shifted["p_value"] == pytest.approx(expected["p_value"], rel=1e-12)


def test_pre_trend_zero_variance_cases_remain_guarded():
    treated = np.array([[0, 0, 1], [0, 0, 1], [0, 0, 0], [0, 0, 0]], dtype=bool)
    flat = np.array([[1.0, 1.0, 5.0], [2.0, 2.0, 6.0], [1e16, 1e16, 1e16], [0.0, 0.0, 0.0]])
    assert validate_panel(_panel(flat, treated))["pre_trend"]["slope_p_value"] == 1.0

    parallel = np.array([[0.0, 2.0, 5.0], [1.0, 3.0, 6.0], [0.0, 2.0, 2.0], [5.0, 7.0, 7.0]])
    assert validate_panel(_panel(parallel, treated))["pre_trend"]["slope_p_value"] == 1.0

    diverging = np.array([[0.0, 2.0, 5.0], [1.0, 3.0, 6.0], [0.0, 0.0, 0.0], [5.0, 5.0, 5.0]])
    diverging_report = validate_panel(_panel(diverging, treated))["pre_trend"]
    assert diverging_report["slope_p_value"] == 0.0
    assert diverging_report["status"] == "failed"


SHARED_KEYS = ("schema_version", "method", "design", "alpha", "panel", "pre_trend")


@pytest.mark.parametrize(
    "panel",
    [
        _geo(np.random.default_rng(2), trend=1.0),
        _switchback(np.random.default_rng(7)),
    ],
    ids=["pre-trend-failed", "switchback"],
)
def test_validate_agrees_with_the_analysis_without_estimating(panel):
    checked, full = validate_panel(panel, alpha=0.1), analyze_panel(panel, alpha=0.1)
    assert validate_json_schema(checked, get_schema("did-validate-output")) == []
    assert checked["valid"] is True and "effect" not in checked
    assert {k: checked[k] for k in SHARED_KEYS} == {k: full[k] for k in SHARED_KEYS}
    assert checked["risk_flags"] == full["risk_flags"]


@pytest.mark.parametrize(
    "outcome",
    [
        lambda i, t: np.zeros((i.size, t.size)),
        lambda i, t: 1e9 + 0.1 * i[:, None] + 0.7 * t[None, :],
    ],
    ids=["zero", "additive-on-a-huge-offset"],
)
def test_validate_flags_an_outcome_with_nothing_left_to_explain(outcome):
    treated = _geo(np.random.default_rng(0)).treated
    panel = _panel(outcome(np.arange(14.0), np.arange(10.0)), treated)
    assert "zero_variance" in validate_panel(panel)["risk_flags"]
    assert "zero_variance" in analyze_panel(panel)["risk_flags"]


def test_validate_does_not_call_real_noise_zero_variance():
    panel = _geo(np.random.default_rng(10))
    shifted = _panel(panel.outcome + 1e14, panel.treated)
    assert "zero_variance" not in validate_panel(shifted)["risk_flags"]


def test_unusable_outcomes_are_rejected():
    panel = _geo(np.random.default_rng(0))
    panel.outcome[0, 0] = math.nan
    with pytest.raises(ValueError, match="finite"):
        analyze_panel(panel)


def test_cli_validate_only_exits_zero_on_a_valid_panel(tmp_path):
    panel = _geo(np.random.default_rng(2), trend=1.0)
    path = tmp_path / "panel.csv"
    _write_csv(path, _rows(panel))
    result = invoke_ok("did", str(path), "--validate-only")
    assert validate_json_schema(result, get_schema("did-validate-output")) == []
    assert "effect" not in result
    assert "pre_trend_violation" in result["risk_flags"]


def test_cli_validate_only_exits_one_on_a_bad_panel(tmp_path):
    path = tmp_path / "panel.csv"
    _write_csv(path, _rows(_geo(np.random.default_rng(8)))[:-1])
    out = tmp_path / "check.json"
    res = run_cli("did", str(path), "--validate-only", "--output", str(out))
    assert res.exit_code == 1 and "unbalanced" in res.output
    assert isinstance(res.exception, SystemExit) and not out.exists()


SECTIONS = (
    "Executive Summary",
    "Panel Summary",
    "Treatment Effect",
    "Pre-Trend Check",
    "Leave-One-Unit-Out",
)


def _status(report: str) -> str:
    return next(line for line in report.splitlines() if line.startswith("- **Status**"))


def _assert_report_shape(report: str) -> None:
    assert report.startswith("# Difference-in-Differences Report\n\n## Executive Summary\n")
    headings = [line[3:] for line in report.splitlines() if line.startswith("## ")]
    assert headings == [*SECTIONS, "Risk Flags"]
    assert report.endswith("\n") and "None%" not in report and "nan" not in report.split()


def test_report_leads_with_a_pre_trend_violation():
    report = render_did_report(analyze_panel(_geo(np.random.default_rng(2), trend=1.0)))
    _assert_report_shape(report)
    status = _status(report)
    assert status.startswith("- **Status**: Warning") and "`pre_trend_violation`" in status
    assert "significant" not in status  # no verdict on an estimate that cannot be trusted
    assert "- Status: `failed`" in report and "- `pre_trend_violation`: " in report


def test_cli_report_beside_json_on_disk_and_stdout(tmp_path):
    out, report = tmp_path / "did.json", tmp_path / "did.md"
    both = run_cli(*GEO_ARGS, "--output", str(out), "--report", str(report))
    assert both.exit_code == 0 and both.output == "", both.output
    result = json.loads(out.read_text())
    assert validate_json_schema(result, get_schema("did-output")) == []
    assert report.read_text() == render_did_report(result)
    effect_section = report.read_text().split("## Treatment Effect")[1].split("## ")[0]
    assert "is estimated to miss a linear trend of 1.98" in effect_section
    assert "bias this estimate by 9.9" in effect_section

    to_stdout = run_cli(*GEO_ARGS, "--output", str(out), "--report", "-")
    assert to_stdout.exit_code == 0 and to_stdout.output == report.read_text()

    report.unlink()
    assert invoke_ok(*GEO_ARGS, "--report", str(report)) == result and report.exists()


def test_cli_text_prints_the_report_in_place_of_json(tmp_path):
    res = run_cli(*GEO_ARGS, "--text", cwd=tmp_path)
    assert res.exit_code == 0, res.output
    assert res.stdout.startswith("# ") and res.stdout.endswith("\n")
    out = tmp_path / "did.json"
    assert run_cli(*GEO_ARGS, "--output", str(out), cwd=tmp_path).exit_code == 0
    assert res.stdout == render_did_report(json.loads(out.read_text()))


@pytest.mark.parametrize(
    "extra",
    [
        ["--output", "did.json"],
        ["--validate-only"],
    ],
)
def test_cli_text_rejects_other_outputs_and_validate_only(tmp_path, extra):
    res = run_cli(*GEO_ARGS, "--text", *extra, cwd=tmp_path)
    assert res.exit_code == 2 and "--text" in res.output, res.output
    assert not list(tmp_path.iterdir())


def test_cli_report_to_stdout_cannot_collide_with_json(tmp_path):
    res = run_cli(*GEO_ARGS, "--report", "-", cwd=tmp_path)
    assert res.exit_code == 2 and "would collide with JSON output" in res.output, res.output
    assert not list(tmp_path.iterdir())


def _alternating_switchback_rows(order: list[int], days: int) -> list[dict[str, str]]:
    return [
        {
            "unit": f"c{i}",
            "period": str(t + 1),
            "outcome": str(100 + (i * 13 + t * 7) % 11),
            "treated": str((t + i) % 2),
        }
        for i in order
        for t in range(days)
    ]


@pytest.mark.parametrize("days", [14, 19, 27])
def test_few_clusters_does_not_depend_on_row_order(days):
    # 3 vs 3 cities alternating daily: the Bell-McCaffrey df is exactly 4, which rounding put on
    # either side of the threshold depending on row order (#564).
    results = [
        analyze_panel(build_panel(_alternating_switchback_rows(order, days), HEADERS))
        for order in ([0, 1, 2, 3, 4, 5], [0, 2, 4, 1, 3, 5])
    ]
    assert all(r["effect"]["df"] == pytest.approx(4.0) for r in results)
    assert [r["risk_flags"] for r in results] == [[], []]
