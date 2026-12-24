"""`abwise did --comparison-group`: Callaway & Sant'Anna (2021) on staggered rollouts."""

from __future__ import annotations

import math

import numpy as np
import pytest
from conftest import invoke_ok, run_cli
from scipy import stats as sps
from test_schema import validate_json_schema

from abwise.did import Panel, analyze_panel, validate_panel
from abwise.reporting import render_did_report
from abwise.schemas import get_schema

NEVER, NOT_YET = "never-treated", "not-yet-treated"
GROUPS = pytest.mark.parametrize("group", [NEVER, NOT_YET])


def _rollout(launches: list[int], outcome: np.ndarray) -> Panel:
    """``launches`` holds each unit's first treated period index, or the period count for never."""
    n_units, n_periods = outcome.shape
    return Panel(
        [f"u{i}" for i in range(n_units)],
        [str(t + 1) for t in range(n_periods)],
        outcome,
        np.arange(n_periods) >= np.array(launches)[:, None],
    )


def _noisy(launches: list[int], n_periods: int = 10, seed: int = 0) -> Panel:
    rng = np.random.default_rng(seed)
    shape = (len(launches), n_periods)
    age = np.arange(n_periods) - np.array(launches)[:, None]
    y = (
        rng.normal(100, 10, (shape[0], 1))
        + rng.normal(0, 3, n_periods)
        + rng.standard_normal(shape)
    )
    return _rollout(launches, y + np.where(age >= 0, 2.0 + 0.5 * age, 0.0))


LAUNCHES = [3] * 4 + [5] * 6 + [8] * 5 + [10] * 3
ALL_TREATED = [3] * 4 + [5] * 6 + [8] * 5


def _golden_panel() -> Panel:
    launches = np.array([3] * 5 + [5] * 6 + [7] * 5 + [9] * 6)
    i, t = np.arange(22)[:, None], np.arange(9)
    age = t - launches[:, None]
    y = 10 * np.sin(1.7 * i + 0.9 * t * t) + i + t + np.where(age >= 0, 2 + age, 0)
    return _rollout(launches.tolist(), y)


def _by_definition(panel: Panel, group: str) -> dict[int, list[float]]:
    """ATT(g, t) straight from the paper's definition, for every (g, t) with a comparison unit."""
    y, n_periods = panel.outcome, panel.outcome.shape[1]
    start = np.where(panel.treated.any(axis=1), panel.treated.argmax(axis=1), n_periods)
    att: dict[int, list[float]] = {}
    for g in sorted(set(start[start < n_periods])):
        for t in range(g, n_periods):
            controls = start == n_periods if group == NEVER else start > t
            if controls.any():
                change = y[:, t] - y[:, g - 1]
                gap = change[start == g].mean() - change[controls].mean()
                att.setdefault(int(g), []).append(float(gap))
    return att


@GROUPS
def test_estimates_match_the_definition(group):
    panel = _noisy(LAUNCHES)
    result = analyze_panel(panel, comparison_group=group)
    att = _by_definition(panel, group)
    assert [c["estimate"] for c in result["cohorts"]] == pytest.approx(
        [np.mean(v) for v in att.values()], rel=1e-10
    )
    cells = [a for g, v in att.items() for a in v * LAUNCHES.count(g)]
    assert result["effect"]["estimate"] == pytest.approx(np.mean(cells), rel=1e-10)
    assert result["design"] == "staggered"
    assert result["comparison_group"] == group.replace("-", "_")
    assert validate_json_schema(result, get_schema("did-output")) == []


@pytest.mark.parametrize(
    ("group", "combined", "cohorts"),
    [
        (NEVER, 5.852354242800914, [9.483469578014473, 3.310421544660458, 1.0596467126973281]),
        (NOT_YET, 5.649859670181133, [8.420119057018512, 4.099624168919325, 1.0596467126973281]),
    ],
)
def test_estimates_match_csdid_and_differences(group, combined, cohorts):
    # csdid 0.4.5 (est_method="reg") and differences 0.3.0, 'simple' and 'group' aggregation.
    result = analyze_panel(_golden_panel(), comparison_group=group)
    assert result["effect"]["estimate"] == pytest.approx(combined, rel=1e-10)
    assert [c["estimate"] for c in result["cohorts"]] == pytest.approx(cohorts, rel=1e-10)


def _contrast_of_cohort_means(panel: Panel, estimate) -> np.ndarray:
    """Each unit row's coefficient in a linear estimator, by perturbing one cell at a time."""
    base = estimate(np.zeros_like(panel.outcome))
    weights = np.empty_like(panel.outcome)
    for cell in np.ndindex(weights.shape):
        y = np.zeros_like(weights)
        y[cell] = 1.0
        weights[cell] = estimate(y) - base
    return weights


@GROUPS
def test_standard_error_is_cr2_on_the_cohort_by_period_regression(group):
    panel = _noisy(LAUNCHES, seed=3)
    effect = analyze_panel(panel, comparison_group=group)["effect"]
    n, t = panel.outcome.shape
    launches = np.array(LAUNCHES)
    sizes = {g: int((launches == g).sum()) for g in set(LAUNCHES)}

    def estimate(y: np.ndarray) -> float:
        att = _by_definition(Panel(panel.units, panel.periods, y, panel.treated), group)
        return float(
            np.average(
                [a for v in att.values() for a in v],
                weights=[sizes[g] for g, v in att.items() for _ in v],
            )
        )

    weights = _contrast_of_cohort_means(panel, estimate)
    columns = [
        np.outer(launches == g, np.arange(t) == s).ravel().astype(float)
        for g in sizes
        for s in range(t)
    ]
    x = np.column_stack(columns)
    maker = np.eye(n * t) - x @ np.linalg.inv(x.T @ x) @ x.T
    residual = maker @ panel.outcome.ravel()
    scores = []
    for i in range(n):
        rows = slice(i * t, (i + 1) * t)
        values, vectors = np.linalg.eigh(maker[rows, rows])
        adjust = vectors @ np.diag(1 / np.sqrt(values)) @ vectors.T
        scores.append(weights[i] @ adjust @ residual[rows])
    assert effect["standard_error"] == pytest.approx(math.sqrt(np.sum(np.square(scores))), rel=1e-8)

    parts = np.sum(weights * panel.outcome, axis=1)
    own = [parts[launches == g].var(ddof=1) * k for g, k in sizes.items()]
    welch = sum(own) ** 2 / sum(v * v / (k - 1) for v, k in zip(own, sizes.values(), strict=True))
    residuals = residual.reshape(n, t)
    sigma = residuals.T @ residuals / (n - len(sizes))
    shared = [
        k * float(w @ sigma @ w)
        for g, k in sizes.items()
        for w in [weights[int(np.argmax(launches == g))]]
    ]
    pooled = sum(shared) ** 2 / sum(
        v * v / (k - 1) for v, k in zip(shared, sizes.values(), strict=True)
    )
    assert effect["df"] == pytest.approx(min(welch, pooled), rel=1e-8)
    half = sps.t.ppf(0.975, effect["df"]) * effect["standard_error"]
    assert effect["ci_high"] - effect["estimate"] == pytest.approx(half, rel=1e-6)


def test_combined_error_allows_for_shared_controls():
    # Three never-treated units that drift apart serve every cohort, so treating the cohort estimates as
    # independent would understate the combined standard error.
    panel = _noisy(LAUNCHES)
    panel.outcome[-3:] += np.array([[-3.0], [0.0], [3.0]]) * np.arange(10)
    result = analyze_panel(panel, comparison_group=NEVER)
    cells = np.array([c["n_treated_observations"] for c in result["cohorts"]])
    errors = np.array([c["standard_error"] for c in result["cohorts"]])
    naive = math.sqrt(np.sum((cells / cells.sum() * errors) ** 2))
    assert result["effect"]["standard_error"] > 1.4 * naive


def test_without_never_treated_units_the_last_cohort_is_only_a_comparison():
    result = analyze_panel(_noisy(ALL_TREATED), comparison_group=NOT_YET)
    first, second, last = result["cohorts"]
    assert (first["last_estimated_period"], second["last_estimated_period"]) == ("8", "8")
    assert last["estimate"] is None and last["null_reason"]
    assert last["last_estimated_period"] is None and last["n_treated_observations"] == 0
    assert "treated_cells_not_estimated" in result["risk_flags"]
    cells = np.array([c["n_treated_observations"] for c in (first, second)])
    estimates = np.array([c["estimate"] for c in (first, second)])
    assert result["effect"]["estimate"] == pytest.approx(cells @ estimates / cells.sum())
    assert validate_json_schema(result, get_schema("did-output")) == []
    text = render_did_report(result)
    assert "not estimated" in text
    assert "units not yet treated (later launches)" in text and "and never-treated)" not in text


def test_exact_effects_have_no_interval():
    age = np.arange(10) - np.array(LAUNCHES)[:, None]
    y = 5.0 * np.arange(len(LAUNCHES))[:, None] + np.arange(10) ** 2 + np.where(age >= 0, 4.0, 0.0)
    result = analyze_panel(_rollout(LAUNCHES, y), comparison_group=NOT_YET)
    assert result["effect"]["estimate"] == pytest.approx(4.0)
    assert result["effect"]["ci_low"] is None and "zero_variance" in result["risk_flags"]
    assert validate_json_schema(result, get_schema("did-output")) == []


@GROUPS
def test_each_refit_is_the_analysis_without_that_unit(group):
    panel = _noisy([3, 3, *LAUNCHES[4:]], seed=5)
    loo = analyze_panel(panel, comparison_group=group)["leave_one_out"]
    assert loo["skipped_units"] == ["u0", "u1"]  # one unit cannot stand for a cohort
    for refit in loo["refits"]:
        keep = np.array([u != refit["unit"] for u in panel.units])
        units = [u for u in panel.units if u != refit["unit"]]
        reduced = Panel(units, panel.periods, panel.outcome[keep], panel.treated[keep])
        alone = analyze_panel(reduced, comparison_group=group)["effect"]
        for name in ("estimate", "standard_error", "df", "p_value", "ci_low", "ci_high"):
            assert refit[name] == pytest.approx(alone[name], rel=1e-8), name


@GROUPS
def test_a_trend_in_one_cohort_fails_the_pre_trend_check(group):
    panel = _noisy(LAUNCHES)
    assert analyze_panel(panel, comparison_group=group)["pre_trend"]["status"] == "passed"
    panel.outcome[4:10] += 2.0 * np.arange(10)
    result = analyze_panel(panel, comparison_group=group)
    assert result["pre_trend"]["status"] == "failed"
    assert "pre_trend_violation" in result["risk_flags"]
    assert result["cohorts"][1]["pre_trend_p_value"] < 0.01


@pytest.mark.parametrize(
    ("launches", "group"),
    [(LAUNCHES, NEVER), (LAUNCHES, NOT_YET), (ALL_TREATED, NOT_YET)],
    ids=["never-treated", "not-yet-treated", "all-treated"],
)
def test_effect_bias_is_the_shift_that_linear_trends_cause(launches, group):
    panel = _noisy(launches)
    before = analyze_panel(panel, comparison_group=group)
    report = before["pre_trend"]
    bias_per_slope = (
        report["effect_bias_at_minimum_detectable_slope"] / report["minimum_detectable_slope"]
    )
    for seed in range(5):
        trends = np.random.default_rng(seed).normal(0, 1, (len(launches), 1)) * np.arange(10)
        drifted = _rollout(launches, panel.outcome + trends)
        after = analyze_panel(drifted, comparison_group=group)
        shift = after["effect"]["estimate"] - before["effect"]["estimate"]
        gained = after["pre_trend"]["slope_difference"] - report["slope_difference"]
        assert shift == pytest.approx(gained * bias_per_slope, rel=1e-8)


def test_a_first_cohort_with_one_pre_period_is_flagged_as_untested():
    panel = _noisy([1] * 5 + LAUNCHES[4:])
    result = analyze_panel(panel, comparison_group=NOT_YET)
    assert result["pre_trend"]["status"] == "passed"
    assert [c["pre_trend_p_value"] is None for c in result["cohorts"]] == [True, False, False]
    assert result["risk_flags"].count("pre_trend_untested") == 1
    assert validate_panel(panel, comparison_group=NOT_YET)["risk_flags"] == result["risk_flags"]
    assert "the first cohort has too few periods before launch" in render_did_report(result)
    tested = analyze_panel(_noisy(LAUNCHES), comparison_group=NOT_YET)
    assert "pre_trend_untested" not in tested["risk_flags"]


@GROUPS
def test_validate_agrees_with_the_analysis(group):
    panel = _noisy(LAUNCHES)
    checked = validate_panel(panel, comparison_group=group)
    full = analyze_panel(panel, comparison_group=group)
    assert validate_json_schema(checked, get_schema("did-validate-output")) == []
    for name in ("design", "comparison_group", "panel", "pre_trend", "risk_flags"):
        assert checked[name] == full[name]


@pytest.mark.parametrize(
    ("launches", "group", "message"),
    [
        (ALL_TREATED, NEVER, "no never-treated unit.*not-yet-treated"),
        ([*ALL_TREATED, 10], NEVER, "Unit 'u15' is the only never-treated.*not-yet-treated and"),
        ([*ALL_TREATED, 10], NOT_YET, "Unit 'u15' is the only never-treated.*drop its rows"),
        ([*LAUNCHES, 6], NOT_YET, "Launched alone: 'u18'"),
        ([0, *LAUNCHES], NOT_YET, "Already treated in the first period.*'u0'"),
        ([3] * 4 + [10] * 4, NEVER, "not a staggered rollout"),
    ],
    ids=["no-never", "one-never", "one-never-not-yet", "lone-cohort", "always", "one-launch"],
)
def test_rollouts_without_an_honest_interval_are_rejected(launches, group, message):
    for run in (analyze_panel, validate_panel):
        with pytest.raises(ValueError, match=message):
            run(_noisy(launches), comparison_group=group)


def test_treatment_that_stops_is_rejected():
    panel = _noisy(LAUNCHES)
    panel.treated[2, 7] = False
    with pytest.raises(ValueError, match="went back off in 'u2'"):
        analyze_panel(panel, comparison_group=NEVER)


def test_a_staggered_rollback_is_told_at_once_that_it_is_not_supported():
    panel = _noisy(LAUNCHES)
    panel.treated[:] = ~panel.treated
    with pytest.raises(
        ValueError, match="different dates are not supported.*one switch-off cohort"
    ):
        analyze_panel(panel, comparison_group=NOT_YET)


def _csv(panel: Panel) -> str:
    rows = [
        f"{unit},{period},{panel.outcome[i, t]},{int(panel.treated[i, t])}"
        for i, unit in enumerate(panel.units)
        for t, period in enumerate(panel.periods)
    ]
    return "\n".join(["unit,period,outcome,treated", *rows])


def test_cli_asks_for_the_comparison_group_and_names_it_in_the_output():
    text = _csv(_noisy(LAUNCHES))
    refused = run_cli("did", "-", stdin=text)
    assert refused.exit_code == 1
    assert "--comparison-group" in refused.output and "never-treated" in refused.output
    result = invoke_ok("did", "-", "--comparison-group", NOT_YET, stdin=text)
    assert result["comparison_group"] == "not_yet_treated"
    report = run_cli("did", "-", "--comparison-group", NOT_YET, "--text", stdin=text)
    assert report.exit_code == 0 and "Comparison group: units not yet treated" in report.output


def test_cli_rejects_a_comparison_group_that_does_not_apply():
    res = run_cli("did", "-", "--comparison-group", NEVER, stdin=_csv(_noisy([3] * 4 + [10] * 4)))
    assert res.exit_code == 2 and "Leave out --comparison-group" in res.output


@pytest.mark.slow
@pytest.mark.parametrize("n_never", [0, 2, 3, 5])
@GROUPS
def test_intervals_cover_with_few_never_treated_units_that_are_noisier(group, n_never):
    if group == NEVER and not n_never:
        pytest.skip("rejected")
    rng = np.random.default_rng(n_never)
    launches = [6] * 15 + [9] * 15 + [12] * 15 + [15] * 15 + [20] * n_never
    noise = np.ones((len(launches), 1))
    noise[60:] = 2.0
    treated = _rollout(launches, np.zeros((len(launches), 20))).treated
    misses, reps = 0, 600
    for _ in range(reps):
        walk = np.cumsum(rng.standard_normal(treated.shape), axis=1)
        effect = analyze_panel(_rollout(launches, noise * walk), comparison_group=group)["effect"]
        misses += effect["p_value"] < 0.05
    assert misses / reps <= 0.05 + 3 * math.sqrt(0.05 * 0.95 / reps)
