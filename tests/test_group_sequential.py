"""Group-sequential boundaries (``--method group-sequential``) and their ``--state`` history.

The boundary values come from published tables and from scipy's multivariate normal CDF, never
from an abwise helper, so a wrong recursion cannot also fix the expectation.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pytest
from click.testing import Result
from conftest import EXAMPLES, invoke_fails, invoke_ok, run_cli
from scipy import special, stats
from test_schema import validate_json_schema

from abwise import group_sequential
from abwise.frequentist import _frequentist_comparisons
from abwise.group_sequential import (
    GroupSequentialHistory,
    alpha_spent,
    boundaries,
    crossing_probabilities,
    drift_for_power,
    information_fractions,
    repeated_p_value,
)
from abwise.models import AnalysisInput, VariantInput
from abwise.schemas import get_schema

DAYS = [EXAMPLES / "sequential_looks" / f"day{d}.csv" for d in (1, 2, 3)]
EQUAL_5 = [0.2, 0.4, 0.6, 0.8, 1.0]


# --- Boundaries against published values -------------------------------------------------


def test_obrien_fleming_matches_reboussin_et_al() -> None:
    # Reboussin et al. (2000), reproduced in the R package ldbounds' vignette: ldBounds(seq(0.2,
    # 1, length=5)), two-sided alpha 0.05, O'Brien-Fleming-type spending. The same bounds as
    # gsDesign's sfLDOF with test.type=2.
    critical, cumulative = boundaries(EQUAL_5, 0.05, "obrien-fleming")
    assert critical == pytest.approx([4.8769, 3.3569, 2.6803, 2.2898, 2.0310], abs=2e-4)
    assert cumulative == pytest.approx(
        [1.0777e-06, 7.8830e-04, 7.6161e-03, 2.4424e-02, 5.0000e-02], rel=1e-4
    )


def test_pocock_matches_gsdesign() -> None:
    # gsDesign(k=5, test.type=2, sfu=sfLDPocock)$upper$bound at alpha 0.025 per side.
    critical, _ = boundaries(EQUAL_5, 0.05, "pocock")
    assert critical == pytest.approx([2.4380, 2.4268, 2.4102, 2.3966, 2.3860], abs=2e-4)


def test_exit_probabilities_under_a_drift_match_ldbounds() -> None:
    # ldbounds vignette: ldPower(time, zb=upper, drift=3.242), unequal looks.
    time = [0.13, 0.40, 0.69, 0.90, 0.98, 1.00]
    upper = [5.3666, 3.7102, 2.9728, 2.5365, 2.2154, 1.9668]
    probs = crossing_probabilities(time, upper, drift=3.242)
    assert [up for up, _ in probs] == pytest.approx(
        [1.3483e-05, 4.8468e-02, 3.4279e-01, 3.1827e-01, 1.3325e-01, 5.6851e-02], abs=5e-5
    )
    assert sum(up + low for up, low in probs) == pytest.approx(0.8996411, abs=5e-5)


def test_drift_for_power_matches_ldbounds() -> None:
    # ldbounds vignette: ldPower(ldBounds(seq(0.2, 1, length=5), iuse=3), pow=0.9).
    bounds = [2.5758, 2.4919, 2.4108, 2.3391, 2.2754]
    assert drift_for_power(EQUAL_5, bounds, 0.9) == pytest.approx(3.455209, abs=1e-3)


@pytest.mark.parametrize(
    ("looks", "pocock", "obf", "r_pocock", "r_obf"),
    [
        (2, 2.178, 1.977, 1.110, 1.008),
        (5, 2.413, 2.040, 1.229, 1.028),
    ],
)
def test_classical_boundaries_reproduce_jennison_turnbull_tables(
    looks: int, pocock: float, obf: float, r_pocock: float, r_obf: float
) -> None:
    # Jennison & Turnbull (2000), Tables 2.1 and 2.3 (constants C_P and C_B at two-sided alpha
    # 0.05) and 2.2 and 2.4 (inflation factors R at power 0.8). The constants are printed to
    # three decimals, which moves alpha by up to ~1e-4 and R by up to ~1e-3.
    fractions = [k / looks for k in range(1, looks + 1)]
    fixed = NormalDist().inv_cdf(0.975) + NormalDist().inv_cdf(0.8)
    for constant, r_table, shape in (
        (pocock, r_pocock, [1.0] * looks),
        (obf, r_obf, [math.sqrt(looks / k) for k in range(1, looks + 1)]),
    ):
        critical = [constant * s for s in shape]
        total = sum(up + low for up, low in crossing_probabilities(fractions, critical))
        assert total == pytest.approx(0.05, abs=2e-4)
        drift = drift_for_power(fractions, critical, 0.8)
        assert (drift / fixed) ** 2 == pytest.approx(r_table, abs=2e-3)


# --- Boundaries against scipy's multivariate normal CDF -----------------------------------


def _mvn_reject(fractions: list[float], critical: list[float], drift: float = 0.0) -> list[float]:
    """P(|Z_j| >= c_j for some j <= k) for each k, from scipy's multivariate normal CDF."""
    t = np.array(fractions)
    out = []
    for k in range(1, len(t) + 1):
        cov = np.sqrt(np.minimum.outer(t[:k], t[:k]) / np.maximum.outer(t[:k], t[:k]))
        bound = np.minimum(np.array(critical[:k]), 30.0)
        mvn = stats.multivariate_normal(
            drift * np.sqrt(t[:k]), cov, abseps=1e-9, releps=1e-9, maxpts=2_000_000, seed=1
        )
        out.append(1.0 - float(mvn.cdf(bound, lower_limit=-bound)))
    return out


@pytest.mark.parametrize(
    ("fractions", "spending", "alpha"),
    [
        (EQUAL_5, "obrien-fleming", 0.05),
        ([0.1, 0.35, 0.5, 0.9, 1.0], "pocock", 0.01),
        ([0.2, 0.2003, 1.0], "obrien-fleming", 0.05),  # looks 0.15% apart need a finer grid
        ([0.4, 0.7, 1.25], "obrien-fleming", 0.05),  # overran: the last look is past the plan
    ],
)
def test_each_look_spends_what_the_function_allows(
    fractions: list[float], spending: str, alpha: float
) -> None:
    critical, cumulative = boundaries(fractions, alpha, spending)
    expected = [alpha_spent(min(t, 1.0), alpha, spending) for t in fractions]
    assert cumulative == pytest.approx(expected, rel=1e-12)
    assert cumulative[-1] == alpha
    assert _mvn_reject(fractions, critical) == pytest.approx(expected, abs=2e-5)


def test_drift_for_power_reaches_the_power_under_scipy() -> None:
    fractions = [0.2, 0.5, 0.75, 1.0]
    critical, _ = boundaries(fractions, 0.05, "obrien-fleming")
    drift = drift_for_power(fractions, critical, 0.8)
    assert _mvn_reject(fractions, critical, drift)[-1] == pytest.approx(0.8, abs=1e-4)


def test_spending_functions_are_the_lan_demets_forms() -> None:
    z = NormalDist().inv_cdf(1 - 0.05 / 4)
    for t in (0.01, 0.3, 0.7):
        assert alpha_spent(t, 0.05, "obrien-fleming") == pytest.approx(
            4 * (1 - stats.norm.cdf(z / math.sqrt(t))), rel=1e-9
        )
        assert alpha_spent(t, 0.05, "pocock") == pytest.approx(
            0.05 * math.log(1 + (math.e - 1) * t), rel=1e-12
        )
    assert alpha_spent(0.0, 0.05, "pocock") == 0.0
    assert alpha_spent(1.3, 0.05, "obrien-fleming") == 0.05


def _first_look_critical(t: float, alpha: float) -> float:
    """The O'Brien-Fleming boundary at a first look, ``2 (1 - Phi(c)) = alpha_spent(t)``, in logs."""
    log_spent = math.log(4) + stats.norm.logsf(stats.norm.isf(alpha / 4) / math.sqrt(t))
    return -special.ndtri_exp(log_spent - math.log(2))


def test_log_upper_tail_matches_scipy_past_underflow() -> None:
    x = np.array([-40.0, -10.0, -5.0, 0.0, 3.0, 24.9, 25.1, 37.0, 38.5, 100.0, 1e3, 1e5])
    assert group_sequential._log_upper_tail(x) == pytest.approx(stats.norm.logsf(x), rel=1e-12)


@pytest.mark.parametrize(("t", "alpha"), [(1e-4, 0.05), (0.01, 1e-20)])
def test_a_first_look_whose_spending_underflows_still_has_its_boundary(
    t: float, alpha: float
) -> None:
    # alpha_spent underflows to 0 here (#408), yet the look spends a positive amount.
    critical, cumulative = boundaries([t, 1.0], alpha, "obrien-fleming")
    assert critical[0] == pytest.approx(_first_look_critical(t, alpha), rel=1e-9)
    assert critical[0] > 38.0
    assert cumulative[0] == 0.0
    # The first look spends next to nothing, so the last is a single look's at alpha.
    assert critical[1] == pytest.approx(stats.norm.isf(alpha / 2), abs=1e-6)


def test_a_later_look_whose_share_underflows_cannot_reject() -> None:
    # Looks after the first integrate on a grid whose tails underflow, so a share below the
    # smallest float gets no boundary rather than a wrong finite one.
    critical, cumulative = boundaries([0.01, 0.02, 1.0], 1e-9, "obrien-fleming")
    assert critical[0] == pytest.approx(_first_look_critical(0.01, 1e-9), rel=1e-9)
    assert cumulative[1] == 0.0
    assert critical[1] == math.inf


def test_fractions_must_increase_by_a_resolvable_step() -> None:
    with pytest.raises(ValueError, match="increase strictly"):
        boundaries([0.5, 0.5], 0.05, "pocock")
    with pytest.raises(ValueError, match="at least 0.1%"):
        boundaries([0.2, 0.200001, 1.0], 0.05, "obrien-fleming")


def test_after_alpha_is_spent_a_look_cannot_reject() -> None:
    critical, cumulative = boundaries([0.5, 1.1, 1.3], 0.05, "pocock")
    assert cumulative == [pytest.approx(alpha_spent(0.5, 0.05, "pocock")), 0.05, 0.05]
    assert critical[2] == math.inf


def test_a_final_look_spends_the_rest_short_of_the_planned_information() -> None:
    critical, cumulative = boundaries([0.3, 0.8], 0.05, "obrien-fleming", final=True)
    assert cumulative[-1] == 0.05
    assert _mvn_reject([0.3, 0.8], critical)[-1] == pytest.approx(0.05, abs=2e-5)


# --- Repeated p-values ----------------------------------------------------------------------


@pytest.mark.parametrize("z", [1.96, -3.1])
def test_a_single_look_repeated_p_value_is_the_two_sided_p_value(z: float) -> None:
    critical = NormalDist().inv_cdf(0.975)
    p = repeated_p_value([1.0], z, 0.05, critical, "obrien-fleming")
    assert p == pytest.approx(2 * stats.norm.sf(abs(z)), rel=1e-5)


@pytest.mark.parametrize("z", [38.6, 300.0])
def test_an_early_obrien_fleming_repeated_p_value_does_not_stall_at_underflow(z: float) -> None:
    # #408: at t = 0.01 the spending underflowed below level 2.4e-4, so every |z| >= 38.6 got
    # that p. Closed form at a first look: the boundary at level a is |z| exactly when
    # z_{1 - a/4} = sqrt(t) * Phi^-1(1 - (1 - Phi(|z|)) / 2).
    t = 0.01
    expected = 4 * stats.norm.sf(
        math.sqrt(t) * -special.ndtri_exp(stats.norm.logsf(z) - math.log(2))
    )
    critical = boundaries([t], 0.05, "obrien-fleming")[0][-1]
    assert repeated_p_value([t], z, 0.05, critical, "obrien-fleming") == pytest.approx(
        expected, rel=1e-5
    )


@pytest.mark.parametrize(
    ("spending", "z"),
    [("obrien-fleming", 1.0), ("obrien-fleming", 2.6803), ("pocock", 2.7)],
)
def test_repeated_p_value_is_below_alpha_exactly_past_the_boundary(spending: str, z: float) -> None:
    fractions = [0.2, 0.4, 0.6]
    critical = boundaries(fractions, 0.05, spending)[0][-1]
    p = repeated_p_value(fractions, z, 0.05, critical, spending)
    assert (p <= 0.05) == (abs(z) >= critical)
    # The boundary at level p is |z|: p is the smallest level that rejects.
    if 1e-12 < p < 1.0:
        assert boundaries(fractions, p, spending)[0][-1] == pytest.approx(abs(z), abs=1e-4)


# --- The analysis ---------------------------------------------------------------------------


def _look_args(tmp_path: Path, data: Path | str, *extra: str) -> list[str]:
    return [
        "analyze",
        str(data),
        "--no-config",
        "--method",
        "group-sequential",
        "--experiment-name",
        "checkout",
        "--state",
        str(tmp_path / "gs.json"),
        *extra,
    ]


def run_look(tmp_path: Path, data: Path | str, *extra: str) -> Result:
    return run_cli(*_look_args(tmp_path, data, *extra))


def run_look_ok(tmp_path: Path, data: Path | str, *extra: str) -> dict:
    return invoke_ok(*_look_args(tmp_path, data, *extra))


def forget_splits(tmp_path: Path) -> None:
    """Make the state file one that abwise 1.6.0 wrote, which no split change can gate."""
    path = tmp_path / "gs.json"
    state = json.loads(path.read_text(encoding="utf-8"))
    for look in state["looks"]:
        look.pop("expected_split", None)
    path.write_text(json.dumps(state), encoding="utf-8")


def write_arms(path: Path, arms: dict[str, tuple[int, int]], **fields: object) -> Path:
    variants = [
        {"name": name, "visitors": n, "conversions": x, "is_control": i == 0}
        for i, (name, (n, x)) in enumerate(arms.items())
    ]
    payload = {"experiment_name": "checkout", "variants": variants, **fields}
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_three_planned_looks_cross_at_the_second(tmp_path: Path) -> None:
    looks = [run_look_ok(tmp_path, day, "--max-n-total", "72000") for day in DAYS]
    settings = [look["analysis_settings"]["group_sequential"] for look in looks]
    critical, _ = boundaries([1 / 3, 2 / 3, 1.0], 0.05, "obrien-fleming")
    bounds = [s["critical_values"]["new_checkout"] for s in settings]
    assert bounds == pytest.approx(critical, abs=1e-9)
    assert bounds == pytest.approx([3.710, 2.511, 1.993], abs=1e-3)
    fractions = [s["information_fractions"]["new_checkout"] for s in settings]
    assert fractions == pytest.approx([1 / 3, 2 / 3, 1.0], rel=1e-12)
    assert [s["final_look"] for s in settings] == [False, False, True]
    comps = [look["comparisons"][0] for look in looks]
    assert [c["significant"] for c in comps] == [False, True, True]
    assert [s["first_crossing_look"]["new_checkout"] for s in settings] == [None, 2, 2]
    for comp, bound in zip(comps, bounds, strict=True):
        # The repeated confidence interval matches the boundary decision.
        se = comp["absolute_lift"] / comp["test_statistic"]
        assert comp["ci_low"] == pytest.approx(comp["absolute_lift"] - bound * se)
        assert (comp["raw_p_value"] <= 0.05) == comp["significant"]
    # Look 3 is significant from look 2: its p-value is the smaller repeated p-value so far.
    assert comps[2]["p_value"] == min(
        settings[2]["repeated_p_values"]["new_checkout"], comps[1]["raw_p_value"]
    )
    running = settings[2]["running_intervals"]["new_checkout"]
    assert running["ci_low"] == max(c["ci_low"] for c in comps)
    assert running["ci_high"] == min(c["ci_high"] for c in comps)

    schema = get_schema("analyze-output")
    for look in looks:
        assert validate_json_schema(look, schema) == []
    state = json.loads((tmp_path / "gs.json").read_text(encoding="utf-8"))
    assert validate_json_schema(state, get_schema("group-sequential-state")) == []
    assert state["max_n_total"] == 72000
    assert [look["n_total"] for look in state["looks"]] == [24000, 48000, 72000]

    more = {"control": (40000, 1600), "new_checkout": (40000, 1760)}
    after = write_arms(tmp_path / "after.json", more)
    invoke_fails(run_look(tmp_path, after), 1, "reached its planned maximum")


def test_the_report_names_the_crossing_not_the_latest_lift(tmp_path: Path) -> None:
    first = write_arms(tmp_path / "a.json", {"control": (1000, 100), "t": (1000, 200)})
    last = write_arms(tmp_path / "b.json", {"control": (2000, 301), "t": (2000, 300)})
    max_n = ("--max-n-total", "4000")
    run_look_ok(tmp_path, first, *max_n)
    result = run_look(tmp_path, last, *max_n, "--text")
    assert result.exit_code == 0, result.output
    assert "significant negative lift" not in result.output
    assert "drop" not in result.output
    assert "Statistically significant positive lift for `t`" in result.output
    assert (
        "crossed the upper boundary at look 1 for `t` (z = +6.26 vs boundary 2.96), indicating "
        "a statistically significant positive lift" in result.output
    )
    assert "|z| = 0.04 vs boundary 1.97 at look 2" in result.output


@pytest.mark.parametrize(
    ("rope", "interim", "final"),
    [
        ((), "Keep the test running", "report that as inconclusive, not as no effect."),
        (
            ("--rope", "0.005"),
            "Keep the test running",
            "not as no effect: a lift above +0.5 pp is not ruled out.",
        ),
        (
            ("--rope", "0.05"),
            "The test can stop. Report that the interval rules out a lift outside -5 pp to +5 pp.",
            "The test is over. Report that the interval rules out a lift outside -5 pp to +5 pp.",
        ),
    ],
)
def test_the_report_says_what_an_uncrossed_test_showed(
    tmp_path: Path, rope: tuple[str, ...], interim: str, final: str
) -> None:
    first = write_arms(tmp_path / "a.json", {"control": (5000, 500), "t": (5000, 510)})
    last = write_arms(tmp_path / "b.json", {"control": (10000, 1000), "t": (10000, 1015)})
    args = ("--max-n-total", "20000", *rope, "--text")
    report = run_look(tmp_path, first, *args).output
    assert interim in report
    assert ("continue to the next planned look" in report) == ("Keep the test running" in report)
    report = run_look(tmp_path, last, *args).output
    assert final in report
    assert "reached a verdict" not in report


def test_a_test_that_overruns_spends_the_rest_at_its_last_look(tmp_path: Path) -> None:
    first = write_arms(tmp_path / "a.json", {"control": (20000, 800), "B": (20000, 830)})
    last = write_arms(tmp_path / "b.json", {"control": (60000, 2400), "B": (60000, 2480)})
    run_look_ok(tmp_path, first, "--max-n-total", "100000")
    out = run_look_ok(tmp_path, last)
    assert out["risk_flags"] == []
    settings = out["analysis_settings"]["group_sequential"]
    assert settings["information_fractions"]["B"] == pytest.approx(1.2)
    assert settings["final_look"] is True
    assert settings["alpha_spent"]["B"] == 0.05
    assert settings["critical_values"]["B"] == pytest.approx(
        boundaries([0.4, 1.2], 0.05, "obrien-fleming")[0][1]
    )


def test_information_follows_a_changed_traffic_split(tmp_path: Path) -> None:
    # A 90/10 ramp to 75/25: visitors reach 40% of the plan, but the comparison's information,
    # 1 / (1/n_c + 1/n_t), reaches 5/6 of what 20,000 visitors at 90/10 would give.
    first = write_arms(tmp_path / "a.json", {"control": (4500, 180), "B": (500, 20)})
    later = write_arms(tmp_path / "b.json", {"control": (6000, 240), "B": (2000, 80)})
    run_look_ok(tmp_path, first, "--max-n-total", "20000", "--spending", "pocock")
    settings = run_look_ok(tmp_path, later)["analysis_settings"]["group_sequential"]
    assert settings["information_fractions"]["B"] == pytest.approx(1500 / 1800)
    assert settings["critical_values"]["B"] == pytest.approx(
        boundaries([0.25, 1500 / 1800], 0.05, "pocock")[0][1]
    )
    assert settings["final_look"] is False


def test_a_ramp_that_spends_alpha_early_is_flagged(tmp_path: Path) -> None:
    # A 10% to 50% ramp reaches the 90/10 plan's information at look 2 of 4 (#558).
    ramp = [
        ((9000, 360), (1000, 44)),
        ((24000, 960), (16000, 700)),
        ((34000, 1360), (26000, 1140)),
        ((50000, 2000), (50000, 2200)),
    ]
    flags, reports = [], []
    for k, (control, treatment) in enumerate(ramp):
        data = write_arms(
            tmp_path / f"{k}.json",
            {"control": control, "t": treatment},
            expected_split=[control[0], treatment[0]],
        )
        plan_args = ("--max-n-total", "100000", "--report", str(tmp_path / "r.md"))
        checked = run_look_ok(tmp_path, data, *plan_args[:2], "--validate-only")
        out = run_look_ok(tmp_path, data, *plan_args)
        assert checked["risk_flags"] == out["risk_flags"]
        assert validate_json_schema(out, get_schema("analyze-output")) == []
        flags.append(out["risk_flags"])
        reports.append((tmp_path / "r.md").read_text(encoding="utf-8"))
    assert flags == [[], *[["alpha_spent_before_final_look", "expected_split_changed"]] * 3]
    for report in reports[1:]:
        assert "no later look can reject" in report
        assert "next planned look" not in report
    assert "|z| = 3.15 at look 4" in reports[3]
    assert "all alpha already spent at look 2" in reports[3]
    assert "no alpha to spend yet" not in reports[3]
    assert "random chance" not in reports[3]


RAMP = [
    {"control": (9000, 360), "t": (1000, 44)},
    {"control": (24000, 960), "t": (16000, 700)},
    {"control": (34000, 1360), "t": (26000, 1140)},
    {"control": (50000, 2000), "t": (50000, 2200)},
]


def test_a_planned_split_keeps_alpha_for_the_final_look_of_a_ramp(tmp_path: Path) -> None:
    # Reference fractions and boundaries from #558, by scipy's multivariate normal CDF.
    runs = []
    for k, arms in enumerate(RAMP):
        shares = [n for n, _ in arms.values()]
        data = write_arms(tmp_path / f"{k}.json", arms, expected_split=shares)
        plan = ("--max-n-total", "100000", "--planned-split", "t=50,control=50") if k == 0 else ()
        out = run_look_ok(tmp_path, data, *plan, "--report", str(tmp_path / "r.md"))
        assert out["risk_flags"] == (["expected_split_changed"] if k else [])
        assert validate_json_schema(out, get_schema("analyze-output")) == []
        runs.append(out)
    settings = [run["analysis_settings"]["group_sequential"] for run in runs]
    fractions = [s["information_fractions"]["t"] for s in settings]
    assert fractions == pytest.approx([0.036, 0.384, 0.58933, 1.0], abs=1e-5)
    critical = [s["critical_values"]["t"] for s in settings]
    assert critical[1:] == pytest.approx([3.433, 2.706, 1.980], abs=1e-3)
    spent = [alpha_spent(t, 0.05, "obrien-fleming") for t in fractions]
    assert _mvn_reject(fractions, critical) == pytest.approx(spent, abs=2e-5)
    assert [s["final_look"] for s in settings] == [False, False, False, True]
    assert [run["comparisons"][0]["significant"] for run in runs] == [False, False, False, True]
    assert "control=50" in (tmp_path / "r.md").read_text(encoding="utf-8")
    state = json.loads((tmp_path / "gs.json").read_text(encoding="utf-8"))
    assert state["planned_split"] == {"control": 50, "t": 50}
    assert validate_json_schema(state, get_schema("group-sequential-state")) == []


def test_a_planned_split_equal_to_the_first_look_changes_no_number(tmp_path: Path) -> None:
    runs = []
    for name, extra in (("bare", ()), ("planned", ("--planned-split", "control=0.9,t=0.1"))):
        folder = tmp_path / name
        folder.mkdir()
        for k, arms in enumerate(RAMP[:2]):
            data = write_arms(folder / f"{k}.json", arms)
            out = run_look_ok(folder, data, "--max-n-total", "100000", *extra)
        runs.append(out["analysis_settings"]["group_sequential"])
    bare, planned = runs
    assert "planned_split" not in bare
    assert "planned_split" not in json.loads((tmp_path / "bare" / "gs.json").read_text())
    for field in ("information_fractions", "critical_values", "alpha_spent", "repeated_p_values"):
        assert planned[field] == pytest.approx(bare[field], rel=1e-9)


def test_the_planned_split_is_fixed_at_the_first_look(tmp_path: Path) -> None:
    first, second = (write_arms(tmp_path / f"{k}.json", RAMP[k]) for k in (0, 1))
    maximum = ("--max-n-total", "100000")
    for split, message in (
        ("0.5,0.5", "must name each arm"),
        ("control=1,other=1", "exactly control, t"),
        ("control=1,t=0", "positive"),
        ("control=1000000,t=1", "at least one"),
    ):
        invoke_fails(run_look(tmp_path, first, *maximum, "--planned-split", split), 1, message)
        assert not (tmp_path / "gs.json").exists()
    run_look_ok(tmp_path, first, *maximum, "--planned-split", "control=0.5,t=0.5")
    before = (tmp_path / "gs.json").read_bytes()
    invoke_fails(
        run_look(tmp_path, second, "--planned-split", "control=0.6,t=0.4"), 1, "does not match"
    )
    assert (tmp_path / "gs.json").read_bytes() == before
    run_look_ok(tmp_path, second, "--planned-split", "control=1,t=1")

    unplanned = tmp_path / "unplanned"
    unplanned.mkdir()
    run_look_ok(unplanned, first, *maximum)
    invoke_fails(
        run_look(unplanned, second, "--planned-split", "control=0.9,t=0.1"),
        1,
        "started without --planned-split",
    )
    invoke_fails(
        run_cli("analyze", first, "--method", "fixed", "--planned-split", "control=1,t=1"),
        2,
        "--planned-split only applies to --method group-sequential",
    )


def test_a_stopped_arm_leaves_the_others_their_planned_share(tmp_path: Path) -> None:
    # 0.1 + 0.2 of 100,000 is 30,000 visitors, not the 30,001 that binary rounding would give.
    first = {"control": (3000, 150), "a": (500, 25), "b": (1500, 75)}
    data = write_arms(tmp_path / "1.json", first)
    split = "control=0.1,a=0.2,b=0.7"
    run_look_ok(tmp_path, data, "--max-n-total", "100000", "--planned-split", split)
    last = {"control": (10000, 500), "a": (20000, 1000)}
    data = write_arms(tmp_path / "2.json", last, stopped_arms=["b"])
    settings = run_look_ok(tmp_path, data)["analysis_settings"]["group_sequential"]
    assert settings["max_n_total_remaining"] == 30000
    assert settings["final_look"] is True
    assert settings["information_fractions"]["a"] == pytest.approx(1.0)


def test_a_tampered_planned_split_is_rejected(tmp_path: Path) -> None:
    data = write_arms(tmp_path / "1.json", RAMP[0])
    plan = ("--max-n-total", "100000", "--planned-split", "control=1,t=1")
    run_look_ok(tmp_path, data, *plan)
    path = tmp_path / "gs.json"
    state = json.loads(path.read_text(encoding="utf-8"))
    for split in (None, {"control": 1}, {"control": 1, "t": -1}, {"control": 2, "t": 1}):
        path.write_text(json.dumps({**state, "planned_split": split}), encoding="utf-8")
        invoke_fails(run_look(tmp_path, data), 1, "planned_split")


def test_a_test_that_spent_its_alpha_early_gives_the_rope_reading(tmp_path: Path) -> None:
    # The ramp above, with a flat treatment: look 2 spends the last of alpha and has an interval.
    looks = [
        ((9000, 360), (1000, 40)),
        ((24000, 960), (16000, 640)),
        ((34000, 1360), (26000, 1040)),
    ]
    reports = []
    for k, (control, treatment) in enumerate(looks):
        data = write_arms(
            tmp_path / f"{k}.json",
            {"control": control, "t": treatment},
            expected_split=[control[0], treatment[0]],
        )
        args = ("--max-n-total", "100000", "--rope", "0.01", "--text")
        reports.append(run_look(tmp_path, data, *args).output)
        forget_splits(tmp_path)
    reading = "the interval rules out a lift outside -1 pp to +1 pp"
    assert f"without crossing a boundary. Report that {reading}." in reports[1]
    assert f"no later look can reject for `t`, but {reading}." in reports[1]
    assert "inconclusive" not in reports[1].lower()
    # Look 3 has no boundary, so no interval of its own: it repeats look 2's reading.
    assert f"without crossing a boundary. Report that {reading} at look 2." in reports[2]
    assert "inconclusive" not in reports[2].lower()


def test_a_first_look_near_the_maximum_is_flagged_at_every_look(tmp_path: Path) -> None:
    def look(name: str, n: int) -> Path:
        return write_arms(tmp_path / name, {"control": (n, n // 25), "B": (n, n // 25)})

    out = run_look_ok(tmp_path, look("a.json", 4000), "--max-n-total", "10000")
    assert out["risk_flags"] == ["first_look_near_maximum"]
    assert validate_json_schema(out, get_schema("analyze-output")) == []
    out = run_look_ok(tmp_path, look("b.json", 5000))
    assert out["risk_flags"] == ["first_look_near_maximum"]

    (tmp_path / "below").mkdir()
    out = run_look_ok(tmp_path / "below", look("c.json", 3999), "--max-n-total", "10000")
    assert out["risk_flags"] == []


def test_new_outcomes_from_the_same_visitors_do_not_ask_for_more_visitors(tmp_path: Path) -> None:
    week1 = write_arms(tmp_path / "a.json", {"control": (5000, 200), "B": (5000, 210)})
    week2 = write_arms(tmp_path / "b.json", {"control": (5000, 400), "B": (5000, 430)})
    run_look_ok(tmp_path, week1, "--max-n-total", "20000")
    result = run_look(tmp_path, week2)
    invoke_fails(result, 1, "only their outcomes changed")
    assert "--method sequential" in result.stderr
    assert "wait for more visitors" not in result.stderr


def test_treatments_share_a_bonferroni_boundary(tmp_path: Path) -> None:
    arms = {"control": (30000, 1200), "B": (30000, 1380), "C": (30000, 1190)}
    out = run_look_ok(tmp_path, write_arms(tmp_path / "a.json", arms), "--max-n-total", "180000")
    settings = out["analysis_settings"]["group_sequential"]
    assert settings["alpha_per_comparison"] == 0.025
    expected = boundaries([0.5], 0.025, "obrien-fleming")[0][0]
    assert settings["critical_values"] == {
        "B": pytest.approx(expected),
        "C": pytest.approx(expected),
    }
    b, c = out["comparisons"]
    assert b["significant"] and not c["significant"]
    assert b["p_value"] == pytest.approx(2 * b["raw_p_value"])
    assert out["analysis_settings"]["multiple_comparisons"]["alpha_per_comparison"] == 0.025


def test_a_stopped_arm_leaves_the_others_boundaries_and_final_look(tmp_path: Path) -> None:
    """#627: the remaining arms take the looks they would have taken had B gone on.

    72,000 planned visitors are 24,000 per arm, so two remaining arms finish at 48,000.
    """
    looks: list[dict[str, tuple[int, int]]] = [
        {"control": (8000, 400), "A": (8000, 430), "B": (8000, 330)},
        {"control": (16000, 800), "A": (16000, 880), "B": (16000, 610)},
        {"control": (24000, 1200), "A": (24000, 1330), "B": (24000, 900)},
    ]
    runs = {}
    for name in ("on", "stopped"):
        folder = tmp_path / name
        folder.mkdir()
        for number, arms in enumerate(looks, 1):
            stop = name == "stopped" and number == 3
            shown = {k: v for k, v in arms.items() if not (stop and k == "B")}
            data = write_arms(
                folder / f"{number}.json", shown, **({"stopped_arms": ["B"]} if stop else {})
            )
            plan = ("--max-n-total", "72000") if number == 1 else ()
            runs[name] = run_look_ok(folder, data, *plan)
    on, stopped = (runs[k]["analysis_settings"]["group_sequential"] for k in ("on", "stopped"))
    for field in ("information_fractions", "critical_values", "alpha_spent", "repeated_p_values"):
        assert stopped[field] == {"A": on[field]["A"]}
    assert runs["stopped"]["comparisons"] == runs["on"]["comparisons"][:1]
    assert on["final_look"] and stopped["final_look"]
    assert (stopped["n_total"], stopped["max_n_total"]) == (48000, 72000)
    assert stopped["max_n_total_remaining"] == 48000
    [b] = runs["stopped"]["stopped_arms"]
    assert (b["treatment"], b["last_look"], b["comparison"]["significant"]) == ("B", 2, True)

    state = json.loads((tmp_path / "stopped" / "gs.json").read_text())
    validate_json_schema(runs["stopped"], get_schema("analyze-output"))
    validate_json_schema(state, get_schema("group-sequential-state"))
    # The state file loads again: the test is over.
    more = write_arms(tmp_path / "more.json", {"control": (30000, 1500), "A": (30000, 1600)})
    invoke_fails(run_look(tmp_path / "stopped", more), 1, "is over")


def test_the_bootstrap_cross_check_uses_the_per_comparison_level(tmp_path: Path) -> None:
    rng = np.random.default_rng(5)
    rows = [f"{arm},{v:.4f}" for arm in ("control", "B", "C") for v in rng.normal(10, 3, 40)]
    data = tmp_path / "rows.csv"
    data.write_text("\n".join(["arm,revenue", *rows]), encoding="utf-8")
    report = tmp_path / "r.md"
    flags = [
        "--max-n-total", "1000", "--primary-metric", "arpu",
        "--columns", "variant=arm,outcome=revenue", "--bootstrap-samples", "400",
        "--report", str(report),
    ]  # fmt: skip
    out = run_look_ok(tmp_path, data, *flags)
    boot = out["analysis_settings"]["input_interpretation"]["bootstrap_ci"]
    assert {b["confidence_level"] for b in boot.values()} == {0.975}
    assert "single-look, not valid across repeated looks" in report.read_text(encoding="utf-8")


def test_pocock_spending_is_recorded_and_fixed(tmp_path: Path) -> None:
    out = run_look_ok(tmp_path, DAYS[0], "--max-n-total", "72000", "--spending", "pocock")
    assert out["analysis_settings"]["group_sequential"]["spending"] == "pocock"
    invoke_fails(run_look(tmp_path, DAYS[1], "--spending", "obrien-fleming"), 1, "plan of a group")
    invoke_fails(run_look(tmp_path, DAYS[1], "--max-n-total", "80000"), 1, "--max-n-total 80000")
    second = run_look_ok(tmp_path, DAYS[1], "--spending", "pocock")
    assert second["analysis_settings"]["group_sequential"]["spending"] == "pocock"


def test_looks_must_continue_the_test(tmp_path: Path) -> None:
    run_look_ok(tmp_path, DAYS[1], "--max-n-total", "72000")
    invoke_fails(run_look(tmp_path, DAYS[0]), 1, "visitors for control decreased")
    invoke_fails(run_look(tmp_path, DAYS[1], "--rope=0.001"), 1, "adds almost no information")
    invoke_fails(run_look(tmp_path, DAYS[2], "--alpha", "0.1"), 1, "alpha: 0.05 in the state file")


def test_arpu_refunds_and_negative_observations_are_accepted(tmp_path: Path) -> None:
    # Regression for #542: cumulative ARPU revenue_sum can fall when negative observations
    # or refunds arrive, even while visitors grow.
    neg1 = tmp_path / "neg1.csv"
    neg2 = tmp_path / "neg2.csv"
    neg1.write_text("variant,revenue\ncontrol,1\ncontrol,2\nB,2\nB,3\n", encoding="utf-8")
    neg2.write_text(
        "variant,revenue\ncontrol,1\ncontrol,2\nB,2\nB,3\ncontrol,-5\nB,-4\n",
        encoding="utf-8",
    )
    run_look_ok(tmp_path, neg1, "--max-n-total", "1000")
    out = run_look_ok(tmp_path, neg2)
    assert out["analysis_settings"]["group_sequential"]["look_number"] == 2
    saved = json.loads((tmp_path / "gs.json").read_text(encoding="utf-8"))
    assert saved["looks"][1]["arms"] == {
        "control": {"visitors": 3, "revenue_sum": -2.0},
        "B": {"visitors": 3, "revenue_sum": 1.0},
    }

    # Refunds setting prior positive purchases to 0 while new buyers arrive.
    r1 = tmp_path / "r1.csv"
    r2 = tmp_path / "r2.csv"
    r1.write_text(
        "variant,revenue\ncontrol,10\ncontrol,0\ncontrol,20\ntreatment,12\ntreatment,0\ntreatment,25\n",
        encoding="utf-8",
    )
    r2.write_text(
        "variant,revenue\ncontrol,10\ncontrol,0\ncontrol,0\ntreatment,12\ntreatment,0\ntreatment,0\n"
        "control,5\ntreatment,6\n",
        encoding="utf-8",
    )
    refund_state = tmp_path / "refund.json"
    for path, extra in ((r1, ("--max-n-total", "1000")), (r2, ())):
        invoke_ok(
            "analyze", path, "--method", "group-sequential", "--experiment-name", "r",
            "--state", refund_state, "--no-config", *extra,
        )  # fmt: skip
    refund_saved = json.loads(refund_state.read_text(encoding="utf-8"))
    assert refund_saved["looks"][1]["arms"]["control"] == {"visitors": 4, "revenue_sum": 15.0}
    assert refund_saved["looks"][1]["arms"]["treatment"] == {"visitors": 4, "revenue_sum": 18.0}
    # Dropping visitors on ARPU is still rejected.
    invoke_fails(
        run_cli(
            "analyze",
            r1,
            "--method",
            "group-sequential",
            "--experiment-name",
            "r",
            "--state",
            refund_state,
            "--no-config",
            "--rope=0.001",
        ),
        1,
        "visitors for control decreased",
    )


def test_ratio_decreasing_sums_are_accepted(tmp_path: Path) -> None:
    def ratio_payload(n: int, num_b: float, den_b: float) -> dict[str, object]:
        return {
            "experiment_name": "gs_ratio",
            "primary_metric": "ratio",
            "variants": [
                {
                    "name": "control",
                    "visitors": n,
                    "numerator_sum": 500.0,
                    "numerator_sum_squares": 4000.0,
                    "denominator_sum": 120.0,
                    "denominator_sum_squares": 200.0,
                    "numerator_denominator_sum": 650.0,
                    "is_control": True,
                },
                {
                    "name": "B",
                    "visitors": n,
                    "numerator_sum": num_b,
                    "numerator_sum_squares": 5000.0,
                    "denominator_sum": den_b,
                    "denominator_sum_squares": 220.0,
                    "numerator_denominator_sum": 500.0,
                },
            ],
        }

    p1 = tmp_path / "l1.json"
    p2 = tmp_path / "l2.json"
    p1.write_text(json.dumps(ratio_payload(100, 520.0, 125.0)), encoding="utf-8")
    p2.write_text(json.dumps(ratio_payload(200, -40.0, 118.0)), encoding="utf-8")
    state = tmp_path / "ratio.gs.json"
    invoke_ok(
        "analyze",
        p1,
        "--method",
        "group-sequential",
        "--state",
        state,
        "--max-n-total",
        "1000",
        "--no-config",
    )
    out = invoke_ok(
        "analyze",
        p2,
        "--method",
        "group-sequential",
        "--state",
        state,
        "--no-config",
    )
    assert out["analysis_settings"]["group_sequential"]["look_number"] == 2
    saved = json.loads(state.read_text(encoding="utf-8"))
    assert saved["looks"][1]["arms"]["B"] == {
        "visitors": 200,
        "numerator_sum": -40.0,
        "denominator_sum": 118.0,
    }


@pytest.mark.parametrize(
    ("extra", "code", "needle"),
    [
        ((), 1, "needs --max-n-total"),
        (("--max-n-total", "72000", "--correction", "holm"), 2, "--correction holm"),
        (("--max-n-total", "1"), 2, "--max-n-total"),
    ],
)
def test_unsupported_uses_are_rejected(
    tmp_path: Path, extra: tuple[str, ...], code: int, needle: str
) -> None:
    invoke_fails(run_look(tmp_path, DAYS[0], *extra), code, needle)
    assert not (tmp_path / "gs.json").exists()


def test_the_state_and_plan_flags_belong_to_their_methods(tmp_path: Path) -> None:
    base = ("analyze", DAYS[0], "--no-config")
    invoke_fails(run_cli(*base, "--method", "group-sequential"), 2, "needs --state")
    invoke_fails(
        run_cli(*base, "--method", "sequential", "--max-n-total", "9"),
        2,
        "only applies to --method group-sequential",
    )
    validated = invoke_ok(*base, "--method", "group-sequential", "--validate-only")
    assert validated["method"] == "group-sequential"

    msprt = tmp_path / "msprt.json"
    invoke_ok(*base, "--method", "sequential", "--state", msprt)
    invoke_fails(
        run_cli(*base, "--method", "group-sequential", "--state", msprt, "--max-n-total", "9"),
        1,
        "records a sequential (mSPRT) test",
    )
    run_look_ok(tmp_path, DAYS[0], "--max-n-total", "72000")
    invoke_fails(
        run_cli(*base, "--method", "sequential", "--state", tmp_path / "gs.json"),
        1,
        "records a group-sequential test",
    )


@pytest.mark.parametrize(
    ("source", "extra", "named"),
    [("flag", ("--method", "group-sequential"), "--method group-sequential")],
)
def test_aa_points_away_from_group_sequential_whatever_set_the_method(
    tmp_path: Path, source: str, extra: tuple[str, ...], named: str
) -> None:
    arms = {"control": (10_000, 400), "treatment": (10_000, 470)}
    data = write_arms(tmp_path / "in.json", arms)
    invoke_fails(
        run_cli("analyze", data, "--aa", *extra, cwd=tmp_path),
        2,
        "--aa does not apply to group-sequential",
        named,
        "--method fixed or sequential",
    )
    assert not (tmp_path / "gs.json").exists()


def test_aa_flag_conflicts_exit_2_before_a_broken_input_is_read(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text(
        '[tool.abwise]\nmethod = "sequential"\n', encoding="utf-8"
    )
    broken = tmp_path / "broken.csv"
    broken.write_text("variant,visitors\ncontrol,abc\n", encoding="utf-8")
    state = tmp_path / "s.json"
    result = run_cli("analyze", broken, "--aa", "--state", state, cwd=tmp_path)
    invoke_fails(result, 2, "--aa cannot be combined with --state")
    assert not state.exists()


def test_a_tampered_state_file_is_rejected(tmp_path: Path) -> None:
    run_look_ok(tmp_path, DAYS[0], "--max-n-total", "72000")
    path = tmp_path / "gs.json"
    state = json.loads(path.read_text(encoding="utf-8"))
    state["looks"][0]["comparisons"]["new_checkout"]["information_fraction"] = 0.5
    path.write_text(json.dumps(state), encoding="utf-8")
    invoke_fails(run_look(tmp_path, DAYS[1]), 1, "must follow from the arms' visitors")


@pytest.mark.parametrize(("look", "p"), [(0, 1e-6), (1, 0.9)])
def test_a_repeated_p_value_on_the_wrong_side_of_the_boundary_is_rejected(
    tmp_path: Path, look: int, p: float
) -> None:
    run_look_ok(tmp_path, DAYS[0], "--max-n-total", "72000")
    run_look_ok(tmp_path, DAYS[1])
    path = tmp_path / "gs.json"
    state = json.loads(path.read_text(encoding="utf-8"))
    state["looks"][look]["comparisons"]["new_checkout"]["repeated_p_value"] = p
    path.write_text(json.dumps(state), encoding="utf-8")
    field = f"looks[{look}].comparisons.new_checkout.repeated_p_value"
    invoke_fails(run_look(tmp_path, DAYS[2]), 1, field, "critical_value")


def test_a_look_past_the_look_cap_points_to_sequential(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(group_sequential, "MAX_LOOKS", 2)
    run_look_ok(tmp_path, DAYS[0], "--max-n-total", "720000")
    run_look_ok(tmp_path, DAYS[1])
    invoke_fails(run_look(tmp_path, DAYS[2]), 1, "has had 2 looks", "--method sequential")


def test_the_state_schema_allows_as_many_looks_as_the_cli() -> None:
    looks = get_schema("group-sequential-state")["properties"]["looks"]
    assert looks["maxItems"] == group_sequential.MAX_LOOKS


# --- Planning -------------------------------------------------------------------------------


def plan(*extra: str) -> dict:
    args = ["duration", "--baseline-rate", "0.04", "--relative-mde", "0.05"]
    return invoke_ok(*args, "--daily-traffic", "10000", *extra)


@pytest.mark.parametrize(
    ("spending", "inflation"), [("obrien-fleming", 1.0247), ("pocock", 1.2126)]
)
def test_duration_inflates_the_fixed_horizon_size(spending: str, inflation: float) -> None:
    # R for five equal looks at alpha 0.05 and power 0.8 (the drift behind it is checked against
    # scipy above); Jennison & Turnbull's classical designs give 1.028 and 1.229.
    fixed = plan("--method", "fixed")
    out = plan("--method", "group-sequential", "--spending", spending)
    diag = out["diagnostics"]
    # Balanced and a small lift: the analysis statistic's variance is the planning one.
    assert diag["group_sequential_inflation"] == pytest.approx(inflation, abs=2e-4)
    assert diag["fixed_horizon_n_per_variant"] == fixed["n_per_variant"]
    assert diag["critical_values"] == pytest.approx(boundaries(EQUAL_5, 0.05, spending)[0])
    assert out["n_total"] * 0.5 < diag["expected_n_total_at_mde"] < out["n_total"]
    assert out["assumptions"]["looks"] == 5
    assert validate_json_schema(out, get_schema("duration-output")) == []


def test_arpu_duration_is_r_times_the_fixed_one() -> None:
    args = ["--metric", "arpu", "--baseline-mean", "12.5", "--baseline-sd", "25"]
    out = plan_arpu(*args, "--method", "group-sequential")
    z = NormalDist().inv_cdf(0.975) + NormalDist().inv_cdf(0.8)
    drift = drift_for_power(EQUAL_5, boundaries(EQUAL_5, 0.05, "obrien-fleming")[0], 0.8)
    r = (drift / z) ** 2
    # The looks use z, so the fixed size R scales is the z-test's, not the Welch t plan
    # `duration --method fixed` gives (#651).
    z_fixed = math.ceil(2.0 * (z * 25.0 / (12.5 * 0.05)) ** 2)
    assert out["diagnostics"]["fixed_horizon_n_per_variant"] == z_fixed
    assert plan_arpu(*args, "--method", "fixed")["n_per_variant"] == z_fixed + 1
    assert out["n_per_variant"] == math.ceil(r * z_fixed)


def plan_arpu(*extra: str) -> dict:
    args = ["duration", "--relative-mde", "0.05", "--daily-traffic", "10000"]
    return invoke_ok(*args, *extra)


def test_duration_with_a_split_and_three_arms() -> None:
    out = plan(
        "--method",
        "group-sequential",
        "--looks",
        "3",
        "--n-variants",
        "3",
        "--expected-split",
        "50,25,25",
    )
    fixed = plan("--method", "fixed", "--n-variants", "3", "--expected-split", "50,25,25")
    assert out["n_total"] >= out["diagnostics"]["group_sequential_inflation"] * fixed["n_total"]
    assert out["diagnostics"]["alpha_per_comparison"] == 0.025
    assert len(out["diagnostics"]["critical_values"]) == 3


def test_duration_scopes_its_flags() -> None:
    args = ["duration", "--baseline-rate", "0.04", "--relative-mde", "0.05"]
    args += ["--daily-traffic", "10000"]
    invoke_fails(run_cli(*args, "--method", "fixed", "--looks", "3"), 2, "--looks")
    invoke_fails(
        run_cli(*args, "--method", "group-sequential", "--sequential-tau", "0.1"),
        2,
        "--sequential-tau",
    )
    invoke_fails(
        run_cli(*args, "--method", "group-sequential", "--looks", "0"),
        1,
        "looks must be a whole number",
    )


# --- Type I error by simulation -------------------------------------------------------------


def _simulated_rejection_rate(
    rng: np.random.Generator,
    *,
    metric: str,
    fractions: list[float],
    spending: str,
    n_max: int,
    arms: int,
    reps: int,
) -> float:
    """Share of null experiments in which any treatment crosses its boundary at any look.

    Each look runs abwise's own comparison code on cumulative data drawn under H0.
    """
    critical, _ = boundaries(fractions, 0.05 / (arms - 1), spending)
    sizes = [round(t * n_max) for t in fractions]
    rejected = 0
    for _ in range(reps):
        if metric == "conversion_rate":
            draws = rng.random((arms, n_max)) < 0.05
            cum = np.cumsum(draws, axis=1)
        else:
            values = rng.exponential(10.0, (arms, n_max))  # skewed revenue, equal means
            cum = np.cumsum(values, axis=1)
            cum_sq = np.cumsum(values * values, axis=1)
        for n, c in zip(sizes, critical, strict=True):
            variants = []
            for arm in range(arms):
                variant = VariantInput(name=f"v{arm}", visitors=n)
                if metric == "conversion_rate":
                    variant.conversions = int(cum[arm, n - 1])
                else:
                    variant.revenue_sum = float(cum[arm, n - 1])
                    variant.revenue_sum_squares = float(cum_sq[arm, n - 1])
                variants.append(variant)
            variants[0].is_control = True
            inp = AnalysisInput("sim", "group-sequential", variants, primary_metric=metric)
            bounds = {v.name: c for v in variants[1:]}
            comps = _frequentist_comparisons(inp, variants[0], variants[1:], critical_values=bounds)
            if any(abs(comp.test_statistic or 0.0) >= c for comp in comps):
                rejected += 1
                break
    return rejected / reps


@pytest.mark.slow
@pytest.mark.parametrize(
    ("metric", "fractions", "spending", "arms"),
    [
        ("conversion_rate", EQUAL_5, "obrien-fleming", 2),
        ("arpu", [0.25, 0.5, 0.75, 1.0], "obrien-fleming", 2),
    ],
)
def test_type_i_error_stays_at_alpha_across_planned_looks(
    metric: str, fractions: list[float], spending: str, arms: int
) -> None:
    reps = 6000
    rate = _simulated_rejection_rate(
        np.random.default_rng(185),
        metric=metric,
        fractions=fractions,
        spending=spending,
        n_max=8000,
        arms=arms,
        reps=reps,
    )
    se = math.sqrt(0.05 * 0.95 / reps)
    # The family-wise rate is at most alpha (Bonferroni is conservative across treatments);
    # with one treatment it is alpha up to simulation error.
    assert rate <= 0.05 + 3 * se
    assert rate >= 0.05 - 3 * se - (0.01 if arms > 2 else 0.0)


@pytest.mark.slow
def test_type_i_error_stays_at_alpha_when_a_ramp_follows_its_planned_split() -> None:
    looks = [{arm: n for arm, (n, _) in arms.items()} for arms in RAMP]
    fractions = information_fractions(looks, "control", "t", 100_000, {"control": 1, "t": 1})
    critical, _ = boundaries(fractions, 0.05, "obrien-fleming", final=True)
    sizes = np.array([list(look.values()) for look in looks])
    reps, rng = 20_000, np.random.default_rng(558)
    added = np.diff(sizes, axis=0, prepend=0)
    counts = np.cumsum(rng.binomial(added, 0.04, (reps, *added.shape)), axis=1)
    rejected = 0
    for run in counts:
        for n, x, c in zip(sizes, run, critical, strict=True):
            control, treatment = (
                VariantInput(name=name, visitors=int(n[i]), conversions=int(x[i]))
                for i, name in enumerate(("control", "t"))
            )
            control.is_control = True
            inp = AnalysisInput("sim", "group-sequential", [control, treatment])
            [comp] = _frequentist_comparisons(inp, control, [treatment], critical_values={"t": c})
            if abs(comp.test_statistic or 0.0) >= c:
                rejected += 1
                break
    assert rejected / reps == pytest.approx(0.05, abs=3 * math.sqrt(0.05 * 0.95 / reps))


@pytest.mark.slow
def test_a_skewed_conversion_plan_reaches_its_power() -> None:
    # 1% -> 2% with a 90/10 split: the analysis SE (the larger of the pooled null and the
    # unpooled one) is far from the two-proportion planning variance, so the plan is solved for
    # the analysis statistic. Scaling the fixed-horizon plan by R gave 11,610 visitors and ~64%.
    args = ["--baseline-rate", "0.01", "--relative-mde", "1.0", "--expected-split", "0.9,0.1"]
    out = plan("--method", "group-sequential", *args)
    n_c, n_t = out["n_by_variant"]
    critical, _ = boundaries(EQUAL_5, 0.05, "obrien-fleming")
    rng = np.random.default_rng(1850)
    reps, rejected = 4000, 0
    for _ in range(reps):
        cum_c = np.cumsum(rng.random(n_c) < 0.01)
        cum_t = np.cumsum(rng.random(n_t) < 0.02)
        for t, c in zip(EQUAL_5, critical, strict=True):
            m_c, m_t = round(t * n_c), round(t * n_t)
            variants = [
                VariantInput("control", m_c, int(cum_c[m_c - 1]), is_control=True),
                VariantInput("B", m_t, int(cum_t[m_t - 1])),
            ]
            inp = AnalysisInput("sim", "group-sequential", variants)
            (comp,) = _frequentist_comparisons(
                inp, variants[0], variants[1:], critical_values={"B": c}
            )
            if abs(comp.test_statistic or 0.0) >= c:
                rejected += (comp.test_statistic or 0.0) > 0
                break
    assert rejected / reps >= 0.8 - 3 * math.sqrt(0.8 * 0.2 / reps)


def test_aa_check_reads_a_crossed_boundary_as_a_false_positive(tmp_path: Path) -> None:
    """#307: the Python API's A/A check must not read a group-sequential look as Bayesian."""
    from dataclasses import replace

    from abwise.decision import evaluate_aa_check
    from abwise.engine import analyze, effective_correction, parse_payload

    payload = json.loads(
        write_arms(
            tmp_path / "look.json",
            {"control": (20000, 800), "B": (20000, 1100)},
            method="group-sequential",
        ).read_text()
    )
    inp = parse_payload(payload)
    history = GroupSequentialHistory.open(
        str(tmp_path / "gs.json"), max_n_total=40000, spending=None
    )
    history.check(inp, correction=effective_correction(inp), force=False)
    result = analyze(inp, history=history)
    assert [c.significant for c in result.comparisons] == [True]

    check = evaluate_aa_check(result, inp)
    assert check["null_preserved"] is False and check["passed"] is False
    with pytest.raises(ValueError, match="'bogus'"):
        evaluate_aa_check(result, replace(inp, method="bogus"))


class TestGroupSequentialSrmFailedLooks:
    """Issue #619: an SRM-failed look must be recorded and excluded from later verdicts."""

    SRM_BAD_LOOK_1 = {"control": (10000, 1000), "B": (12000, 1400)}
    SRM_OK_LOOK_2 = {"control": (25000, 2500), "B": (25000, 2525)}
    SRM_OK_LOOK_3 = {"control": (40000, 4000), "B": (40000, 4030)}

    def _run_gs_look(
        self, tmp_path: Path, name: str, arms: dict[str, tuple[int, int]], *extra: str
    ) -> dict:
        path = write_arms(tmp_path / f"{name}.json", arms, method="group-sequential")
        state = tmp_path / "gs.state.json"
        return invoke_ok(
            "analyze",
            path,
            "--method",
            "group-sequential",
            "--no-config",
            "--state",
            state,
            *extra,
        )

    def test_srm_failed_look_crossing_does_not_leak_into_later_looks(self, tmp_path: Path) -> None:
        out1 = self._run_gs_look(
            tmp_path, "look1", self.SRM_BAD_LOOK_1, "--max-n-total", "80000", "--spending", "pocock"
        )
        assert out1["srm"]["passed"] is False
        assert "srm_detected" in out1["risk_flags"]
        assert out1["comparisons"][0]["significant"] is True
        assert out1["analysis_settings"]["group_sequential"]["srm_failed_looks"] == [1]

        state1 = json.loads((tmp_path / "gs.state.json").read_text(encoding="utf-8"))
        assert state1["looks"][0]["srm_passed"] is False
        assert state1["looks"][0]["srm_p_value"] == pytest.approx(out1["srm"]["p_value"])

        out2 = self._run_gs_look(tmp_path, "look2", self.SRM_OK_LOOK_2)
        comp2 = out2["comparisons"][0]
        gs2 = out2["analysis_settings"]["group_sequential"]
        assert out2["srm"]["passed"] is True
        assert "srm_detected" not in out2["risk_flags"]
        assert comp2["significant"] is False
        assert gs2["first_crossing_look"]["B"] is None
        assert gs2["running_intervals"]["B"] == {
            "ci_low": comp2["ci_low"],
            "ci_high": comp2["ci_high"],
            "null_reason": None,
        }
        assert gs2["srm_failed_looks"] == [1]

        report = tmp_path / "look3.md"
        out3 = self._run_gs_look(tmp_path, "look3", self.SRM_OK_LOOK_3, "--report", str(report))
        comp3 = out3["comparisons"][0]
        gs3 = out3["analysis_settings"]["group_sequential"]
        assert comp3["significant"] is False
        assert gs3["first_crossing_look"]["B"] is None
        assert gs3["srm_failed_looks"] == [1]
        assert gs3["running_intervals"]["B"] == {
            "ci_low": max(comp2["ci_low"], comp3["ci_low"]),
            "ci_high": min(comp2["ci_high"], comp3["ci_high"]),
            "null_reason": None,
        }
        assert validate_json_schema(out3, get_schema("analyze-output")) == []
        state3 = json.loads((tmp_path / "gs.state.json").read_text(encoding="utf-8"))
        assert validate_json_schema(state3, get_schema("group-sequential-state")) == []
        text = report.read_text(encoding="utf-8")
        assert "SRM failed at look(s): 1" in text

    def test_older_group_sequential_state_without_srm_fields_loads_cleanly(
        self, tmp_path: Path
    ) -> None:
        self._run_gs_look(
            tmp_path,
            "look1",
            {"control": (10000, 1000), "B": (10000, 1200)},
            "--max-n-total",
            "60000",
            "--spending",
            "pocock",
        )
        state_path = tmp_path / "gs.state.json"
        state = json.loads(state_path.read_text(encoding="utf-8"))
        state["looks"][0].pop("srm_passed", None)
        state["looks"][0].pop("srm_p_value", None)
        state_path.write_text(json.dumps(state), encoding="utf-8")

        out2 = self._run_gs_look(tmp_path, "look2", {"control": (20000, 2000), "B": (20000, 2050)})
        gs2 = out2["analysis_settings"]["group_sequential"]
        assert gs2["srm_failed_looks"] == []
        assert gs2["first_crossing_look"]["B"] == 1
        assert out2["comparisons"][0]["significant"] is True
        assert validate_json_schema(out2, get_schema("analyze-output")) == []
        state2 = json.loads(state_path.read_text(encoding="utf-8"))
        assert validate_json_schema(state2, get_schema("group-sequential-state")) == []
