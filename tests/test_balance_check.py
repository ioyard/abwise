"""`balance=`: do the arms hold the same mix of a declared pre-exposure column (#856)?"""

from __future__ import annotations

import json

import numpy as np
import pytest
from conftest import invoke_ok, run_cli
from scipy.stats import chi2_contingency
from test_schema import validate_json_schema

from abwise.balance import balance_check
from abwise.schemas import get_schema

MAP = "variant=variant,outcome=purchased"
ANALYZE = ("analyze", "--no-config")
FIXED = (*ANALYZE, "--method", "fixed")


def _rows(cells: dict[tuple[str, str], tuple[int, int]]) -> str:
    """CSV with, per (arm, device), ``n`` rows of which ``x`` purchased."""
    lines = ["user_id,variant,device,purchased"]
    for (arm, device), (n, x) in cells.items():
        lines += [f"{len(lines) + i},{arm},{device},{int(i < x)}" for i in range(n)]
    return "\n".join(lines) + "\n"


# No effect in either segment (10% and 30%), but treatment holds more desktop users.
SHIFTED = _rows(
    {
        ("control", "desktop"): (800, 240),
        ("control", "mobile"): (1200, 120),
        ("treatment", "desktop"): (1400, 420),
        ("treatment", "mobile"): (600, 60),
    }
)
EVEN = _rows(
    {
        ("control", "desktop"): (1000, 300),
        ("control", "mobile"): (1000, 100),
        ("treatment", "desktop"): (990, 390),
        ("treatment", "mobile"): (1010, 180),
    }
)


def _run(*args: object, stdin: str, schema: str = "analyze-output") -> dict:
    out = invoke_ok(*args, stdin=stdin)
    assert validate_json_schema(out, get_schema(schema)) == []
    return out


def _check(out: dict) -> dict:
    return out["analysis_settings"]["input_interpretation"]["balance_check"]


@pytest.mark.parametrize("method", ["fixed", "sequential", "bayesian"])
def test_a_shifted_mix_blocks_the_ship_it_would_otherwise_cause(method):
    args = (*ANALYZE, "-", "--method", method, "--recommend", "--columns")
    unchecked = _run(*args, MAP, stdin=SHIFTED)
    assert unchecked["recommendation"]["action"] == "ship_treatment"
    assert "attribute_imbalance" in unchecked["not_checked"]

    out = _run(*args, MAP + ",balance=device", stdin=SHIFTED)
    rec = out["recommendation"]
    assert rec["action"] == "investigate_data_quality"
    assert out["risk_flags"] == rec["risk_flags"] == ["attribute_imbalance"]
    assert "attribute_imbalance" not in out["not_checked"]
    assert "'mobile' is 60.0% of control and 30.0% of treatment" in rec["rationale"]
    assert "could have changed the balance= column" in rec["next_best_action"]
    assert "or the arms record the column differently" in rec["next_best_action"]
    assert out["comparisons"] == unchecked["comparisons"]
    assert out["stratified"] is None
    assert out["analysis_settings"]["input_hash"] == unchecked["analysis_settings"]["input_hash"]


def test_a_shifted_mix_fails_aa_and_validation_and_shows_in_the_report(tmp_path):
    columns = ("--columns", MAP + ",balance=device")
    aa = _run(*FIXED, "-", "--aa", *columns, stdin=SHIFTED)
    assert aa["aa_check"]["passed"] is False
    assert "the mix of 'device' differs across arms" in aa["aa_check"]["reason"]

    validation = _run(
        *FIXED, "-", "--validate-only", *columns, stdin=SHIFTED, schema="validate-output"
    )
    assert validation["risk_flags"] == ["attribute_imbalance"]

    report = tmp_path / "report.md"
    invoke_ok(*FIXED, "-", *columns, "--report", report, stdin=SHIFTED)
    text = report.read_text()
    assert "- Balance of `device`: failed (`attribute_imbalance`" in text
    assert "Data quality warning" in text


def test_a_balanced_mix_still_ships():
    out = _run(
        *FIXED, "-", "--recommend", "--columns", MAP + ",balance=device,unit=user_id", stdin=EVEN
    )
    assert out["recommendation"]["action"] == "ship_treatment"
    assert out["risk_flags"] == []
    check = _check(out)
    assert check["passed"] is True
    assert {row["level"]: row["shares"] for row in check["levels"]} == {
        "desktop": {"control": 0.5, "treatment": 0.495},
        "mobile": {"control": 0.5, "treatment": 0.505},
    }


def test_ratio_rows_are_checked_and_rows_without_an_outcome_are_not():
    lines = ["arm,plan,clicks,views"]
    for arm, free in (("control", 60), ("treatment", 30)):
        lines += [
            f"{arm},{'free' if i < free else 'paid'},{i % 5},{10 + i % 3}" for i in range(100)
        ]
    lines += ["treatment,free,,10"] * 30
    out = _run(
        *FIXED,
        "-",
        "--columns",
        "variant=arm,numerator=clicks,denominator=views,balance=plan",
        stdin="\n".join(lines) + "\n",
    )
    p_value = chi2_contingency([[60, 40], [30, 70]], correction=False).pvalue
    assert _check(out)["p_value"] == pytest.approx(p_value, rel=1e-10)


@pytest.mark.parametrize(
    ("value", "reason"), [("ios", "Every row holds the same value"), (None, "Fewer than two")]
)
def test_a_column_that_cannot_be_tested_is_reported_as_not_checked(value, reason):
    rows = "variant,plan,purchased\n" + "".join(
        f"{'control' if i % 2 else 'treatment'},{value or f'u{i}'},{int(i % 10 < 2)}\n"
        for i in range(400)
    )
    out = _run(*FIXED, "-", "--aa", "--columns", MAP + ",balance=plan", stdin=rows)
    check = _check(out)
    assert (check["passed"], check["p_value"]) == (None, None)
    assert reason in check["null_reason"]
    assert reason in out["aa_check"]["reason"]
    assert "attribute_imbalance" in out["not_checked"]
    assert out["risk_flags"] == []


@pytest.mark.parametrize(
    ("columns", "message"),
    [
        ("variant=arm,visitors=n,conversions=x,balance=device", "balance= is for row-level data"),
        ("variant=arm,outcome=x,balance=x", "mapped to more than one role"),
        ("variant=arm,outcome=x,balance=device,balance=n", "mapped more than once"),
    ],
)
def test_mappings_that_do_not_fit_are_rejected(columns, message):
    res = run_cli(
        *FIXED, "-", "--columns", columns, stdin="arm,n,x,device\na,10,1,ios\nb,10,1,ios\n"
    )
    assert res.exit_code == 2
    assert message in res.output


def test_the_suggested_mapping_keeps_the_balance_column():
    res = run_cli(
        *FIXED, "-", "--columns", "variant=variant,outcome=nope,balance=device", stdin=EVEN
    )
    assert res.exit_code == 2
    assert "unit=user_id,variant=variant,outcome=purchased,balance=device" in res.output


def test_values_that_differ_only_by_case_are_rejected():
    res = run_cli(
        *FIXED,
        "-",
        "--columns",
        MAP + ",balance=device",
        stdin=SHIFTED.replace("control,mobile", "control,Mobile"),
    )
    assert res.exit_code == 1
    assert "'Mobile' vs 'mobile'" in res.output


def test_a_positional_column_headed_balance_is_still_read_as_money():
    out = invoke_ok(
        *FIXED,
        "-",
        stdin="variant,visitors,balance,balance_sq\ncontrol,1000,5000,30000\nb,1000,5100,31000\n",
    )
    assert out["analysis_settings"]["primary_metric"] == "arpu"


def _codes(table: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    arm, level = np.indices(table.shape)
    counts = table.ravel()
    return np.repeat(level.ravel(), counts), np.repeat(arm.ravel(), counts)


def _check_table(table: np.ndarray) -> dict:
    """The check on an arms x levels table whose last level is blank."""
    level_codes, arm_codes = _codes(table)
    levels = [f"l{i}" for i in range(table.shape[1] - 1)]
    arms = [f"a{i}" for i in range(table.shape[0])]
    return balance_check("c", levels, level_codes, arms, arm_codes)


@pytest.mark.parametrize("arms", [2, 3])
def test_matches_scipy_with_rare_levels_pooled_and_blanks_as_a_level(arms):
    rng = np.random.default_rng(arms)
    weights = np.array([50, 30, 10, 5, 0.03, 0.03, 0.03, 0.03, 4])
    table = rng.multinomial(20_000, weights / weights.sum(), size=arms)
    table[1:] //= 2
    rare = table.sum(axis=0) * table.sum(axis=1).min() / table.sum() < 5
    assert 0 < rare.sum() < 5
    pooled = np.column_stack([table[:, ~rare], table[:, rare].sum(axis=1)])
    expected = chi2_contingency(pooled, correction=False)
    check = _check_table(table)
    assert check["pooled"]["tested"] is True
    assert check["pooled"]["levels"] == rare.sum()
    assert check["chi2_statistic"] == pytest.approx(expected.statistic, rel=1e-10)
    assert check["p_value"] == pytest.approx(expected.pvalue, rel=1e-8)
    assert check["degrees_of_freedom"] == expected.dof
    assert None in [row["level"] for row in check["levels"]]


def test_a_wide_column_tests_every_level_and_lists_the_20_that_differ_most():
    table = np.full((2, 60), 100)
    table[0, 40] = 200
    check = _check_table(table)
    assert check["degrees_of_freedom"] == 59
    assert len(check["levels"]) == 20
    assert check["levels"][0]["level"] == "l40"


@pytest.mark.slow
@pytest.mark.parametrize(
    ("split", "levels", "limit"),
    [
        ([1, 1], [0.6, 0.4], 0.0015),
        ([9, 1], 1 / np.arange(1, 41), 0.002),
        # The rare level expects just over 5 rows in the small arm: the worst case for chi-square.
        ([99, 1], [0.988, 0.012], 0.0028),
    ],
)
def test_false_alarms_stay_near_the_threshold(split, levels, limit):
    rng = np.random.default_rng(856)
    cells = np.outer(np.array(split) / sum(split), np.array(levels) / sum(levels))
    reps, n = 20_000, 50_000 if split[0] == 99 else 5_000
    failed = sum(
        _check_table(np.column_stack([t.reshape(cells.shape), np.zeros(2, int)]))["passed"] is False
        for t in rng.multinomial(n, cells.ravel(), size=reps)
    )
    assert failed / reps < limit


def test_json_metadata_of_the_wrong_shape_is_a_clear_error():
    payload = {
        "method": "fixed",
        "variants": [
            {"name": "control", "visitors": 100, "conversions": 10},
            {"name": "b", "visitors": 100, "conversions": 12},
        ],
        "input_interpretation": {"balance_check": {"levels": 3}},
    }
    res = run_cli(*ANALYZE, "-", stdin=json.dumps(payload))
    assert res.exit_code == 1
    assert "input_interpretation.balance_check.levels" in res.output
