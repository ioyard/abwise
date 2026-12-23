"""``--planned-n-total``: early reads are held and late ones flagged (#489)."""

import json
from typing import Any

import pytest
from conftest import invoke_fails, run_cli

EARLY, LATE, PEEK = "before_planned_sample", "past_planned_sample", "fixed_horizon_peeking"
# 800 per arm with no clear effect (fixed: do_not_ship) and a tiny arm that looks like a win.
FLAT = [("control", 800, 32), ("treatment", 800, 37)]
TINY_WIN = [("control", 9, 1), ("treatment", 9, 6)]


def _payload(arms: list[tuple[str, int, int]], **settings: Any) -> dict[str, Any]:
    return {
        "variants": [
            {"name": name, "visitors": n, "conversions": x, "is_control": name == "control"}
            for name, n, x in arms
        ],
        **settings,
    }


def _run(payload: dict[str, Any], *args: str) -> dict[str, Any]:
    result = run_cli("analyze", "-", "--no-config", *args, stdin=json.dumps(payload))
    assert result.exit_code == 0, result.output
    return json.loads(result.stdout)


@pytest.mark.parametrize(
    ("arms", "method", "unplanned"),
    [
        (FLAT, "fixed", "do_not_ship"),
        (TINY_WIN, "fixed", "ship_treatment"),
        (TINY_WIN, "bayesian", "ship_treatment"),
    ],
)
def test_early_read_is_held_and_changes_no_estimate(
    arms: list[tuple[str, int, int]], method: str, unplanned: str
) -> None:
    args = ("--method", method, "--recommend")
    before = _run(_payload(arms), *args)
    after = _run(_payload(arms), *args, "--planned-n-total", "300000")
    assert before["recommendation"]["action"] == unplanned
    assert after["recommendation"]["action"] == "continue_collecting_data"
    assert after["recommendation"]["evidence"] == {"kind": "rule", "value": None}
    assert EARLY in after["risk_flags"]
    assert after["comparisons"] == before["comparisons"]
    assert after["bayesian_arms"] == before["bayesian_arms"]
    assert after["analysis_settings"]["planned_n_total"] == 300000
    assert after["analysis_settings"]["input_hash"] != before["analysis_settings"]["input_hash"]


@pytest.mark.parametrize("method", ["fixed", "bayesian"])
@pytest.mark.parametrize(
    ("n_total", "flag"),
    [(999, EARLY), (1000, None), (1100, None), (1101, LATE)],
)
def test_boundaries_at_the_plan_and_ten_percent_past_it(
    method: str, n_total: int, flag: str | None
) -> None:
    control = n_total // 2
    arms = [("control", control, 20), ("treatment", n_total - control, 60)]
    out = _run(_payload(arms, method=method, planned_n_total=1000, look_id="final"), "--recommend")
    assert {EARLY, LATE} & set(out["risk_flags"]) == ({flag} if flag else set())
    # The plan, not the look label, decides whether a fixed read is a peek.
    assert (PEEK in out["risk_flags"]) == (method == "fixed" and flag == EARLY)
    held = out["recommendation"]["action"] == "continue_collecting_data"
    assert held == (flag == EARLY)


def test_early_fixed_read_is_peeking_without_a_look_id() -> None:
    out = _run(_payload(FLAT), "--method", "fixed", "--planned-n-total", "300000")
    assert PEEK in out["risk_flags"]


@pytest.mark.parametrize("method", ["fixed", "bayesian"])
def test_data_quality_and_guardrail_failures_come_before_the_hold(method: str) -> None:
    args = ("--method", method, "--recommend", "--planned-n-total", "300000")
    srm = _run(_payload([("control", 1000, 40), ("treatment", 800, 37)]), *args)
    assert srm["recommendation"]["action"] == "investigate_data_quality"
    guardrail = {
        "name": "latency",
        "direction": "decrease",
        "control": 100.0,
        "treatment": 150.0,
        "max_relative_change": 0.1,
    }
    failed = _run(_payload(FLAT, guardrails=[guardrail]), *args)
    assert failed["recommendation"]["action"] == "do_not_ship"
    assert EARLY in failed["risk_flags"]


@pytest.mark.parametrize("method", ["sequential", "group-sequential"])
def test_other_methods_reject_the_plan(method: str) -> None:
    flag = run_cli("analyze", "-", "--method", method, "--planned-n-total", "1000", stdin="{}")
    invoke_fails(flag, 2, "--planned-n-total only applies to --method fixed or bayesian")
    # --method overriding the file's own method must not silently drop the plan.
    payload = json.dumps(_payload(FLAT, method="fixed", planned_n_total=1000))
    field = run_cli("analyze", "-", "--method", method, "--validate-only", stdin=payload)
    invoke_fails(field, 1, "planned_n_total only applies when method is 'fixed' or 'bayesian'")


@pytest.mark.parametrize("planned", [1, 1000.5, True, "1000"])
def test_invalid_plan_is_rejected(planned: object) -> None:
    payload = json.dumps(_payload(FLAT, method="fixed", planned_n_total=planned))
    result = run_cli("analyze", "-", stdin=payload)
    invoke_fails(result, 1, "planned_n_total must be a whole number >= 2")


def test_report_says_the_test_is_still_running() -> None:
    args = ("analyze", "-", "--method", "fixed", "--planned-n-total", "300000", "--text")
    for extra in ((), ("--recommend",)):
        report = run_cli(*args, *extra, stdin=json.dumps(_payload(FLAT))).stdout
        assert "`1,600` of `300,000` visitors" in report
        assert "decide once, at 300,000 visitors" in report
        assert "for this planned look" not in report
        assert "abwise duration" not in report
