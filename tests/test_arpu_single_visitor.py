"""An ARPU arm with fewer than 2 visitors has no variance estimate (issue #243).

Every method reports it the same way: ``insufficient_arpu_variance`` in ``risk_flags``, no
p-value and no verdict for that comparison, while the other arms are still analysed. An opted-in
recommendation leaves such an arm out of the decision instead of letting it block or decide one.
"""

from __future__ import annotations

import json

import pytest
from conftest import arpu_variant, invoke_ok

from abwise.engine import analyze, parse_payload


def _payload(method: str, variants: list[dict], **extra: object) -> dict:
    sampling = {"samples": 20_000, "random_seed": 7} if method == "bayesian" else {}
    return {
        "experiment_name": "one_visitor",
        "method": method,
        "primary_metric": "arpu",
        "expected_split": [v["visitors"] for v in variants],
        "variants": variants,
        **sampling,
        **extra,
    }


def _recommend(method: str, threshold: float = 0.95) -> dict:
    if method != "bayesian":  # The thresholds only apply under bayesian (#438).
        return {"decision_policy": {"enabled": True}}
    return {
        "decision_policy": {
            "enabled": True,
            "bayes_prob_beats_control": threshold,
            "max_relative_expected_loss": 0.01,
        }
    }


def test_cli_one_visitor_arms_are_flagged_with_no_p_value(tmp_path) -> None:
    payload = {
        "experiment_name": "one",
        "primary_metric": "arpu",
        "variants": [
            {
                "name": "control",
                "visitors": 1,
                "revenue_sum": 5,
                "revenue_sum_squares": 25,
                "is_control": True,
            },
            {
                "name": "treatment",
                "visitors": 1,
                "revenue_sum": 9,
                "revenue_sum_squares": 81,
                "is_control": False,
            },
        ],
    }
    path = tmp_path / "one.json"
    path.write_text(json.dumps(payload))

    out = invoke_ok("analyze", str(path), "--method", "fixed")
    assert "insufficient_arpu_variance" in out["risk_flags"]
    comp = out["comparisons"][0]
    assert comp["p_value"] is None
    assert comp["raw_p_value"] is None
    assert comp["significant"] is None


@pytest.mark.parametrize("method", ("fixed", "sequential"))
def test_other_arms_are_still_analysed_next_to_a_one_visitor_arm(method: str) -> None:
    variants = [
        arpu_variant("control", 200, 10.0, 2.0, is_control=True),
        arpu_variant("solo", 1, 50.0, 0.0),
        arpu_variant("worse", 200, 8.0, 2.0),
    ]
    res = analyze(parse_payload(_payload(method, variants)))

    assert "insufficient_arpu_variance" in res.risk_flags
    solo, worse = res.comparisons
    assert (solo.p_value, solo.raw_p_value, solo.significant) == (None, None, None)
    assert (solo.ci_low, solo.ci_high) == (None, None)
    assert worse.p_value is not None and worse.p_value < 1e-6
    assert worse.significant is True


def test_bayesian_one_visitor_arm_does_not_block_do_not_ship() -> None:
    variants = [
        arpu_variant("control", 200, 10.0, 2.0, is_control=True),
        arpu_variant("solo", 1, 50.0, 0.0),
        arpu_variant("worse", 200, 8.0, 2.0),
    ]
    res = analyze(parse_payload(_payload("bayesian", variants, **_recommend("bayesian"))))

    assert res.recommendation is not None
    assert res.recommendation.action == "do_not_ship"
    worse = res.comparisons[1]
    assert res.recommendation.evidence.value == worse.probability_beats_control
    assert "solo" in res.recommendation.rationale


def test_sequential_one_visitor_arm_does_not_block_stop_and_rollback() -> None:
    variants = [
        arpu_variant("control", 200, 10.0, 2.0, is_control=True),
        arpu_variant("solo", 1, 50.0, 0.0),
        arpu_variant("worse", 200, 8.0, 2.0),
    ]
    res = analyze(parse_payload(_payload("sequential", variants, **_recommend("sequential"))))

    assert res.recommendation is not None
    assert res.recommendation.action == "stop_and_rollback"


def test_bayesian_continue_evidence_ignores_a_one_visitor_arm() -> None:
    variants = [
        arpu_variant("control", 200, 10.0, 2.0, is_control=True),
        arpu_variant("solo", 1, 50.0, 0.0),
        arpu_variant("close", 200, 10.1, 2.0),
    ]
    res = analyze(parse_payload(_payload("bayesian", variants, **_recommend("bayesian"))))

    assert res.recommendation is not None
    assert res.recommendation.action == "continue_collecting_data"
    close = res.comparisons[1]
    assert res.recommendation.evidence.value == close.probability_beats_control
    assert "insufficient_arpu_variance" in res.recommendation.risk_flags


@pytest.mark.parametrize("method", ["fixed", "bayesian"])
def test_recommendation_with_no_decidable_arm_continues_on_no_statistic(method: str) -> None:
    variants = [
        arpu_variant("control", 1, 5.0, 0.0, is_control=True),
        arpu_variant("treatment", 200, 50.0, 2.0),
    ]
    res = analyze(parse_payload(_payload(method, variants, **_recommend(method))))

    assert res.recommendation is not None
    assert res.recommendation.action == "continue_collecting_data"
    assert res.recommendation.evidence.kind == "rule"
    assert res.recommendation.evidence.value is None
    assert "insufficient_arpu_variance" in res.recommendation.risk_flags


def test_sequential_state_records_a_one_visitor_arm_and_reads_it_back(tmp_path) -> None:
    state = tmp_path / "state.json"
    looks = [
        [
            arpu_variant("control", 200, 10.0, 2.0, is_control=True),
            arpu_variant("solo", 1, 50.0, 0.0),
        ],
        [
            arpu_variant("control", 400, 10.0, 2.0, is_control=True),
            arpu_variant("solo", 1, 50.0, 0.0),
        ],
        [
            arpu_variant("control", 600, 10.0, 2.0, is_control=True),
            arpu_variant("solo", 600, 10.0, 2.0),
        ],
    ]
    outputs = []
    for i, variants in enumerate(looks):
        path = tmp_path / f"look{i}.json"
        payload = _payload("sequential", variants)
        del payload["expected_split"]
        path.write_text(json.dumps(payload))
        outputs.append(
            invoke_ok("analyze", str(path), "--method", "sequential", "--state", str(state))
        )

    assert [o["comparisons"][0]["p_value"] is None for o in outputs] == [True, True, False]
    assert "insufficient_arpu_variance" not in outputs[2]["risk_flags"]


def test_group_sequential_one_visitor_arm_has_no_p_value_across_looks(tmp_path) -> None:
    state = tmp_path / "gs.json"
    looks = [
        [
            arpu_variant("control", 200, 10.0, 2.0, is_control=True),
            arpu_variant("solo", 1, 50.0, 0.0),
        ],
        [
            arpu_variant("control", 400, 10.0, 2.0, is_control=True),
            arpu_variant("solo", 1, 50.0, 0.0),
        ],
    ]
    for i, variants in enumerate(looks):
        path = tmp_path / f"look{i}.json"
        payload = _payload("group-sequential", variants)
        del payload["expected_split"]
        path.write_text(json.dumps(payload))
        args = ["analyze", str(path), "--method", "group-sequential", "--state", str(state)]
        out = invoke_ok(*([*args, "--max-n-total", "2000"] if i == 0 else args))
        comp = out["comparisons"][0]
        assert (comp["p_value"], comp["raw_p_value"], comp["significant"]) == (None, None, None)
        assert "insufficient_arpu_variance" in out["risk_flags"]


@pytest.mark.parametrize(("method", "solo"), [("fixed", "control"), ("bayesian", "treatment")])
def test_one_visitor_arm_beside_a_constant_arm_is_flagged_not_rejected(
    method: str, solo: str
) -> None:
    # 1000 users who all paid 5.00 hide a variance the revenue sums cannot resolve (#240), but
    # against a one-visitor arm there is no test for that variance to fake: one outcome only.
    big = {"visitors": 1000, "revenue_sum": 5000.0, "revenue_sum_squares": 25000.0}
    one = {"visitors": 1, "revenue_sum": 5.0, "revenue_sum_squares": 25.0}
    variants = [
        {"name": "control", "is_control": True, **(one if solo == "control" else big)},
        {"name": "treatment", "is_control": False, **(one if solo == "treatment" else big)},
    ]
    res = analyze(parse_payload(_payload(method, variants)))

    assert "insufficient_arpu_variance" in res.risk_flags
    if method != "bayesian":
        assert res.comparisons[0].p_value is None


def test_untested_comparison_says_why_in_null_reason() -> None:
    variants = [
        arpu_variant("control", 200, 10.0, 2.0, is_control=True),
        arpu_variant("solo", 1, 50.0, 0.0),
        arpu_variant("worse", 200, 8.0, 2.0),
    ]
    solo, worse = analyze(parse_payload(_payload("fixed", variants))).comparisons

    assert solo.null_reason is not None and "fewer than 2 visitors" in solo.null_reason
    assert "solo" in solo.null_reason
    assert worse.null_reason is None


def test_group_sequential_untested_comparison_says_why_in_null_reason(tmp_path) -> None:
    variants = [
        arpu_variant("control", 1, 10.0, 0.0, is_control=True),
        arpu_variant("treatment", 200, 8.0, 2.0),
    ]
    path = tmp_path / "look.json"
    payload = _payload("group-sequential", variants)
    del payload["expected_split"]
    path.write_text(json.dumps(payload))
    out = invoke_ok(
        "analyze",
        str(path),
        "--method",
        "group-sequential",
        "--state",
        str(tmp_path / "gs.json"),
        "--max-n-total",
        "2000",
    )
    comp = out["comparisons"][0]
    assert comp["p_value"] is None
    assert "control" in comp["null_reason"]


def _stratified_payload(method: str) -> dict:
    """Two strata; the treatment arm of the first has one visitor."""
    return {
        "experiment_name": "stratified_one_visitor",
        "method": method,
        "primary_metric": "arpu",
        "strata": [
            {
                "name": "mobile",
                "variants": [
                    {
                        "name": "control",
                        "is_control": True,
                        "visitors": 5,
                        "revenue_sum": 50.0,
                        "revenue_sum_squares": 500.0,
                    },
                    {
                        "name": "treatment",
                        "is_control": False,
                        "visitors": 1,
                        "revenue_sum": 3.0,
                        "revenue_sum_squares": 9.0,
                    },
                ],
            },
            {
                "name": "desktop",
                "variants": [
                    {
                        "name": "control",
                        "is_control": True,
                        "visitors": 10,
                        "revenue_sum": 100.0,
                        "revenue_sum_squares": 1000.0,
                    },
                    {
                        "name": "treatment",
                        "is_control": False,
                        "visitors": 10,
                        "revenue_sum": 120.0,
                        "revenue_sum_squares": 1440.0,
                    },
                ],
            },
        ],
    }


@pytest.mark.parametrize("method", ("fixed", "sequential"))
def test_stratified_overall_leaves_an_untestable_arpu_comparison_null(method):
    """The stratified overall follows the same contract as the unstratified one (#306)."""
    res = analyze(parse_payload(_stratified_payload(method)))
    assert "insufficient_arpu_variance" in res.risk_flags
    assert res.stratified is not None
    row = res.stratified.overall[0]
    assert row.raw_p_value is None
    assert row.p_value is None
    assert row.significant is None
    assert row.test_statistic is None
    assert row.e_value is None
    assert row.ci_low is None
    assert row.ci_high is None
    assert row.null_reason is not None
    assert "mobile" in row.null_reason
    assert "insufficient_arpu_variance" in row.null_reason
