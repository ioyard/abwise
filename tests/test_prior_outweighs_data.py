"""``prior_outweighs_data`` (#561): a custom prior that counts as more visitors than an arm has."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from conftest import arpu_variant, conversion_variants, invoke_ok
from test_schema import validate_json_schema

from abwise.schemas import get_schema

FLAG = "prior_outweighs_data"


def _analyze(payload: dict[str, Any], *args: str) -> dict[str, Any]:
    body = {"experiment_name": "e", "method": "bayesian", "samples": 2000, **payload}
    return invoke_ok("analyze", "-", "--no-config", *args, stdin=json.dumps(body))


def _conversion(control: tuple[int, int], treatment: tuple[int, int]) -> dict[str, Any]:
    return {
        "primary_metric": "conversion_rate",
        "variants": conversion_variants(control, treatment),
    }


def test_a_periods_totals_as_a_prior_are_flagged_and_named_in_the_report(tmp_path: Path) -> None:
    payload = _conversion((30000, 1200), (30000, 1310))
    prior = ("--prior-beta", "20500,479500")
    report = tmp_path / "r.md"
    out = _analyze(payload, *prior, "--report", str(report))
    assert out["risk_flags"] == [FLAG]
    assert validate_json_schema(out, get_schema("analyze-output")) == []
    assert _analyze(payload, *prior, "--validate-only")["risk_flags"] == [FLAG]
    assert (
        "Beta(20500, 479500) counts as 500,000 visitors in each arm, more than the visitors in "
        "`control` (30,000), `treatment` (30,000)."
    ) in report.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("prior", "flagged"),
    [
        (("--prior-beta", "50,950"), False),
        (("--prior-beta", "50,951"), True),
        (("--prior-nig", "10,1000,2,50"), False),
        (("--prior-nig", "10,1001,2,50"), True),
        (("--prior-nig", "10,1,5000,50"), False),
    ],
)
def test_threshold_is_the_smallest_arms_visitors(
    tmp_path: Path, prior: tuple[str, str], flagged: bool
) -> None:
    payload = (
        _conversion((1000, 50), (1200, 70))
        if prior[0] == "--prior-beta"
        else {
            "primary_metric": "arpu",
            "variants": [
                arpu_variant("control", 1000, 10.0, 5.0, is_control=True),
                arpu_variant("treatment", 1200, 11.0, 5.0, is_control=False),
            ],
        }
    )
    report = tmp_path / "r.md"
    out = _analyze(payload, *prior, "--report", str(report))
    assert (FLAG in out["risk_flags"]) is flagged
    named = "more than the visitors in `control` (1,000)." in report.read_text(encoding="utf-8")
    assert named is flagged


def test_the_default_prior_is_never_flagged() -> None:
    payload = _conversion((1, 0), (1, 1))
    assert FLAG not in _analyze(payload)["risk_flags"]
    assert FLAG not in _analyze(payload, "--prior-beta", "1,1")["risk_flags"]
    assert FLAG in _analyze(payload, "--prior-beta", "1,1.5")["risk_flags"]


def test_a_stratum_smaller_than_the_prior_is_flagged_and_named(tmp_path: Path) -> None:
    payload = _conversion((10000, 500), (10000, 560))
    payload["strata"] = [
        {"name": "web", "variants": conversion_variants((9000, 450), (9000, 500))},
        {"name": "ios", "variants": conversion_variants((1000, 50), (1000, 60))},
    ]
    report = tmp_path / "r.md"
    out = _analyze(payload, "--prior-beta", "200,3800", "--report", str(report))
    assert out["risk_flags"] == out["stratified"]["risk_flags"] == [FLAG]
    assert (
        "more than the visitors in `control` in stratum `ios` (1,000), "
        "`treatment` in stratum `ios` (1,000)."
    ) in report.read_text(encoding="utf-8")


def test_the_flag_does_not_gate_a_recommendation() -> None:
    out = _analyze(
        _conversion((10000, 500), (10000, 650)), "--prior-beta", "1000,19000", "--recommend"
    )
    assert out["risk_flags"] == out["recommendation"]["risk_flags"] == [FLAG]
    assert out["recommendation"]["action"] == "ship_treatment"


def test_small_secondary_metrics_and_guardrails_do_not_raise_it() -> None:
    payload = _conversion((10000, 500), (10000, 560))
    small = conversion_variants((500, 50), (500, 52))
    as_primary = {"primary_metric": "conversion_rate", "variants": small}
    assert FLAG in _analyze(as_primary, "--prior-beta", "200,3800")["risk_flags"]
    payload["secondary_metrics"] = [
        {"name": "signup", "metric": "conversion_rate", "variants": small}
    ]
    payload["guardrails"] = [
        {
            "name": "errors",
            "metric": "conversion_rate",
            "direction": "decrease",
            "max_relative_change": 0.5,
            "variants": small,
        }
    ]
    assert FLAG not in _analyze(payload, "--prior-beta", "200,3800")["risk_flags"]
