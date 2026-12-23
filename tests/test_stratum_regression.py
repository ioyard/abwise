"""``stratum_regression_detected`` (#493): a stratum whose lift is negative and significant at
alpha / S for S strata, while the pooled result may still win.

Expected p-values come from the pooled two-proportion z-test written out here, and Bayesian
tail probabilities from the normal approximation to the two Beta posteriors, never from abwise.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
from click.testing import CliRunner
from test_schema import validate_json_schema

from abwise.cli import cli
from abwise.schemas import get_schema

ALPHA = 0.05
N_STRATA = 2
LEVEL = ALPHA / N_STRATA

ANDROID = (60000, 3000, 60000, 3420)  # +0.70 pp
IOS_HARMED = (20000, 1400, 20000, 1240)  # -0.80 pp, the issue's repro
IOS_MILD = (20000, 1400, 20000, 1295)  # -0.525 pp: p between alpha / S and alpha
IOS_HELPED = (20000, 1400, 20000, 1560)  # +0.80 pp
IOS_STRONG = (20000, 1400, 20000, 1150)  # -1.25 pp


def _z(c_n: int, c_conv: int, t_n: int, t_conv: int) -> float:
    pooled = (c_conv + t_conv) / (c_n + t_n)
    se = math.sqrt(pooled * (1 - pooled) * (1 / c_n + 1 / t_n))
    return (t_conv / t_n - c_conv / c_n) / se


def _two_sided_p(*arms: int) -> float:
    return math.erfc(abs(_z(*arms)) / math.sqrt(2))


def _prob_beats_control(c_n: int, c_conv: int, t_n: int, t_conv: int) -> float:
    """P(treatment > control) under the normal approximation to Beta(1 + x, 1 + n - x)."""

    def mean_var(n: int, x: int) -> tuple[float, float]:
        a, b = 1 + x, 1 + n - x
        return a / (a + b), a * b / ((a + b) ** 2 * (a + b + 1))

    mc, vc = mean_var(c_n, c_conv)
    mt, vt = mean_var(t_n, t_conv)
    return 0.5 * math.erfc(-(mt - mc) / math.sqrt(2 * (vc + vt)))


def _csv(path: Path, android: tuple[int, ...], ios: tuple[int, ...]) -> Path:
    rows = ["platform,variant,visitors,conversions"]
    for name, (c_n, c_conv, t_n, t_conv) in (("android", android), ("ios", ios)):
        rows += [f"{name},control,{c_n},{c_conv}", f"{name},treatment,{t_n},{t_conv}"]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


def _analyze(*args: str, exit_code: int = 0) -> dict:
    run = CliRunner().invoke(cli, ["analyze", *args])
    assert run.exit_code == exit_code, run.output
    return json.loads(run.stdout) if exit_code == 0 else {"stderr": run.stderr}


def _stratified(path: Path, method: str, *extra: str) -> dict:
    return _analyze(str(path), "--method", method, "--stratum-column", "platform", *extra)


def test_repro_flags_ios_without_changing_the_fixed_action(tmp_path: Path) -> None:
    assert _two_sided_p(*IOS_HARMED) <= LEVEL
    out = _stratified(_csv(tmp_path / "in.csv", ANDROID, IOS_HARMED), "fixed", "--recommend")
    validate_json_schema(out, get_schema("analyze-output"))

    assert out["stratified"]["regression_test_level"] == pytest.approx(LEVEL)
    assert out["stratified"]["regressions"] == [{"stratum": "ios", "treatment": "treatment"}]
    assert "stratum_regression_detected" in out["risk_flags"]
    rec = out["recommendation"]
    assert rec["action"] == "ship_treatment"
    assert "stratum_regression_detected" in rec["risk_flags"]
    assert "'ios'" in rec["rationale"]
    assert "'android'" not in rec["rationale"]


def test_negative_lift_significant_only_at_alpha_does_not_flag(tmp_path: Path) -> None:
    assert LEVEL < _two_sided_p(*IOS_MILD) < ALPHA
    out = _stratified(_csv(tmp_path / "in.csv", ANDROID, IOS_MILD), "fixed", "--recommend")

    assert out["stratified"]["regressions"] == []
    assert "stratum_regression_detected" not in out["risk_flags"]
    assert "ios" not in out["recommendation"]["rationale"]


def test_significant_positive_stratum_does_not_flag(tmp_path: Path) -> None:
    assert _two_sided_p(*IOS_HELPED) <= LEVEL
    out = _stratified(_csv(tmp_path / "in.csv", ANDROID, IOS_HELPED), "fixed")

    assert out["stratified"]["regressions"] == []
    assert "stratum_regression_detected" not in out["risk_flags"]


def test_sequential_flags_a_strong_regression(tmp_path: Path) -> None:
    out = _stratified(_csv(tmp_path / "in.csv", ANDROID, IOS_STRONG), "sequential", "--recommend")
    validate_json_schema(out, get_schema("analyze-output"))

    assert out["stratified"]["regressions"] == [{"stratum": "ios", "treatment": "treatment"}]
    assert "stratum_regression_detected" in out["risk_flags"]
    assert "'ios'" in out["recommendation"]["rationale"]


def test_bayesian_flags_the_repro(tmp_path: Path) -> None:
    assert _prob_beats_control(*IOS_HARMED) <= LEVEL / 2
    out = _stratified(_csv(tmp_path / "in.csv", ANDROID, IOS_HARMED), "bayesian", "--recommend")
    validate_json_schema(out, get_schema("analyze-output"))

    assert out["stratified"]["regressions"] == [{"stratum": "ios", "treatment": "treatment"}]
    rec = out["recommendation"]
    assert rec["action"] == "ship_treatment"
    assert "'ios'" in rec["rationale"]
    assert "stratum_regression_detected" in rec["risk_flags"]


def test_bayesian_uses_the_two_sided_level(tmp_path: Path) -> None:
    """P(beats control) between alpha / (2S) and alpha / S: one-sided it would flag."""
    assert LEVEL / 2 < _prob_beats_control(*IOS_MILD) < LEVEL
    out = _stratified(_csv(tmp_path / "in.csv", ANDROID, IOS_MILD), "bayesian")

    assert out["stratified"]["regressions"] == []
    assert "stratum_regression_detected" not in out["risk_flags"]


def test_flag_does_not_fail_aa(tmp_path: Path) -> None:
    """The arms cancel out pooled, so only the stratum regression could fail the check."""
    android_flat = (60000, 3000, 60000, 3120)
    pooled = tuple(a + b for a, b in zip(android_flat, IOS_HARMED, strict=True))
    assert _two_sided_p(*pooled) > ALPHA
    assert _two_sided_p(*android_flat) > ALPHA
    out = _stratified(_csv(tmp_path / "in.csv", android_flat, IOS_HARMED), "fixed", "--aa")

    assert "stratum_regression_detected" in out["risk_flags"]
    assert out["aa_check"]["passed"] is True
    assert "aa_validation_failed" not in out["risk_flags"]


def test_report_counts_the_per_stratum_tests(tmp_path: Path) -> None:
    path = _csv(tmp_path / "in.csv", ANDROID, IOS_HARMED)
    run = CliRunner().invoke(
        cli, ["analyze", str(path), "--method", "fixed", "--stratum-column", "platform", "--text"]
    )
    assert run.exit_code == 0, run.output
    report = run.stdout

    assert "none needed (1 comparison)" not in report
    tests_line = next(line for line in report.splitlines() if "Per-stratum tests" in line)
    assert "2 (2 strata × 1 treatment)" in tests_line
    assert "not corrected across strata" in tests_line
    assert f"`{LEVEL:g}`" in tests_line
    assert "`ios` for `treatment`" in report


# --- decision_policy.must_not_break_strata: the opt-in gate --------------------------------


def _payload(strata: dict[str, dict[str, tuple[int, int]]], policy: dict | None) -> dict:
    """``strata`` maps stratum -> arm -> (visitors, conversions); the first arm is control."""
    payload: dict = {
        "strata": [
            {
                "name": name,
                "variants": [
                    {"name": arm, "visitors": n, "conversions": x, "is_control": i == 0}
                    for i, (arm, (n, x)) in enumerate(arms.items())
                ],
            }
            for name, arms in strata.items()
        ]
    }
    if policy is not None:
        payload["decision_policy"] = policy
    return payload


def _repro_payload(policy: dict | None) -> dict:
    return _payload(
        {
            "android": {"control": ANDROID[:2], "treatment": ANDROID[2:]},
            "ios": {"control": IOS_HARMED[:2], "treatment": IOS_HARMED[2:]},
        },
        policy,
    )


def _analyze_json(tmp_path: Path, payload: dict, method: str = "fixed", exit_code: int = 0):
    path = tmp_path / "in.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return _analyze(str(path), "--method", method, exit_code=exit_code)


@pytest.mark.parametrize("method", ["fixed", "bayesian"])
def test_gate_on_the_harmed_stratum_blocks_shipping(tmp_path: Path, method: str) -> None:
    out = _analyze_json(tmp_path, _repro_payload({"must_not_break_strata": ["ios"]}), method)
    validate_json_schema(out, get_schema("analyze-output"))

    rec = out["recommendation"]
    assert rec["action"] == "do_not_ship"
    assert "must_not_break_strata" in rec["rationale"]
    assert "'ios'" in rec["rationale"]
    assert "guardrail" not in rec["rationale"]
    assert "guardrail_failure" not in rec["risk_flags"]
    assert out["analysis_settings"]["decision_policy"]["must_not_break_strata"] == ["ios"]


@pytest.mark.parametrize("rope", [(), ("--rope", "0.05")])
def test_report_names_the_protected_stratum_that_blocked_a_winner(
    tmp_path: Path, rope: tuple[str, ...]
) -> None:
    path = tmp_path / "in.json"
    path.write_text(json.dumps(_repro_payload({"must_not_break_strata": ["ios"]})), "utf-8")
    report = tmp_path / "r.md"
    out = _analyze(str(path), "--method", "fixed", *rope, "--report", str(report))

    assert out["comparisons"][0]["significant"]
    assert (
        "- **Decision**: Do not ship — a protected stratum regressed (`ios` for `treatment`)."
        in report.read_text(encoding="utf-8")
    )


def test_gate_on_an_unharmed_stratum_still_ships(tmp_path: Path) -> None:
    out = _analyze_json(tmp_path, _repro_payload({"must_not_break_strata": ["android"]}))

    assert out["recommendation"]["action"] == "ship_treatment"
    assert "Excluded" not in out["recommendation"]["rationale"]


def test_gate_excludes_only_the_treatment_that_broke_the_stratum(tmp_path: Path) -> None:
    """B wins pooled but harms ios; A helps everywhere. The gate ships A instead."""
    strata = {
        "android": {"control": (60000, 3000), "A": (60000, 3420), "B": (60000, 3700)},
        "ios": {"control": (20000, 1400), "A": (20000, 1460), "B": (20000, 1240)},
    }
    ungated = _analyze_json(tmp_path, _payload(strata, {"enabled": True}))
    assert ungated["recommendation"]["action"] == "ship_B"

    out = _analyze_json(tmp_path, _payload(strata, {"must_not_break_strata": ["ios"]}))
    assert out["stratified"]["regressions"] == [{"stratum": "ios", "treatment": "B"}]
    rec = out["recommendation"]
    assert rec["action"] == "ship_A"
    assert "Excluded due to a stratum regression" in rec["rationale"]
    assert "guardrail" not in rec["rationale"]
    assert "'ios' regressed significantly for B" in rec["rationale"]


def test_gate_from_project_config_applies_to_fixed(tmp_path: Path, monkeypatch) -> None:
    """[tool.abwise.decision_policy] keeps must_not_break_strata for non-Bayesian methods."""
    _csv(tmp_path / "in.csv", ANDROID, IOS_HARMED)
    (tmp_path / "pyproject.toml").write_text(
        '[tool.abwise.decision_policy]\nmust_not_break_strata = ["ios"]\n', encoding="utf-8"
    )
    monkeypatch.chdir(tmp_path)
    out = _stratified(Path("in.csv"), "fixed")

    assert out["recommendation"]["action"] == "do_not_ship"
    assert out["analysis_settings"]["decision_policy"]["must_not_break_strata"] == ["ios"]


@pytest.mark.parametrize(
    "value",
    ["ios", ["ios", "ios"], [""], ["  "], [1], {"ios": True}],
    ids=["string", "duplicate", "empty", "blank", "not-a-string", "object"],
)
def test_malformed_must_not_break_strata_is_rejected(tmp_path: Path, value) -> None:
    sibling = _analyze_json(tmp_path, _repro_payload({"enabled": "yes"}), exit_code=1)
    assert "decision_policy" in sibling["stderr"]

    out = _analyze_json(tmp_path, _repro_payload({"must_not_break_strata": value}), exit_code=1)
    assert "must_not_break_strata" in out["stderr"]


def test_unknown_stratum_is_rejected(tmp_path: Path) -> None:
    out = _analyze_json(tmp_path, _repro_payload({"must_not_break_strata": ["web"]}), exit_code=1)
    assert "'web'" in out["stderr"]


def test_must_not_break_strata_needs_strata(tmp_path: Path) -> None:
    payload = {
        "variants": [
            {"name": "control", "visitors": 1000, "conversions": 50, "is_control": True},
            {"name": "treatment", "visitors": 1000, "conversions": 60},
        ],
        "decision_policy": {"must_not_break_strata": ["ios"]},
    }
    out = _analyze_json(tmp_path, payload, exit_code=1)
    assert "must_not_break_strata" in out["stderr"]


# --- review follow-ups: treatments in the Bayesian rule, and the report's wording ----------

IOS_BETWEEN = (20000, 1400, 20000, 1280)  # P(beats) between alpha / (2S * 3) and alpha / (2S)


def _three_arm_payload(ios_harmed_arm: tuple[int, int]) -> dict:
    return _payload(
        {
            "android": {
                "control": (60000, 3000),
                "a": (60000, 3000),
                "b": (60000, 3000),
                "c": (60000, 3000),
            },
            "ios": {
                "control": (20000, 1400),
                "a": ios_harmed_arm,
                "b": (20000, 1400),
                "c": (20000, 1400),
            },
        },
        None,
    )


def test_bayesian_rule_is_corrected_across_treatments(tmp_path: Path) -> None:
    """With 3 treatments the cutoff is alpha / (2S * 3), so a P that one treatment would flag does not."""
    prob = _prob_beats_control(*IOS_BETWEEN)
    assert LEVEL / (2 * 3) < prob < LEVEL / 2
    three = _analyze_json(tmp_path, _three_arm_payload(IOS_BETWEEN[2:]), "bayesian")
    assert three["stratified"]["regressions"] == []

    one = _stratified(_csv(tmp_path / "in.csv", ANDROID, IOS_BETWEEN), "bayesian")
    assert one["stratified"]["regressions"] == [{"stratum": "ios", "treatment": "treatment"}]


def _report(tmp_path: Path, payload: dict, *args: str) -> str:
    path = tmp_path / "in.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    run = CliRunner().invoke(cli, ["analyze", str(path), *args, "--text"])
    assert run.exit_code == 0, run.output
    return run.stdout


def test_report_does_not_claim_a_correction_that_did_not_run(tmp_path: Path) -> None:
    report = _report(
        tmp_path, _three_arm_payload((20000, 1240)), "--method", "fixed", "--correction", "none"
    )
    line = next(x for x in report.splitlines() if "Per-stratum tests" in x)
    assert "6 (2 strata × 3 treatments)" in line
    assert "not corrected" in line
    assert "across treatments only" not in line


def test_bayesian_report_states_one_cutoff(tmp_path: Path) -> None:
    report = _report(tmp_path, _three_arm_payload((20000, 1150)), "--method", "bayesian")
    cutoff = f"`{LEVEL / (2 * 3):g}`"
    settings = next(x for x in report.splitlines() if "Per-stratum tests" in x)
    section = next(x for x in report.splitlines() if x.startswith("Significant regressions"))
    assert cutoff in settings
    assert cutoff in section
    assert f"`{LEVEL:g}`" not in section
