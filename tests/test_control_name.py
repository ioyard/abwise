"""--control names the control arm, and a guessed control never reaches a ship or rollback."""

from __future__ import annotations

import json

import pytest
from conftest import invoke_fails, invoke_ok, run_cli

WINNER_FIRST = "variant,visitors,conversions\ntreatment,10000,1250\nbaseline,10000,1000\n"
ROW_LEVEL = "variant,outcome\n" + "".join(
    f"{arm},{int(i % 100 < rate)}\n"
    for arm, rate in (("treatment", 20), ("baseline", 10))
    for i in range(4000)
)
STRATIFIED = "variant,visitors,conversions,os\n" + "".join(
    f"{arm},5000,{conversions},{os}\n"
    for os in ("ios", "web")
    for arm, conversions in (("treatment", 625), ("baseline", 500))
)
RATIO = "variant,clicks,views\n" + "".join(
    f"{arm},{clicks + i % 3},{10 + i % 2}\n"
    for arm, clicks in (("treatment", 3), ("baseline", 2))
    for i in range(300)
)
TABLES = {
    "aggregated": (WINNER_FIRST, []),
    "row_level": (ROW_LEVEL, []),
    "stratified": (STRATIFIED, ["--stratum-column", "os"]),
    "ratio": (RATIO, ["--primary-metric", "ratio"]),
}


def analyze(text: str, *args, method: str = "fixed", cwd=None) -> dict:
    config = ["--no-config"] if cwd is None else []
    return invoke_ok("analyze", "-", "--method", method, *config, *args, stdin=text, cwd=cwd)


def control_source(out: dict) -> str:
    return out["analysis_settings"]["input_interpretation"]["control_source"]


def json_input(*flags: bool | None) -> dict:
    arms = (("treatment", 1250), ("baseline", 1000))
    return {
        "variants": [
            {"name": name, "visitors": 10000, "conversions": conversions}
            | ({} if flag is None else {"is_control": flag})
            for (name, conversions), flag in zip(arms, flags, strict=True)
        ]
    }


@pytest.mark.parametrize("method", ["fixed", "sequential", "bayesian"])
def test_only_a_named_control_can_be_shipped_against(method):
    guessed = analyze(WINNER_FIRST, "--recommend", method=method)
    assert guessed["recommendation"]["action"] == "investigate_data_quality"
    assert "control_inferred" in guessed["recommendation"]["risk_flags"]
    named = analyze(WINNER_FIRST, "--recommend", "--control", "baseline", method=method)
    assert named["recommendation"]["action"] == "ship_treatment"
    assert "control_inferred" not in named["risk_flags"]


def test_a_guardrail_that_fails_against_a_guessed_control_does_not_decide(tmp_path):
    (tmp_path / "pyproject.toml").write_text(
        '[[tool.abwise.guardrails]]\nname = "latency"\ncontrol = 200\ntreatment = 300\n'
    )
    guessed = analyze(WINNER_FIRST, "--recommend", cwd=tmp_path)
    assert guessed["guardrails_passed"] is False
    assert guessed["recommendation"]["action"] == "investigate_data_quality"


def test_a_guessed_control_does_not_fail_an_aa_check():
    text = "variant,visitors,conversions\na,10000,1000\nb,10000,1003\n"
    out = analyze(text, "--aa")
    assert "control_inferred" in out["risk_flags"]
    assert out["aa_check"]["passed"] is True


def test_the_report_names_the_guessed_control_as_the_reason(tmp_path):
    report = tmp_path / "r.md"
    args = ("--method", "fixed", "--recommend", "--report", report, "--output", tmp_path / "o.json")
    assert run_cli("analyze", "-", *args, stdin=WINNER_FIRST).exit_code == 0
    text = report.read_text()
    assert "control_inferred" in text
    assert "sample ratio mismatch detected" not in text


@pytest.mark.parametrize(("text", "args"), TABLES.values(), ids=TABLES)
def test_control_names_the_arm_in_every_table_shape(text, args):
    out = analyze(text, "--control", " baseline ", *args)
    assert out["control_variant"] == "baseline"
    assert out["comparisons"][0]["absolute_lift"] > 0
    assert control_source(out) == "cli"


@pytest.mark.parametrize(("text", "args"), TABLES.values(), ids=TABLES)
def test_an_unknown_name_lists_the_variants(text, args):
    failed = run_cli("analyze", "-", "--method", "fixed", "--control", "Base", *args, stdin=text)
    invoke_fails(failed, 1, "treatment, baseline")


def test_an_is_control_column_must_agree():
    text = "variant,visitors,conversions,is_control\nnew,1000,60,0\nold,1000,50,1\n"
    assert analyze(text, "--control", "old")["control_variant"] == "old"
    failed = run_cli("analyze", "-", "--method", "fixed", "--control", "new", stdin=text)
    invoke_fails(failed, 2, "is_control")


def test_a_later_stratum_that_disagrees_is_not_overridden():
    text = (
        "variant,visitors,conversions,is_control,os\nnew,1000,60,0,ios\nold,1000,50,1,ios\n"
        "new,1000,60,1,web\nold,1000,50,0,web\n"
    )
    args = ("--method", "fixed", "--stratum-column", "os", "--control", "old")
    invoke_fails(run_cli("analyze", "-", *args, stdin=text), 2, "is_control")


def test_json_input_takes_the_same_name_and_the_same_conflict_rule():
    unnamed = json.dumps(json_input(None, None))
    out = analyze(unnamed, "--control", "baseline")
    assert (out["control_variant"], control_source(out)) == ("baseline", "cli")
    declared = analyze(json.dumps(json_input(False, True)))
    assert out["analysis_settings"]["input_hash"] == declared["analysis_settings"]["input_hash"]
    clash = json.dumps(json_input(True, False))
    args = ("analyze", "-", "--method", "fixed", "--control")
    invoke_fails(run_cli(*args, "baseline", stdin=clash), 2, "is_control")
    invoke_fails(run_cli(*args, "nope", stdin=unnamed), 1, "treatment, baseline")


def test_json_strata_take_the_name():
    strata = [{"name": s, **json_input(None, None)} for s in ("ios", "web")]
    out = analyze(json.dumps({"strata": strata}), "--control", "baseline")
    assert out["control_variant"] == "baseline"


def test_project_config_names_the_control_and_the_flag_overrides_it(tmp_path):
    config = tmp_path / "pyproject.toml"
    config.write_text('[tool.abwise]\ncontrol = "baseline"\n')
    out = analyze(WINNER_FIRST, cwd=tmp_path)
    assert (out["control_variant"], control_source(out)) == ("baseline", "config")
    out = analyze(WINNER_FIRST, "--control", "treatment", cwd=tmp_path)
    assert (out["control_variant"], control_source(out)) == ("treatment", "cli")
    config.write_text('[tool.abwise]\ncontrol = "nope"\n')
    failed = run_cli("analyze", "-", "--method", "fixed", stdin=WINNER_FIRST, cwd=tmp_path)
    invoke_fails(failed, 1, "[tool.abwise]")


def test_naming_the_guessed_control_continues_its_state_file(tmp_path):
    state = tmp_path / "s.json"
    analyze(WINNER_FIRST, "--state", state, method="sequential")
    later = WINNER_FIRST.replace("10000", "20000")
    args = ("analyze", "-", "--method", "sequential", "--state", state, "--control")
    invoke_fails(run_cli(*args, "baseline", stdin=later), 1, "control")
    invoke_ok(*args, "treatment", stdin=later)
    assert len(json.loads(state.read_text())["looks"]) == 2


def test_control_variant_points_at_control():
    failed = run_cli("analyze", "-", "--control-variant", "baseline", stdin=WINNER_FIRST)
    invoke_fails(failed, 2)
    assert "--control" in failed.output.replace("--control-variant", "")
