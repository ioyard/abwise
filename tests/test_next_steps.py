"""`next_steps`: what to do about each gating flag, in the result itself (#691)."""

from __future__ import annotations

import json
import re
import shlex
from pathlib import Path

import pytest
from conftest import conversion_payload, invoke_ok, run_cli
from test_assignment_imbalance import IMBALANCED_COVARIATE, MIX_CSV
from test_schema import validate_json_schema

from abwise.next_steps import GATING_STEPS
from abwise.schemas import ANALYZE_RISK_FLAGS, get_schema

# Flags that never turn an opted-in recommendation into investigate_data_quality.
DIAGNOSTIC_FLAGS = {
    "aa_resampling_failed",
    "aa_validation_failed",
    "alpha_spent_before_final_look",
    "bayesian_repeated_looks",
    "before_planned_sample",
    "blank_outcomes",
    "blank_unit_ids",
    "expected_loss_scale_mismatch",
    "expected_loss_undefined",
    "few_clusters",
    "first_look_near_maximum",
    "fixed_horizon_peeking",
    "guardrail_failure",
    "guardrail_inconclusive",
    "heavy_tailed_revenue",
    "insufficient_arpu_variance",
    "other_variant_guardrail_failure",
    "other_variant_significantly_worse",
    "past_planned_sample",
    "prior_outweighs_data",
    "relative_expected_loss_undefined",
    "relative_rope_undefined",
    "running_interval_inconsistent",
    "some_variants_guardrail_failure",
    "some_variants_significantly_worse",
    "sparse_conversions",
    "stale_sequential_tau",
    "stratum_regression_detected",
    "subgroup_interaction_detected",
}


def _rows(cell) -> str:
    """400 rows, two arms of 200, with ``cell(i, arm) -> (unit, outcome, covariate)``."""
    lines = ["unit,variant,outcome,prior"]
    for i in range(400):
        arm = "control" if i % 2 else "treatment"
        unit, outcome, prior = cell(i, arm)
        lines.append(f"{unit},{arm},{outcome},{prior}")
    return "\n".join(lines) + "\n"


UNITS = ("--columns", "variant=variant,outcome=outcome,unit=unit")
GUESSED_CONTROL = "variant,visitors,conversions\nnew,1000,60\nold,1000,40\n"
CASES: dict[str, tuple[str, tuple[str, ...]]] = {
    "srm_detected": (json.dumps(conversion_payload("fixed", (50000, 2000), (48500, 2100))), ()),
    "stratum_srm_detected": (MIX_CSV, ("--stratum-column", "segment")),
    "duplicate_units": (_rows(lambda i, _: (i % 100, int(i % 3 == 0), 0)), UNITS),
    "cross_arm_units": (_rows(lambda i, _: (i // 2, int(i % 3 == 0), 0)), UNITS),
    "covariate_imbalance": (json.dumps(IMBALANCED_COVARIATE), ()),
    "covariate_leakage_suspected": (
        _rows(lambda i, _: (i, i % 7, i % 7)),
        ("--columns", "variant=variant,outcome=outcome", "--covariate-column", "prior"),
    ),
    "blank_outcome_imbalance": (
        _rows(lambda i, arm: (i, "" if arm == "treatment" and i % 5 == 0 else i % 3, 0)),
        ("--columns", "variant=variant,outcome=outcome"),
    ),
    "control_inferred": (GUESSED_CONTROL, ()),
}


def _source(tmp_path: Path, text: str) -> Path:
    path = tmp_path / ("in.json" if text.startswith("{") else "in.csv")
    path.write_text(text, encoding="utf-8")
    return path


def _steps(result: dict, flag: str) -> list[dict]:
    assert flag in result["risk_flags"]
    return [step for step in result["next_steps"] if step["for"] == flag]


def test_every_flag_is_gating_with_a_next_step_or_known_to_be_diagnostic():
    """A new flag fails here until it is classed; ``conftest.invoke_ok`` checks the class."""
    assert set(ANALYZE_RISK_FLAGS) - set(GATING_STEPS) == DIAGNOSTIC_FLAGS
    assert set(GATING_STEPS) == {*CASES, "state_mismatch", "expected_split_changed"}


def test_the_skill_names_every_gating_flag_for_versions_without_next_steps():
    skill = (Path(__file__).parents[1] / "skills/abwise/SKILL.md").read_text(encoding="utf-8")
    [gate] = [line for line in skill.splitlines() if "**Hard gate:**" in line]
    assert set(re.findall(r"`(\w+)`", gate)) >= set(GATING_STEPS)


@pytest.mark.parametrize("flag", CASES)
def test_a_gating_flag_says_what_to_do_in_every_analyze_output(tmp_path, flag):
    text, args = CASES[flag]
    command = ("analyze", _source(tmp_path, text), "--method", "fixed", "--no-config", *args)
    plain = invoke_ok(*command, "--report", tmp_path / "report.md")
    recommended = invoke_ok(*command, "--recommend")
    validation = invoke_ok(*command, "--validate-only")

    [step] = _steps(plain, flag)
    assert step["kind"] == "gating"
    assert plain["recommendation"] is None
    assert recommended["recommendation"]["action"] == "investigate_data_quality"
    assert plain["next_steps"] == recommended["next_steps"] == validation["next_steps"]
    assert validate_json_schema(plain, get_schema("analyze-output")) == []
    assert validate_json_schema(validation, get_schema("validate-output")) == []
    assert f"- **Next step** (`{flag}`): {step['do']}" in (tmp_path / "report.md").read_text()


@pytest.mark.parametrize(
    ("method", "advice"), [("sequential", "--sequential-tau"), ("bayesian", "restatement")]
)
def test_a_forced_look_says_what_to_do_for_its_method(tmp_path, method, advice):
    args = ("--state", tmp_path / "state.json", "--no-config", "--recommend")
    first, second = (
        json.dumps(conversion_payload(method, (n, n // 10), (n, n // 9))) for n in (5000, 4000)
    )
    assert invoke_ok("analyze", "-", *args, stdin=first)["next_steps"] == []
    out = invoke_ok("analyze", "-", *args, "--force", stdin=second)
    [step] = _steps(out, "state_mismatch")
    assert advice in step["do"]
    assert out["recommendation"]["action"] == "investigate_data_quality"


def test_the_blank_outcome_entry_leads_to_a_guardrail_column(tmp_path):
    rows = _rows(lambda i, arm: (i, i % 3, "" if arm == "treatment" and i % 5 == 0 else i % 7))
    metrics = tmp_path / "metrics.json"
    guardrail = {"name": "load", "metric": "arpu", "column": "prior", "direction": "decrease"}
    metrics.write_text(json.dumps({"guardrails": [guardrail]}), encoding="utf-8")
    args = ("--columns", "variant=variant,outcome=outcome", "--metrics", metrics, "--no-config")
    out = invoke_ok("analyze", _source(tmp_path, rows), "--method", "fixed", *args)

    [step] = _steps(out, "blank_outcome_imbalance")
    interpretation = out["analysis_settings"]["input_interpretation"]
    assert "blank_outcome_check" not in interpretation
    assert interpretation["metric_columns"][0]["blank_outcome_check"]["passed"] is False
    assert "metric_columns[]" in step["do"]


@pytest.mark.parametrize("flag", ["srm_detected", "stratum_srm_detected"])
def test_the_srm_entries_cover_a_ramp_that_nobody_can_confirm(tmp_path, flag):
    text, args = CASES[flag]
    command = ("analyze", _source(tmp_path, text), "--method", "fixed", "--no-config", *args)
    [step] = _steps(invoke_ok(*command), flag)
    assert "only users first exposed after the last step" in step["do"]
    assert "state that this is unconfirmed" in step["do"]
    assert "no documented split" in step["do"]
    assert "ask the owner" not in step["do"]


def test_a_wrong_guessed_control_in_a_state_file_leads_to_a_new_one(tmp_path):
    source, state = _source(tmp_path, GUESSED_CONTROL), tmp_path / "state.json"
    command = ("analyze", source, "--method", "sequential", "--no-config", "--state")
    [step] = _steps(invoke_ok(*command, state), "control_inferred")

    assert run_cli(*command, state, "--control", "old").exit_code == 1
    assert "with a new --state file if the recorded control is wrong" in step["do"]
    assert invoke_ok(*command, tmp_path / "new.json", "--control", "old")["next_steps"] == []


def test_the_command_runs_once_its_placeholders_are_filled(tmp_path):
    name = "it's, $(new)=1"
    payload = conversion_payload("fixed", (50000, 2000), (48500, 2100), treatment_name=name)
    out = invoke_ok("analyze", _source(tmp_path, json.dumps(payload)), "--no-config")
    program, *args = shlex.split(_steps(out, "srm_detected")[0]["command"])
    counts = iter(["600", "300", "2", "1"])
    filled = [re.sub(r"<[^>]*>", lambda _: next(counts), arg) for arg in args]

    assert program == "abwise"
    result = invoke_ok(*filled)
    assert result["passed"] is True
    assert result["observed"] == [600, 300]


def test_diagnostic_flags_add_no_steps(tmp_path):
    payload = conversion_payload("fixed", (1000, 40), (1000, 60), planned_n_total=5000)
    out = invoke_ok("analyze", _source(tmp_path, json.dumps(payload)), "--no-config")
    assert "before_planned_sample" in out["risk_flags"]
    assert out["next_steps"] == []
