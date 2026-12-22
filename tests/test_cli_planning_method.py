"""`duration` and `power` need an explicit method so planning never silently switches framework."""

import json
from pathlib import Path

import pytest
from conftest import invoke_ok, run_cli

DURATION_ARGS = ["--baseline-rate", "0.04", "--relative-mde", "0.08", "--daily-traffic", "60000"]


def test_duration_without_method_is_a_usage_error():
    result = run_cli("duration", *DURATION_ARGS)
    assert result.exit_code == 2
    assert "Missing --method" in result.output


def test_duration_method_from_json_input_counts_as_explicit(tmp_path: Path):
    path = tmp_path / "plan.json"
    path.write_text(
        json.dumps(
            {
                "method": "fixed",
                "baseline_rate": 0.04,
                "relative_mde": 0.08,
                "daily_traffic": 60000,
            }
        )
    )
    assert invoke_ok("duration", "--input", str(path))["method"] == "fixed"


def test_duration_method_from_stdin_csv_counts_as_explicit():
    csv = "method,baseline_rate,relative_mde,daily_traffic\nfixed,0.04,0.08,60000\n"
    assert invoke_ok("duration", "--input", "-", stdin=csv)["method"] == "fixed"


def test_duration_input_without_method_exits_1():
    payload = '{"baseline_rate": 0.04, "relative_mde": 0.08, "daily_traffic": 60000}'
    result = run_cli("duration", "--input", "-", stdin=payload)
    assert result.exit_code == 1
    assert "Missing --method" in result.output


@pytest.mark.parametrize(
    ("args", "canonical"),
    [
        (["analyze", "--metric", "arpu"], "--primary-metric"),
        (["duration", "--primary-metric=arpu"], "--metric"),
    ],
)
def test_other_commands_metric_flag_points_at_the_right_one(args: list[str], canonical: str):
    result = run_cli(*args)
    flag = "--metric" if canonical == "--primary-metric" else "--primary-metric"
    assert result.exit_code == 2
    assert f"No such option: {flag}" in result.output
    assert f"sets its metric with {canonical}" in result.output


def test_power_fixed_reports_the_cli_method_name():
    args = ["power", "--method", "fixed", "--baseline-rate", "0.04", "--relative-mde", "0.08"]
    assert invoke_ok(*args, "--n-per-variant", "20000")["method"] == "fixed"


@pytest.mark.parametrize("name", ["duration-output", "power-output"])
def test_planning_output_schemas_name_the_fixed_method_as_the_cli_does(name: str):
    enum = invoke_ok("schema", name)["properties"]["method"]["enum"]
    assert "fixed" in enum
    assert "fixed_horizon" not in enum


def test_duration_output_method_is_accepted_back_as_duration_input():
    planned = invoke_ok("duration", "--method", "fixed", *DURATION_ARGS)
    payload = {
        "method": planned["method"],
        "baseline_rate": 0.04,
        "relative_mde": 0.08,
        "daily_traffic": 60000,
    }
    assert invoke_ok("duration", "-", stdin=json.dumps(payload))["method"] == "fixed"
