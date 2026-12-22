"""The CLI exit-code contract: 0 on success, 1 on bad data, 2 on bad usage, never a traceback.

Command-specific error cases live with their commands (test_power.py, test_schema.py,
test_cli_edge_cases.py); this file checks the contract across commands.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
from click.testing import Result
from conftest import EXAMPLES, invoke_fails, run_cli

CHECKOUT = str(EXAMPLES / "checkout_test.csv")


def assert_write_error(result: Result) -> None:
    if result.exit_code == 2:
        # A usage error (e.g. a renamed flag) must fail loudly, not pass as a write error.
        pytest.fail(f"usage error instead of a write error: {result.output}")
    invoke_fails(result, 1, "Error:")


def test_conversions_above_visitors_exit_one() -> None:
    # Valid usage, impossible data.
    stdin = "variant,visitors,conversions\ncontrol,100,140\nv1,100,10\n"
    invoke_fails(
        run_cli(
            "analyze", "--method", "bayesian", "--input", "-", "--input-format", "csv", stdin=stdin
        ),
        1,
        "Error:",
    )


@pytest.mark.parametrize(
    "args",
    [
        ["analyze", "--input", CHECKOUT, "--no-such-flag"],
        ["analyze", "--input", CHECKOUT, "--method", "frequentist"],
        ["duration", "--method", "fixed", "--baseline-rate", "0.04"],
    ],
    ids=["unknown-flag", "bad-choice", "missing-duration-assumptions"],
)
def test_bad_usage_exits_two(args: list[str]) -> None:
    invoke_fails(run_cli(*args), 2, "Error:")


WRITE_ARGS = [
    ["analyze", "--input", CHECKOUT, "--method", "bayesian", "--report"],
    ["srm", "--visitors", "50000,48500", "--output"],
]
WRITE_IDS = ["analyze-report", "srm-output"]


@pytest.mark.parametrize("args", WRITE_ARGS, ids=WRITE_IDS)
def test_unwritable_output_is_a_clean_error(args: list[str], tmp_path: Path) -> None:
    # A path under a regular file cannot be created even by root, unlike a chmod-ed directory.
    blocker = tmp_path / "not-a-directory"
    blocker.write_text("")
    target = blocker / "out.json"
    result = run_cli(*args, str(target))
    assert_write_error(result)
    assert f"Error: Could not write {target}: {blocker} is not a directory" in result.output


@pytest.mark.parametrize(
    "args",
    [
        ["analyze", "--method", "bayesian", "--input", CHECKOUT, "--output"],
        ["srm", "--visitors", "50000,48500", "--output"],
    ],
    ids=["analyze-output", "srm-output"],
)
def test_output_path_that_is_a_directory_is_a_clean_error(args: list[str], tmp_path: Path) -> None:
    result = run_cli(*args, str(tmp_path))
    assert_write_error(result)
    assert f"Error: Could not write {tmp_path}: Is a directory" in result.output


@pytest.mark.parametrize(
    "args",
    [
        ["analyze", "{dir}", "--method", "fixed"],
        ["did", "{dir}"],
        ["duration", "--method", "fixed", "--input", "{dir}"],
    ],
    ids=["analyze", "did", "duration"],
)
def test_input_path_that_is_a_directory_is_a_usage_error(args: list[str], tmp_path: Path) -> None:
    directory = tmp_path / "d.csv"
    directory.mkdir()
    result = run_cli(*(str(directory) if a == "{dir}" else a for a in args))
    assert result.exit_code == 2, result.output
    assert "is a directory" in result.output
    assert "Traceback" not in result.output


@pytest.mark.parametrize(
    "args",
    [
        ["analyze", "{missing}", "--method", "fixed"],
        ["duration", "--method", "fixed", "--input", "{missing}"],
    ],
    ids=["analyze", "duration"],
)
def test_missing_input_file_is_a_usage_error(args: list[str], tmp_path: Path) -> None:
    missing = tmp_path / "nonexist.csv"
    result = run_cli(*(str(missing) if a == "{missing}" else a for a in args))
    assert result.exit_code == 2, result.output
    # Click shortens and escapes long Windows paths, so match the file name.
    assert "nonexist.csv' does not exist." in result.output
    assert "Traceback" not in result.output


GEO_PANEL = str(EXAMPLES / "geo_panel.csv")


@pytest.mark.parametrize(
    "args",
    [
        ["analyze", CHECKOUT, "--method", "bayesian", "--samples", "100"],
        ["analyze", CHECKOUT, "--method", "fixed", "--winsorize", "0.2"],
        ["did", GEO_PANEL, "--alpha", "1.5"],
        ["srm", "--visitors", "100,-5"],
        [
            "duration",
            "--method",
            "fixed",
            "--baseline-rate",
            "0.04",
            "--relative-mde",
            "0.05",
            "--daily-traffic",
            "50000",
            "--expected-split",
            "1,1,1",
        ],
        [
            "power",
            "--method",
            "fixed",
            "--baseline-rate",
            "0.04",
            "--n-total",
            "20000",
            "--relative-mde",
            "0.05",
            "--expected-split",
            "0.5,0.3,0.2",
        ],
    ],
    ids=[
        "analyze-samples",
        "analyze-winsorize",
        "did-alpha",
        "srm-negative-count",
        "duration-split-length",
        "power-split-length",
    ],
)
def test_out_of_range_values_exit_one_across_commands(args: list[str]) -> None:
    invoke_fails(run_cli(*args), 1, "Error:")


@pytest.mark.parametrize(
    "payload",
    [
        '{"method": "bogus", "baseline_rate": 0.04, "relative_mde": 0.05, "daily_traffic": 50000}',
        '{"method": "fixed", "baseline_rate": 0.04}',
        '{"baseline_rate": 0.04, "relative_mde": 0.05, "daily_traffic": 50000}',
    ],
    ids=[
        "unknown-method",
        "missing-assumptions",
        "missing-method",
    ],
)
def test_duration_input_file_content_errors_exit_one(payload: str, tmp_path: Path) -> None:
    scenario = tmp_path / "scenario.json"
    scenario.write_text(payload, encoding="utf-8")
    invoke_fails(run_cli("duration", "--input", str(scenario)), 1, "Error:")


@pytest.mark.parametrize(
    ("args", "name"),
    [
        (["analyze", "{csv}", "--method", "fixed", "--no-config"], "csv"),
        (["duration", "--input", "{json}", "--method", "fixed", "--no-config"], "json"),
    ],
    ids=["analyze-csv", "duration"],
)
def test_input_that_fails_to_read_is_a_clean_error(
    args: list[str], name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = {"csv": tmp_path / "in.csv", "json": tmp_path / "in.json"}
    for path in paths.values():
        path.write_text("")
    monkeypatch.setattr(Path, "read_bytes", _raise_eio)
    result = run_cli(*(str(paths[name]) if a == f"{{{name}}}" else a for a in args))
    invoke_fails(result, 1, f"Error: Could not read {paths[name]}: Input/output error")


def _raise_eio(self: Path) -> bytes:
    raise OSError(5, "Input/output error")


@pytest.mark.skipif(not os.path.exists("/dev/full"), reason="needs /dev/full")
def test_unwritable_stdout_exits_one() -> None:
    # A real process: Python's own flush at exit can also change the exit code.
    with open("/dev/full", "w", encoding="utf-8") as full:
        proc = subprocess.run(
            [sys.executable, "-m", "abwise.cli", "srm", "--visitors", "50000,48500"],
            stdout=full,
            stderr=subprocess.PIPE,
            text=True,
            timeout=60,
        )
    assert proc.returncode == 1, proc.stderr
    assert "Traceback" not in proc.stderr
