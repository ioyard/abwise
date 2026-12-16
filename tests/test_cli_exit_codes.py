"""The CLI exit-code contract: 0 on success, 1 on bad data, 2 on bad usage, never a traceback.

Command-specific error cases live with their commands (test_power.py, test_schema.py,
test_cli_edge_cases.py); this file checks the contract across commands.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from click.testing import CliRunner, Result

from abwise.cli import cli

CHECKOUT = str(Path(__file__).resolve().parents[1] / "examples" / "checkout_test.csv")


def invoke(args: list[str], stdin: str | None = None) -> Result:
    return CliRunner().invoke(cli, args, input=stdin)


def assert_write_error(result: Result) -> None:
    if result.exit_code == 2:
        # A usage error (e.g. a renamed flag) must fail loudly, not pass as a write error.
        pytest.fail(f"usage error instead of a write error: {result.output}")
    assert_clean_failure(result, 1)


def assert_clean_failure(result: Result, code: int) -> None:
    assert result.exit_code == code, result.output
    # Click raised SystemExit itself: no exception escaped from abwise.
    assert isinstance(result.exception, SystemExit), repr(result.exception)
    assert "Error:" in result.output
    assert "Traceback" not in result.output


def test_conversions_above_visitors_exit_one() -> None:
    # Valid usage, impossible data.
    stdin = "variant,visitors,conversions\ncontrol,100,140\nv1,100,10\n"
    assert_clean_failure(
        invoke(["analyze", "--method", "bayesian", "--input", "-", "--input-format", "csv"], stdin),
        1,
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
    assert_clean_failure(invoke(args), 2)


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
    result = invoke([*args, str(target)])
    assert_write_error(result)
    assert f"Error: Could not write {target}: {blocker} is not a directory" in result.output


@pytest.mark.parametrize(
    "args",
    [["analyze", "--method", "bayesian", "--input", CHECKOUT, "--output"], *WRITE_ARGS],
    ids=["analyze-output", *WRITE_IDS],
)
def test_output_path_that_is_a_directory_is_a_clean_error(args: list[str], tmp_path: Path) -> None:
    result = invoke([*args, str(tmp_path)])
    assert_write_error(result)
    assert f"Error: Could not write {tmp_path}: Is a directory" in result.output


@pytest.mark.parametrize(
    "args",
    [
        ["analyze", "{dir}", "--method", "fixed"],
        ["analyze", "--input", "{dir}", "--method", "fixed"],
        ["did", "{dir}"],
        ["did", "--input", "{dir}"],
        ["srm", "--input", "{dir}"],
        ["duration", "--method", "fixed", "--input", "{dir}"],
    ],
    ids=["analyze", "analyze-input", "did", "did-input", "srm", "duration"],
)
def test_input_path_that_is_a_directory_is_a_usage_error(args: list[str], tmp_path: Path) -> None:
    directory = tmp_path / "d.csv"
    directory.mkdir()
    result = invoke([str(directory) if a == "{dir}" else a for a in args])
    assert result.exit_code == 2, result.output
    assert "is a directory" in result.output
    assert "Traceback" not in result.output


@pytest.mark.parametrize(
    "args",
    [
        ["analyze", "{missing}", "--method", "fixed"],
        ["analyze", "--input", "{missing}", "--method", "fixed"],
        ["did", "{missing}"],
        ["did", "--input", "{missing}"],
        ["srm", "--input", "{missing}"],
        ["duration", "--method", "fixed", "--input", "{missing}"],
    ],
    ids=["analyze", "analyze-input", "did", "did-input", "srm", "duration"],
)
def test_missing_input_file_is_a_usage_error(args: list[str], tmp_path: Path) -> None:
    missing = tmp_path / "nonexist.csv"
    result = invoke([str(missing) if a == "{missing}" else a for a in args])
    assert result.exit_code == 2, result.output
    # Click shortens and escapes long Windows paths, so match the file name.
    assert "nonexist.csv' does not exist." in result.output
    assert "Traceback" not in result.output


GEO_PANEL = str(Path(__file__).resolve().parents[1] / "examples" / "geo_panel.csv")


@pytest.mark.parametrize(
    "args",
    [
        ["analyze", CHECKOUT, "--method", "bayesian", "--samples", "100"],
        ["analyze", CHECKOUT, "--method", "bayesian", "--rope", "0.5,0.1"],
        ["analyze", CHECKOUT, "--method", "fixed", "--winsorize", "0.2"],
        ["analyze", CHECKOUT, "--method", "fixed", "--look-id", "   "],
        ["did", GEO_PANEL, "--alpha", "1.5"],
        ["srm", "--visitors", "100,-5"],
        ["srm", "--visitors", "100,100", "--expected-split", "1,1,1"],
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
        "analyze-rope",
        "analyze-winsorize",
        "analyze-look-id",
        "did-alpha",
        "srm-negative-count",
        "srm-split-length",
        "duration-split-length",
        "power-split-length",
    ],
)
def test_out_of_range_values_exit_one_across_commands(args: list[str]) -> None:
    assert_clean_failure(invoke(args), 1)


@pytest.mark.parametrize(
    "payload",
    [
        '{"method": "bogus", "baseline_rate": 0.04, "relative_mde": 0.05, "daily_traffic": 50000}',
        '{"method": "fixed", "metric": "bogus", "baseline_rate": 0.04, "relative_mde": 0.05, "daily_traffic": 50000}',
        '{"method": "fixed", "baseline_rate": 0.04, "relative_mde": 0.05, "daily_traffic": 50000, "expected_split": [0.5, 0.3, 0.2]}',
        '{"method": "fixed", "baseline_rate": 0.04}',
        '{"baseline_rate": 0.04, "relative_mde": 0.05, "daily_traffic": 50000}',
    ],
    ids=[
        "unknown-method",
        "unknown-metric",
        "bad-split",
        "missing-assumptions",
        "missing-method",
    ],
)
def test_duration_input_file_content_errors_exit_one(payload: str, tmp_path: Path) -> None:
    scenario = tmp_path / "scenario.json"
    scenario.write_text(payload, encoding="utf-8")
    assert_clean_failure(invoke(["duration", "--input", str(scenario)]), 1)


@pytest.mark.parametrize(
    ("args", "name"),
    [
        (["analyze", "{csv}", "--method", "fixed", "--no-config"], "csv"),
        (["analyze", "{json}", "--method", "fixed", "--no-config"], "json"),
        (["srm", "{json}"], "json"),
        (["duration", "--input", "{json}", "--method", "fixed", "--no-config"], "json"),
    ],
    ids=["analyze-csv", "analyze-json", "srm", "duration"],
)
def test_input_that_fails_to_read_is_a_clean_error(
    args: list[str], name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = {"csv": tmp_path / "in.csv", "json": tmp_path / "in.json"}
    for path in paths.values():
        path.write_text("")
    monkeypatch.setattr(Path, "read_bytes", _raise_eio)
    result = invoke([str(paths[name]) if a == f"{{{name}}}" else a for a in args])
    assert_clean_failure(result, 1)
    assert f"Error: Could not read {paths[name]}: Input/output error" in result.output


def _raise_eio(self: Path) -> bytes:
    raise OSError(5, "Input/output error")


POSIX_FULL = pytest.mark.skipif(
    not os.path.exists("/dev/full"), reason="needs /dev/full to simulate a full stdout"
)
LOOKS = Path(__file__).resolve().parents[1] / "examples" / "sequential_looks"


@POSIX_FULL
@pytest.mark.parametrize(
    "args",
    [
        ["srm", "--visitors", "50000,48500"],
        ["analyze", str(LOOKS / "day1.csv"), "--method", "sequential"],
        [
            "duration",
            "--method",
            "fixed",
            "--baseline-rate",
            "0.04",
            "--daily-traffic",
            "2000",
            "--relative-mde",
            "0.05",
        ],
        ["doctor"],
        ["doctor", "--text"],
        ["example-input"],
        ["schema", "--all"],
    ],
    ids=["srm", "analyze", "duration", "doctor", "doctor-text", "example-input", "schema-all"],
)
def test_unwritable_stdout_is_a_clean_error(args: list[str], tmp_path: Path) -> None:
    with open("/dev/full", "w", encoding="utf-8") as full:
        proc = subprocess.run(
            [sys.executable, "-m", "abwise.cli", *args],
            stdout=full,
            stderr=subprocess.PIPE,
            text=True,
            timeout=60,
            cwd=tmp_path,
        )
    assert proc.returncode == 1, proc.stderr
    assert "Error: Could not write stdout: No space left on device" in proc.stderr
    assert "Traceback" not in proc.stderr


@POSIX_FULL
def test_unwritable_stdout_does_not_advance_state(tmp_path: Path) -> None:
    state = tmp_path / "state.json"
    base = [
        sys.executable,
        "-m",
        "abwise.cli",
        "analyze",
        str(LOOKS / "day1.csv"),
        "--method",
        "sequential",
        "--experiment-name",
        "c",
        "--state",
        str(state),
    ]
    first = subprocess.run(base, capture_output=True, text=True, timeout=60, cwd=tmp_path)
    assert first.returncode == 0, first.stderr
    before = state.read_text(encoding="utf-8")
    assert len(json.loads(before)["looks"]) == 1
    second_args = [*base]
    second_args[4] = str(LOOKS / "day2.csv")
    with open("/dev/full", "w", encoding="utf-8") as full:
        second = subprocess.run(
            second_args,
            stdout=full,
            stderr=subprocess.PIPE,
            text=True,
            timeout=60,
            cwd=tmp_path,
        )
    assert second.returncode == 1, second.stderr
    assert "Error: Could not write stdout: No space left on device" in second.stderr
    assert state.read_text(encoding="utf-8") == before
    assert len(json.loads(before)["looks"]) == 1


@pytest.mark.skipif(sys.platform == "win32", reason="closing fd 1 is POSIX only")
def test_closed_stdout_is_a_clean_error_and_writes_no_state(tmp_path: Path) -> None:
    state = tmp_path / "state.json"

    def close_stdout() -> None:
        os.close(1)

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "abwise.cli",
            "analyze",
            str(LOOKS / "day1.csv"),
            "--method",
            "sequential",
            "--experiment-name",
            "c",
            "--state",
            str(state),
        ],
        stderr=subprocess.PIPE,
        text=True,
        timeout=60,
        cwd=tmp_path,
        preexec_fn=close_stdout,
    )
    assert proc.returncode == 1, proc.stderr
    assert "Error: Could not write stdout: stdout is closed" in proc.stderr
    assert "Traceback" not in proc.stderr
    assert not state.exists()
