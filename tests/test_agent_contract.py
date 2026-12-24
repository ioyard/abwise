"""Every public subcommand keeps the agent-CLI contract (#313).

stdout carries one JSON object on success and nothing else; diagnostics and
warnings go to stderr; a non-TTY run never emits ANSI escapes. Each case is the
smallest valid invocation of that command, so a change that leaks a warning onto
stdout or starts printing colour fails here instead of in a caller's parser.
Refusals pin the documented exit codes (docs/stability.md#exit-codes): usage and
path-clash errors exit 2, value, config and state errors exit 1, and failed
checks or risk flags still exit 0.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import conversion_payload, invoke_fails, run_cli

from abwise.cli import cli

ANSI = "\x1b["

DID_CSV = """unit,period,outcome,treated
u1,1,10.0,0
u1,2,12.0,1
u2,1,11.0,0
u2,2,13.5,1
u3,1,9.0,0
u3,2,9.5,0
u4,1,10.5,0
u4,2,10.8,0
"""

ANALYZE = conversion_payload(treatment=(1000, 46), experiment_name="contract")
COMMANDS = [
    *("analyze", "srm", "inspect", "did"),
    *("duration", "power", "schema", "doctor", "example-input"),
]


def _run(args, stdin=None, files=None, cwd: Path | None = None):
    """Invoke in ``cwd`` (writing any ``files`` first)."""
    if cwd is not None:
        for name, text in (files or {}).items():
            (cwd / name).write_text(text, encoding="utf-8")
    return run_cli(*args, stdin=stdin, cwd=cwd)


def _assert_contract(result):
    assert result.exit_code == 0, result.output
    assert ANSI not in result.stdout, "stdout carries ANSI escapes"
    assert ANSI not in result.stderr, "stderr carries ANSI escapes"
    payload = json.loads(result.stdout)
    assert isinstance(payload, dict), type(payload).__name__
    return payload


def test_every_public_subcommand_returns_clean_json(tmp_path: Path):
    # A new subcommand must join COMMANDS, and so this contract suite, before it ships.
    public = {name for name, command in cli.commands.items() if not command.hidden}
    assert set(COMMANDS) == public

    cases = [
        (["analyze", "--no-config", "-", "--input-format", "json"], json.dumps(ANALYZE), "method"),
        (["srm", "--visitors", "1000,1000"], None, "passed"),
        (["inspect", "-"], "user_id,variant\n1,a\n2,b\n", "checks"),
        (["did", "-"], DID_CSV, "method"),
        (
            [
                "duration",
                "--no-config",
                "--method",
                "fixed",
                "--metric",
                "conversion_rate",
                "--baseline-rate",
                "0.04",
                "--relative-mde",
                "0.1",
                "--daily-traffic",
                "2000",
            ],
            None,
            "estimated_days",
        ),
        (
            [
                "power",
                "--no-config",
                "--method",
                "fixed",
                "--metric",
                "conversion_rate",
                "--baseline-rate",
                "0.04",
                "--relative-mde",
                "0.1",
                "--n-per-variant",
                "5000",
            ],
            None,
            "power",
        ),
        (["schema", "analyze-output"], None, "$schema"),
        (["doctor"], None, "ok"),
        (["example-input"], None, "variants"),
    ]
    assert [args[0] for args, _, _ in cases] == COMMANDS
    for args, stdin, expected_key in cases:
        payload = _assert_contract(_run(args, stdin=stdin, cwd=tmp_path))
        assert expected_key in payload, (args[0], payload)


def test_failed_srm_check_still_exits_zero(tmp_path: Path):
    payload = _assert_contract(_run(["srm", "--visitors", "1000,1500"], cwd=tmp_path))
    assert payload["passed"] is False


@pytest.mark.parametrize(
    ("args", "exit_code"),
    [
        (["analyze", "--no-config", "-", "--input-format", "json"], 1),
        (["schema", "bogus"], 2),
    ],
)
def test_a_refusal_keeps_stdout_clean(args, exit_code, tmp_path: Path):
    """A refusal goes to stderr with a non-zero exit, never a half-written stdout."""
    result = _run(args, stdin="{not json", cwd=tmp_path)
    assert result.exit_code == exit_code, result.output
    assert result.stdout == ""
    assert result.stderr.strip() != ""
    assert ANSI not in result.stderr


@pytest.mark.parametrize("command", ["analyze", "duration"])
def test_missing_input_exits_without_waiting_on_stdin(command, tmp_path: Path):
    """A real process with missing args and closed stdin exits 2 at once, uncoloured."""
    env = {**os.environ, "NO_COLOR": "1", "CLICOLOR": "0"}
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "abwise.cli", command],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=30,
            cwd=tmp_path,
            env=env,
        )
    except subprocess.TimeoutExpired:
        pytest.fail(f"abwise {command} with no input hung")
    assert proc.returncode == 2, proc.stderr
    assert proc.stdout == ""
    assert "Usage:" in proc.stderr
    assert ANSI not in proc.stderr


def _assert_refusal(result, exit_code, message):
    """Exit ``exit_code``, nothing on stdout, the reason on stderr without ANSI."""
    invoke_fails(result, exit_code, message, stderr_only=True)
    assert ANSI not in result.stderr


ANALYZE_FILE = {"in.json": json.dumps(ANALYZE)}


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["analyze", "in.json", "--no-config", "--output", "in.json"], "INPUT and --output"),
        (["analyze", "in.json", "--no-config", "--report", "-"], "--report '-'"),
    ],
    ids=["input-output", "report-stdout-without-output"],
)
def test_a_path_clash_is_a_usage_error(args, message, tmp_path: Path):
    """Two flags naming the same file is an invocation error: exit 2, nothing written."""
    _assert_refusal(_run(args, files=ANALYZE_FILE, cwd=tmp_path), 2, message)


def test_a_malformed_config_is_a_value_error(tmp_path: Path):
    """A broken ``[tool.abwise]`` table exits 1 and names the fix; it never half-runs."""
    result = _run(
        ["analyze", "in.json"],
        files={**ANALYZE_FILE, "pyproject.toml": "[tool.abwise\n"},
        cwd=tmp_path,
    )
    _assert_refusal(result, 1, "could not parse it")
    assert "--no-config" in result.stderr


SEQUENTIAL_LOOK = [
    "analyze",
    "in.json",
    "--no-config",
    "--method",
    "sequential",
    "--state",
    "state.json",
]


def test_an_unusable_state_file_is_a_value_error(tmp_path: Path):
    _assert_refusal(
        _run(SEQUENTIAL_LOOK, files={**ANALYZE_FILE, "state.json": "{not json"}, cwd=tmp_path),
        1,
        "not valid JSON",
    )


def test_a_look_that_does_not_continue_the_state_is_a_value_error(tmp_path: Path):
    """Shrinking cumulative counts against the recorded look exits 1 with stdout empty."""
    smaller = conversion_payload(control=(500, 20), treatment=(500, 23), experiment_name="contract")
    (tmp_path / "in.json").write_text(json.dumps(ANALYZE), encoding="utf-8")
    _assert_contract(run_cli(*SEQUENTIAL_LOOK, cwd=tmp_path))
    (tmp_path / "in.json").write_text(json.dumps(smaller), encoding="utf-8")
    _assert_refusal(run_cli(*SEQUENTIAL_LOOK, cwd=tmp_path), 1, "does not continue")


IMBALANCED = conversion_payload(
    control=(1000, 40), treatment=(1500, 46), experiment_name="contract"
)


def test_validate_only_risk_flags_still_exit_zero(tmp_path: Path):
    """A validation pass that raises a data-quality flag reports it in JSON, exit 0."""
    payload = _assert_contract(
        _run(
            ["analyze", "--no-config", "-", "--validate-only"],
            stdin=json.dumps(IMBALANCED),
            cwd=tmp_path,
        )
    )
    assert payload["valid"] is True
    assert "srm_detected" in payload["risk_flags"]


def test_failed_aa_check_still_exits_zero(tmp_path: Path):
    payload = _assert_contract(
        _run(["analyze", "--no-config", "-", "--aa"], stdin=json.dumps(IMBALANCED), cwd=tmp_path)
    )
    assert payload["aa_check"]["passed"] is False
    assert "aa_validation_failed" in payload["risk_flags"]


def test_report_to_stdout_with_output_file_is_the_one_non_json_success(tmp_path: Path):
    """``--report - --output FILE`` prints Markdown to stdout and the JSON to the file."""
    (tmp_path / "in.json").write_text(json.dumps(ANALYZE), encoding="utf-8")
    result = run_cli(
        "analyze", "in.json", "--no-config", "--report", "-", "--output", "out.json", cwd=tmp_path
    )
    assert result.exit_code == 0, result.output
    assert result.stdout.startswith("# ")
    assert ANSI not in result.stdout
    assert json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))["method"] == "fixed"


def _stripped_env():
    """PATH plus what Windows needs to start Python; no HOME, config, proxy or colour vars."""
    keep = ("PATH", "SYSTEMROOT", "SystemRoot")
    return {k: v for k, v in os.environ.items() if k in keep}


@pytest.mark.parametrize(
    "args",
    [["schema", "--all"], ["doctor"], ["analyze", "--help"]],
    ids=lambda args: " ".join(args),
)
def test_discovery_works_offline_in_an_empty_directory(args, tmp_path: Path):
    """Schemas, doctor and help need no config, HOME or network (``-I`` ignores cwd and PYTHON* vars)."""
    proc = subprocess.run(
        [sys.executable, "-I", "-m", "abwise.cli", *args],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=30,
        cwd=tmp_path,
        env=_stripped_env(),
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stderr == ""
    if args[-1] == "--help":
        assert "Usage:" in proc.stdout
    else:
        assert isinstance(json.loads(proc.stdout), dict)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.skipif(sys.platform == "win32", reason="pty is POSIX-only")
@pytest.mark.parametrize(
    ("args", "exit_code"),
    [
        (["srm", "--visitors", "1000,1500"], 0),
        (["srm", "--visitors", "x"], 1),
    ],
    ids=["success", "exit-1"],
)
def test_no_ansi_on_a_tty_with_no_color_and_clicolor(args, exit_code):
    """Even attached to a terminal, ``NO_COLOR=1 CLICOLOR=0`` keeps every path uncoloured."""
    import pty
    import select
    import time

    primary, secondary = pty.openpty()
    env = {**os.environ, "NO_COLOR": "1", "CLICOLOR": "0"}
    proc = subprocess.Popen(
        [sys.executable, "-m", "abwise.cli", *args],
        stdin=subprocess.DEVNULL,
        stdout=secondary,
        stderr=secondary,
        env=env,
    )
    # Drain the primary while the child runs: macOS pty buffers are smaller than
    # `--help`, and macOS drops unread output once every secondary fd closes, so
    # this process keeps `secondary` open until the final drain (#427).
    output = b""
    deadline = time.monotonic() + 30
    try:
        while True:
            exited = proc.poll() is not None
            while select.select([primary], [], [], 0.05)[0]:
                output += os.read(primary, 65536)
            if exited or time.monotonic() > deadline:
                break
    finally:
        if proc.poll() is None:
            proc.kill()
        os.close(secondary)
        os.close(primary)
    assert proc.wait() == exit_code, output
    assert output.strip()
    assert ANSI.encode() not in output
