"""Compatibility kept for the abwise rename: the `ablift` command, `[tool.ablift]`, 1.0.0 state files."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

from click.testing import CliRunner

from abwise.cli import LEGACY_COMMAND_NOTE, cli

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "examples" / "checkout_test.csv"


def run_in(tmp_path: Path, monkeypatch, args: list[str], **kwargs):
    monkeypatch.chdir(tmp_path)
    return CliRunner().invoke(cli, args, **kwargs)


def test_tool_ablift_still_works_with_a_deprecation_note(tmp_path, monkeypatch):
    (tmp_path / "pyproject.toml").write_text('[tool.ablift]\nmethod = "fixed"\n')
    result = run_in(tmp_path, monkeypatch, ["analyze", str(CSV)])
    assert result.exit_code == 0, result.stderr
    assert json.loads(result.stdout)["method"] == "fixed"
    assert "[tool.ablift] is deprecated" in result.stderr
    assert "[tool.abwise]" in result.stderr


def test_tool_abwise_gives_no_note(tmp_path, monkeypatch):
    (tmp_path / "pyproject.toml").write_text('[tool.abwise]\nmethod = "fixed"\n')
    result = run_in(tmp_path, monkeypatch, ["analyze", str(CSV)])
    assert result.exit_code == 0, result.stderr
    assert "deprecated" not in result.stderr


def test_both_tables_exit_1_naming_both(tmp_path, monkeypatch):
    (tmp_path / "pyproject.toml").write_text(
        '[tool.abwise]\nmethod = "fixed"\n[tool.ablift]\nmethod = "fixed"\n'
    )
    result = run_in(tmp_path, monkeypatch, ["analyze", str(CSV)])
    assert result.exit_code == 1
    assert "[tool.abwise]" in result.stderr
    assert "[tool.ablift]" in result.stderr


def test_ablift_command_name_prints_the_note_and_keeps_stdout():
    old = CliRunner().invoke(cli, ["--version"], prog_name="ablift")
    new = CliRunner().invoke(cli, ["--version"], prog_name="abwise")
    assert LEGACY_COMMAND_NOTE in old.stderr
    assert LEGACY_COMMAND_NOTE not in new.stderr
    assert new.stderr == ""
    assert old.exit_code == new.exit_code == 0
    assert "abwise" in old.stdout


def test_installed_ablift_alias_runs():
    exe = shutil.which("ablift", path=str(Path(sys.executable).parent))
    assert exe, "the ablift console script is missing from the environment"
    done = subprocess.run([exe, "--version"], capture_output=True, text=True, check=False)
    assert done.returncode == 0
    assert LEGACY_COMMAND_NOTE in done.stderr
    assert done.stdout.startswith("abwise")


def test_state_file_written_by_ablift_1_0_0_still_loads(tmp_path, monkeypatch):
    state = tmp_path / "exp.state.json"
    shutil.copy(ROOT / "tests" / "fixtures" / "state_from_1_0_0.json", state)
    before = json.loads(state.read_text())
    result = run_in(
        tmp_path,
        monkeypatch,
        ["analyze", str(CSV), "--method", "sequential", "--no-config", "--state", str(state)],
    )
    assert result.exit_code == 0, result.stderr
    after = json.loads(state.read_text())
    assert len(after["looks"]) == len(before["looks"]) + 1
