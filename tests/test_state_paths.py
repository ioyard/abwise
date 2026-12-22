"""A --state file is only ever replaced atomically, and only in a directory that exists (#252)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from click.testing import Result
from conftest import EXAMPLES, run_cli

LOOKS = EXAMPLES / "sequential_looks"
not_root = pytest.mark.skipif(
    not hasattr(os, "geteuid") or os.geteuid() == 0, reason="root can write to read-only dirs"
)


def look(day: int, state: Path, *extra: str, cwd: Path | None = None) -> Result:
    return run_cli(
        "analyze",
        LOOKS / f"day{day}.csv",
        "--method",
        "sequential",
        "--experiment-name",
        "c",
        "--state",
        state,
        *extra,
        cwd=cwd,
    )


@pytest.mark.parametrize("validate_only", [False, True])
def test_a_state_path_in_a_missing_directory_exits_1_and_creates_nothing(
    tmp_path: Path, validate_only: bool
) -> None:
    missing = tmp_path / "typo" / "sub"
    extra = ["--validate-only"] if validate_only else ["--output", str(tmp_path / "o.json")]
    result = look(1, missing / "s.json", *extra)
    assert result.exit_code == 1, result.output
    assert f"directory {missing} does not exist" in result.output
    assert not (tmp_path / "typo").exists()
    assert not (tmp_path / "o.json").exists()


def test_a_state_symlink_into_a_missing_directory_exits_1_and_creates_nothing(
    tmp_path: Path,
) -> None:
    link = tmp_path / "s.json"
    link.symlink_to(tmp_path / "unmounted" / "s.json")
    result = look(1, link)
    assert result.exit_code == 1, result.output
    assert f"directory {tmp_path / 'unmounted'} does not exist" in result.output
    assert not (tmp_path / "unmounted").exists()


def test_output_and_report_may_still_create_their_directories(tmp_path: Path) -> None:
    out, report = tmp_path / "new" / "o.json", tmp_path / "other" / "r.md"
    result = look(1, tmp_path / "s.json", "--output", str(out), "--report", str(report))
    assert result.exit_code == 0, result.output
    assert out.exists() and report.exists()


@not_root
def test_a_state_file_that_cannot_be_replaced_atomically_is_not_written(tmp_path: Path) -> None:
    folder = tmp_path / "read-only"
    folder.mkdir()
    state = folder / "s.json"
    assert look(1, state).exit_code == 0
    before = state.read_bytes()
    output = tmp_path / "o.json"
    folder.chmod(0o500)
    try:
        result = look(2, state, "--output", str(output))
    finally:
        folder.chmod(0o700)
    assert result.exit_code == 1, result.output
    assert f"Could not write {state}" in result.output
    assert "cannot be replaced atomically" in result.output
    assert state.read_bytes() == before
    assert not output.exists()
    assert len(json.loads(before)["looks"]) == 1


@not_root
def test_a_read_only_state_file_exits_1_and_writes_nothing(tmp_path: Path) -> None:
    state = tmp_path / "s.json"
    assert look(1, state).exit_code == 0
    before = state.read_bytes()
    output = tmp_path / "o.json"
    state.chmod(0o444)
    try:
        result = look(2, state, "--output", str(output))
    finally:
        state.chmod(0o644)
    assert result.exit_code == 1, result.output
    assert f"Could not write {state}: the file is read-only. Nothing was written." in result.output
    assert state.read_bytes() == before
    assert not output.exists()


def test_a_dash_state_path_exits_2_and_writes_nothing(tmp_path: Path) -> None:
    result = look(1, Path("-"), cwd=tmp_path)
    assert result.exit_code == 2, result.output
    assert "--state needs a file path" in result.output
    assert result.stdout == ""
    assert list(tmp_path.iterdir()) == []
