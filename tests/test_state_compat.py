"""A --state file written by ablift 1.0.0 still continues under abwise."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from click.testing import CliRunner

from abwise.cli import cli

ROOT = Path(__file__).resolve().parents[1]


def test_state_file_written_by_ablift_1_0_0_still_loads(tmp_path, monkeypatch):
    state = tmp_path / "exp.state.json"
    shutil.copy(ROOT / "tests" / "fixtures" / "state_from_1_0_0.json", state)
    before = json.loads(state.read_text())
    monkeypatch.chdir(tmp_path)
    args = ["analyze", str(ROOT / "examples" / "checkout_test.csv"), "--method", "sequential"]
    result = CliRunner().invoke(cli, [*args, "--no-config", "--state", str(state)])
    assert result.exit_code == 0, result.stderr
    after = json.loads(state.read_text())
    assert len(after["looks"]) == len(before["looks"]) + 1
