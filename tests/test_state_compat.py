"""A --state file written by ablift 1.0.0 still continues under abwise."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from conftest import EXAMPLES, run_cli

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "state_from_1_0_0.json"


def test_state_file_written_by_ablift_1_0_0_still_loads(tmp_path, monkeypatch):
    state = tmp_path / "exp.state.json"
    shutil.copy(FIXTURE, state)
    before = json.loads(state.read_text())
    monkeypatch.chdir(tmp_path)
    result = run_cli(
        "analyze",
        EXAMPLES / "checkout_test.csv",
        "--method",
        "sequential",
        "--no-config",
        "--state",
        state,
    )
    assert result.exit_code == 0, result.stderr
    after = json.loads(state.read_text())
    assert len(after["looks"]) == len(before["looks"]) + 1
