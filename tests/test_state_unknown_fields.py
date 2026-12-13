"""A sequential or group-sequential --state file with a field its schema forbids is rejected (#602)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from click.testing import CliRunner

from abwise.cli import cli

LOOKS = Path(__file__).resolve().parents[1] / "examples" / "sequential_looks"
METHODS = {
    "sequential": ("--method", "sequential"),
    "group-sequential": ("--method", "group-sequential", "--max-n-total", "72000"),
}


def _look(day: str, state: Path, method_args: tuple[str, ...]):
    args = ["analyze", str(LOOKS / f"{day}.csv"), *method_args, "--state", str(state)]
    return CliRunner().invoke(cli, [*args, "--experiment-name", "c", "--no-config"])


@pytest.mark.parametrize("method", METHODS)
def test_unknown_top_level_field_is_rejected_and_not_rewritten(tmp_path, method):
    state = tmp_path / "s.json"
    first = _look("day1", state, METHODS[method])
    assert first.exit_code == 0, first.output
    data = json.loads(state.read_text())
    data["cuped_setings"] = {"covariates": ["x"]}
    state.write_text(json.dumps(data, indent=2))
    tampered = state.read_text()

    second = _look("day2", state, METHODS[method])

    assert second.exit_code == 1, second.output
    assert "unknown field(s) cuped_setings." in second.output
    assert state.read_text() == tampered
