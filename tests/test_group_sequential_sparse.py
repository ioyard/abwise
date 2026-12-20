"""Group-sequential conversion analysis on sparse tables (issue #776, after #465)."""

import json
from pathlib import Path

import pytest
from click.testing import CliRunner

from abwise.cli import cli


def first_look(
    tmp_path: Path, c: tuple[int, int], t: tuple[int, int], max_n_total: int = 1_000_000
) -> dict:
    """One group-sequential look on a control and a treatment given as (conversions, visitors)."""
    variants = [
        {"name": "control", "is_control": True, "visitors": c[1], "conversions": c[0]},
        {"name": "treatment", "visitors": t[1], "conversions": t[0]},
    ]
    data = tmp_path / "look.json"
    data.write_text(json.dumps({"experiment_name": "x", "variants": variants}), encoding="utf-8")
    args = ["analyze", str(data), "--no-config", "--method", "group-sequential"]
    args += ["--state", str(tmp_path / "gs.json"), "--max-n-total", str(max_n_total)]
    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 0, result.output
    return json.loads(result.stdout)


@pytest.mark.parametrize(
    ("c", "t"),
    [((0, 100), (0, 100)), ((1, 100), (0, 100)), ((0, 100), (1, 100))],
)
def test_interval_stays_inside_feasible_difference(tmp_path: Path, c, t):
    # An early O'Brien-Fleming boundary (about 158 at 200 of 1,000,000) times a sparse table's
    # standard error reached +/-2.19 on 0 vs 0 before the clip.
    out = first_look(tmp_path, c, t)
    comp = out["comparisons"][0]
    assert -1.0 <= comp["ci_low"] <= comp["absolute_lift"] <= comp["ci_high"] <= 1.0
    running = out["analysis_settings"]["group_sequential"]["running_intervals"]["treatment"]
    assert (running["ci_low"], running["ci_high"]) == (comp["ci_low"], comp["ci_high"])


@pytest.mark.parametrize(
    ("c", "t", "sparse"),
    [
        ((0, 1000), (0, 1000), True),
        ((2, 1000), (3, 1000), True),
        ((400, 10_000), (460, 10_000), False),
    ],
)
def test_sparse_table_raises_the_flag_fixed_raises(tmp_path: Path, c, t, sparse):
    assert ("sparse_conversions" in first_look(tmp_path, c, t)["risk_flags"]) is sparse


def test_validate_only_raises_the_flag_too(tmp_path: Path):
    variants = [
        {"name": "control", "is_control": True, "visitors": 1000, "conversions": 0},
        {"name": "treatment", "visitors": 1000, "conversions": 0},
    ]
    data = tmp_path / "look.json"
    data.write_text(json.dumps({"variants": variants}), encoding="utf-8")
    args = ["analyze", str(data), "--no-config", "--method", "group-sequential", "--validate-only"]
    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 0, result.output
    assert "sparse_conversions" in json.loads(result.stdout)["risk_flags"]
