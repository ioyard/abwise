"""A variant on several rows of an aggregated table must not be "fixed" by summing (issue #477).

Per-day rows of distinct users double-count anyone who returns on a second day, so the
error tells the user not to sum and how to get one row per variant instead.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from click.testing import CliRunner

from abwise.cli import cli

DAILY = (
    "dt,arm,users,orders\n"
    "2026-11-27,control,30000,1200\n2026-11-27,new,30000,1410\n"
    "2026-11-28,control,31000,1250\n2026-11-28,new,30500,1400\n"
)
DAILY_POSITIONAL = (
    "arm,users,orders\ncontrol,30000,1200\nnew,30000,1410\ncontrol,31000,1250\nnew,30500,1400\n"
)
DAILY_STRATIFIED = (
    "country,arm,users,orders,revenue\n"
    "GB,control,300,12,50.0\nGB,new,300,14,55.0\nGB,control,310,12,51.0\nGB,new,305,14,56.0\n"
)
RATIO_ROWS = "variant,orders,sessions\ncontrol,2,5\ncontrol,1,3\ntreatment,3,4\ntreatment,0,2\n"


def _fails(tmp_path: Path, text: str, *args: str) -> str:
    path = tmp_path / "in.csv"
    path.write_text(text, encoding="utf-8")
    result = CliRunner().invoke(cli, ["analyze", str(path), "--method", "fixed", *args])
    assert result.exit_code == 1, result.output
    return " ".join(result.output.split())


@pytest.mark.parametrize(
    ("text", "args"),
    [
        (DAILY, ("--columns", "variant=arm,visitors=users,conversions=orders")),
        (DAILY_POSITIONAL, ()),
        (DAILY_STRATIFIED, ("--stratum-column", "country")),
        (DAILY_STRATIFIED, ("--primary-metric", "ratio", "--stratum-column", "country")),
    ],
)
def test_repeated_rows_warn_against_summing_daily_users(tmp_path, text, args):
    out = _fails(tmp_path, text, *args)
    assert "appear in more than one row" in out
    assert "combine rows" not in out
    assert "do not sum them" in out
    assert "docs/sql.md" in out


def test_row_level_table_with_two_value_columns_suggests_ratio(tmp_path):
    out = _fails(tmp_path, RATIO_ROWS)
    assert "--primary-metric ratio" in out
