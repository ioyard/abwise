from __future__ import annotations

from pathlib import Path

import pytest
from conftest import invoke_fails, run_cli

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
    result = invoke_fails(run_cli("analyze", path, "--method", "fixed", *args), 1)
    return " ".join(result.output.split())


@pytest.mark.parametrize(
    ("text", "args"),
    [
        (DAILY_POSITIONAL, ()),
        (DAILY_STRATIFIED, ("--stratum-column", "country")),
    ],
)
def test_repeated_rows_warn_against_summing_daily_users(tmp_path, text, args):
    out = _fails(tmp_path, text, *args)
    assert "appear in more than one row" in out
    assert "combine rows" not in out
    assert "do not sum them" in out
    assert "https://github.com/ioyard/docs/blob/main/abwise/sql.md" in out


def test_row_level_table_with_two_value_columns_suggests_ratio(tmp_path):
    out = _fails(tmp_path, RATIO_ROWS)
    assert "--primary-metric ratio" in out
