"""Positional CSV/XLSX reads reject repeated headers and rows of the wrong width (issue #236).

Without --columns, columns are read by position, so a repeated header must not collapse two
columns into one, and a row with a stray comma must not drop or shift a cell.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from click.testing import Result
from conftest import invoke_fails, invoke_ok, run_cli
from openpyxl import Workbook


def assert_fails(
    args: list[str], text: str, *needles: str, tmp_path: Path, name: str = "in.csv"
) -> Result:
    path = tmp_path / name
    path.write_text(text)
    return invoke_fails(run_cli(*args, path), 1, *needles)


DUP = "variant,visitors,visitors,conversions\ncontrol,28000,30000,1200\nb,28000,30000,1410\n"
LONG = "variant,visitors,conversions\ncontrol,30000,1200,55\nb,30000,1410\n"
SHORT = "variant,visitors,conversions\ncontrol,30000,1200\nb,30000\n"


def test_analyze_rejects_repeated_header(tmp_path):
    assert_fails(["analyze", "--method", "fixed"], DUP, "repeats 'visitors'", tmp_path=tmp_path)


@pytest.mark.parametrize(
    ("text", "want"),
    [
        (LONG, "line 2 has 4 cells but the header has 3"),
        (SHORT, "line 3 has 2 cells but the header has 3"),
    ],
    ids=["long-row", "short-row"],
)
def test_analyze_rejects_row_of_wrong_width(tmp_path, text, want):
    assert_fails(["analyze", "--method", "fixed"], text, want, tmp_path=tmp_path)


def test_duration_rejects_unquoted_thousands_separator(tmp_path):
    text = "method,baseline_rate,relative_mde,daily_traffic\nfixed,0.04,0.05,50,000\n"
    assert_fails(
        ["duration", "--input"],
        text,
        "line 2 has 5 cells but the header has 4",
        tmp_path=tmp_path,
    )


def test_xlsx_rejects_repeated_header(tmp_path):
    wb = Workbook()
    ws = wb.active
    assert ws is not None
    for row in DUP.splitlines():
        ws.append([int(c) if c.isdigit() else c for c in row.split(",")])
    wb.save(tmp_path / "dup.xlsx")
    invoke_fails(
        run_cli("analyze", tmp_path / "dup.xlsx", "--method", "fixed"), 1, "repeats 'visitors'"
    )


def test_blank_lines_and_blank_rows_are_still_skipped(tmp_path):
    clean = "variant,visitors,conversions\ncontrol,30000,1200\nb,30000,1410\n"
    messy = "variant,visitors,conversions\n\ncontrol,30000,1200\n,,\n\nb,30000,1410\n\n"
    (tmp_path / "clean.csv").write_text(clean)
    (tmp_path / "messy.csv").write_text(messy)
    want = invoke_ok("analyze", tmp_path / "clean.csv", "--method", "fixed")
    got = invoke_ok("analyze", tmp_path / "messy.csv", "--method", "fixed")
    assert got["comparisons"] == want["comparisons"]


def test_repeated_blank_headers_over_empty_columns_still_read(tmp_path):
    """A spreadsheet export can leave several unnamed, empty trailing columns."""
    text = "method,baseline_rate,relative_mde,daily_traffic,,\nfixed,0.04,0.05,5000,,\n"
    (tmp_path / "padded.csv").write_text(text)
    data = invoke_ok("duration", "--input", tmp_path / "padded.csv")
    assert data["assumptions"]["daily_total_traffic"] == 5000


def test_data_under_a_second_unnamed_column_is_rejected(tmp_path):
    text = "variant,visitors,conversions,,\ncontrol,30000,1200,,\nb,30000,1410,,7\n"
    assert_fails(
        ["analyze", "--method", "fixed"], text, "line 3 has data in column 5", tmp_path=tmp_path
    )


def test_duration_rejects_headers_that_name_one_field_twice(tmp_path):
    text = (
        "method,baseline_rate,relative_mde,Relative_MDE,daily_traffic\nfixed,0.04,0.05,0.5,5000\n"
    )
    assert_fails(["duration", "--input"], text, "'relative_mde' more than once", tmp_path=tmp_path)


@pytest.mark.parametrize(
    ("header", "want"),
    [
        ("variant,visitors,conversions,sessions", "'conversions' is in the 'revenue_sum' position"),
        (
            "variant,visitors,revenue_sum_squares,revenue_sum",
            "'revenue_sum_squares' is in the 'revenue_sum' position",
        ),
    ],
    ids=["conversions-in-revenue-sum", "swapped-revenue-columns"],
)
def test_four_col_contradictory_headers_exit_1_and_suggest_columns(tmp_path, header, want):
    rows_txt = "control,30000,1200,31000\nnew_checkout,30000,1410,30500\n"
    text = f"{header}\n{rows_txt}"
    assert_fails(["analyze", "--method", "fixed"], text, want, "--columns", tmp_path=tmp_path)


def test_four_col_xlsx_contradictory_headers_rejected(tmp_path):
    wb = Workbook()
    ws = wb.active
    assert ws is not None
    ws.append(["variant", "visitors", "conversions", "sessions"])
    ws.append(["control", 30000, 1200, 31000])
    ws.append(["new_checkout", 30000, 1410, 30500])
    path = tmp_path / "four.xlsx"
    wb.save(path)
    invoke_fails(run_cli("analyze", path, "--method", "fixed"), 1, "--columns", "'conversions'")


@pytest.mark.parametrize(
    "header",
    [
        "variant,visitors,revenue_sum,revenue_sum_squares",
        "a,b,c,d",
    ],
    ids=["canonical", "generic"],
)
def test_four_col_matching_or_generic_headers_still_analyse_as_arpu(tmp_path, header):
    text = f"{header}\ncontrol,1000,5000,60000\ntreatment,1000,5300,64000\n"
    path = tmp_path / "arpu.csv"
    path.write_text(text)
    data = invoke_ok("analyze", path, "--method", "fixed")
    assert data["analysis_settings"]["primary_metric"] == "arpu"


def test_four_col_with_explicit_columns_mapping_succeeds(tmp_path):
    text = (
        "variant,visitors,conversions,sessions\n"
        "control,30000,1200,31000\n"
        "new_checkout,30000,1410,30500\n"
    )
    path = tmp_path / "four.csv"
    path.write_text(text)
    data = invoke_ok(
        "analyze",
        path,
        "--method",
        "fixed",
        "--columns",
        "variant=variant,visitors=visitors,conversions=conversions",
    )
    assert data["analysis_settings"]["primary_metric"] == "conversion_rate"
    assert data["comparisons"][0]["significant"] is True
