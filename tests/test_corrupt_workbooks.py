"""Corrupt or malformed .xlsx/.xlsm input fails cleanly: exit 1, ``Error:``, never a traceback."""

from __future__ import annotations

import zipfile
from collections.abc import Callable, Sequence
from pathlib import Path

import openpyxl
import pytest
from conftest import invoke_fails, run_cli

from abwise.connectors import read_table

SHEET_XML = "xl/worksheets/sheet1.xml"


def save_workbook(path: Path) -> None:
    wb = openpyxl.Workbook()
    ws = wb.active
    assert ws is not None
    ws.append(["variant", "visitors", "conversions"])
    ws.append(["control", 1000, 50])
    ws.append(["treatment", 1000, 60])
    wb.save(path)


def rewrite_member(path: Path, member: str, edit: Callable[[bytes], bytes]) -> None:
    """Replace one archive member of the workbook at ``path`` with ``edit(content)``."""
    with zipfile.ZipFile(path) as source:
        members = {name: source.read(name) for name in source.namelist()}
    members[member] = edit(members[member])
    with zipfile.ZipFile(path, "w") as target:
        for name, content in members.items():
            target.writestr(name, content)


def random_bytes(path: Path) -> None:
    path.write_bytes(bytes(range(256)) * 4)


def truncated_sheet_xml(path: Path) -> None:
    """The workbook opens; the damage shows only once the rows are read."""
    save_workbook(path)
    rewrite_member(path, SHEET_XML, lambda xml: xml[: xml.index(b"</sheetData>") - 10])


DAMAGED = "Could not read Excel workbook '{path}': "


@pytest.mark.parametrize(
    ("command", "corrupt", "suffix", "message"),
    [
        pytest.param(
            ["analyze", "--method", "bayesian"],
            random_bytes,
            ".xlsx",
            "This file is not an Excel workbook",
            id="analyze-random-bytes",
        ),
        pytest.param(
            ["analyze", "--method", "bayesian"],
            truncated_sheet_xml,
            ".xlsx",
            DAMAGED,
            id="analyze-truncated-sheet",
        ),
    ],
)
def test_corrupt_workbook_is_a_clean_error(
    tmp_path: Path,
    command: list[str],
    corrupt: Callable[[Path], None],
    suffix: str,
    message: str,
) -> None:
    path = tmp_path / f"bad{suffix}"
    corrupt(path)

    result = run_cli(*command, path)

    invoke_fails(result, 1, message.format(path=path), stderr_only=True)
    assert result.stderr.startswith("Error: ")


HEADER = ["variant", "visitors", "conversions"]
ROWS = [["control", 1000, 50], ["treatment", 1000, 60]]


def write_sheet(path: Path, rows: Sequence[Sequence[object]], merge: str | None = None) -> Path:
    wb = openpyxl.Workbook()
    ws = wb.active
    assert ws is not None
    for row in rows:
        ws.append(row)
    if merge is not None:
        ws.merge_cells(merge)
    wb.save(path)
    return path


@pytest.mark.parametrize(
    ("rows", "merge", "message"),
    [
        pytest.param(
            [[], HEADER, *ROWS],
            None,
            "Row 1 of the sheet is empty, but the headers must be on row 1 (the first row with "
            "data is row 2). Delete the empty rows above the headers.",
            id="blank-first-row",
        ),
        pytest.param(
            [HEADER, ["control", 1000, 50], [None, 1000, 55], ["treatment", 1000, 60]],
            "A2:A3",
            "Row 3 has data but its variant cell (column 'variant') is empty. Fill in the variant "
            "name, or delete the row. Rows are numbered as in a spreadsheet, with the header as "
            "row 1. If the name is in a merged cell, unmerge it",
            id="merged-variant-names",
        ),
    ],
)
def test_sheet_layout_errors_name_the_cell_and_the_fix(
    tmp_path: Path, rows: list[list[object]], merge: str | None, message: str
) -> None:
    path = write_sheet(tmp_path / "in.xlsx", rows, merge)

    result = run_cli("analyze", path, "--method", "fixed")

    assert result.exit_code == 1, result.output
    assert message in result.stderr, result.stderr


def test_columns_mapping_ignores_an_unlabelled_column(tmp_path: Path) -> None:
    # --columns reads only the headers it names, so a note beside the table is harmless.
    path = write_sheet(tmp_path / "in.xlsx", [HEADER, *ROWS, [None, None, None, "Total: 2000"]])

    result = run_cli(
        "analyze",
        path,
        "--method",
        "fixed",
        "--columns",
        "variant=variant,visitors=visitors,conversions=conversions",
    )

    assert result.exit_code == 0, result.output


def test_merged_header_over_an_empty_column_still_reads(tmp_path: Path) -> None:
    rows = [
        ["variant", "visitors", None, "conversions"],
        ["control", 1000, None, 50],
        ["treatment", 1000, None, 60],
    ]
    path = write_sheet(tmp_path / "in.xlsx", rows, "B1:C1")

    assert [row["conversions"] for row in read_table(str(path))] == [50, 60]


@pytest.mark.parametrize(
    ("cell", "exit_code"),
    [
        pytest.param((1, 3), 0, id="unmapped"),
        pytest.param((1, 2), 1, id="mapped"),
    ],
)
def test_columns_checks_formulas_only_in_mapped_columns(
    tmp_path: Path, cell: tuple[int, int], exit_code: int
) -> None:
    rows = [
        ["variant", "visitors", "conversions", "rate"],
        ["control", 30000, 1200, 0.04],
        ["treatment", 30000, 1410, 0.047],
    ]
    rows[cell[0]][cell[1]] = "=1+1"
    path = write_sheet(tmp_path / "in.xlsx", rows)
    mapping = "variant=variant,visitors=visitors,conversions=conversions"

    result = run_cli("analyze", path, "--method", "fixed", "--columns", mapping)

    assert result.exit_code == exit_code, result.output
    assert ("holds the formula =1+1" in result.stderr) == bool(exit_code), result.stderr


def test_workbook_read_as_text_says_it_is_a_workbook(tmp_path: Path) -> None:
    path = write_sheet(tmp_path / "in.xlsx", [HEADER, *ROWS])

    result = run_cli("analyze", "-", "--method", "fixed", stdin=path.read_bytes())

    invoke_fails(result, 1, "Input is an Excel workbook, not CSV or JSON text.", stderr_only=True)
