"""A row with data but no variant name is an input error in CSV and XLSX alike (issue #92).

XLSX used to name such a variant "None" and CSV dropped the row silently. Rows with no data at
all, such as trailing spreadsheet rows or blank CSV lines, are still skipped.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import pytest
from click.testing import CliRunner, Result
from openpyxl import Workbook

from abwise.cli import cli
from abwise.connectors import build_payload_from_rows

ISSUE_ROWS: list[list[object]] = [
    ["arm", "users", "conv"],
    ["control", 1000, 50],
    ["b", 1000, 65],
    [None, 1000, 70],
]
CLEAN_CSV = "arm,users,conv\ncontrol,1000,50\nb,1000,65\n"


def run(*args: object, input: str | None = None) -> Result:
    argv = ["analyze", *map(str, args), "--no-config", "--experiment-name", "x"]
    if "--method" not in argv:
        argv += ["--method", "bayesian"]  # the method these tests were written against
    return CliRunner().invoke(cli, argv, input=input)


def ok(*args: object, input: str | None = None) -> str:
    result = run(*args, input=input)
    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)
    data["analysis_settings"].pop("run_at", None)
    return json.dumps(data, indent=2) + "\n"


def fails(*args: object, input: str | None = None) -> str:
    result = run(*args, input=input)
    assert result.exit_code == 1, result.output
    return result.output


def write_csv(tmp_path: Path, text: str, name: str = "in.csv") -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8", newline="")
    return path


def write_xlsx(tmp_path: Path, rows: Sequence[Sequence[object]], name: str = "in.xlsx") -> Path:
    wb = Workbook()
    ws = wb.active
    assert ws is not None
    for row in rows:
        ws.append(row)
    path = tmp_path / name
    wb.save(path)
    return path


def assert_names_row(output: str, row: int, column: str = "arm") -> None:
    assert f"Row {row} has data but its variant cell (column '{column}') is empty" in output, output


# --------------------------------------------------------------------------------------------
# Positional reads


def test_issue_repro_xlsx_is_rejected(tmp_path):
    out = fails(write_xlsx(tmp_path, ISSUE_ROWS))
    assert_names_row(out, 4)
    assert "None" not in out


@pytest.mark.parametrize(
    ("text", "row"),
    [
        ("arm,users,conv\ncontrol,1000,50\nb,1000,65\n,1000,70\n", 4),  # the issue's repro
        ('arm,users,conv\n"control",1000,50\nb,1000,65\n,1000,70\n', 4),  # csv.reader path
    ],
    ids=["issue", "quoted"],
)
def test_csv_row_without_variant_is_rejected(tmp_path, text, row):
    column = text.split(",", 1)[0]
    assert_names_row(fails(write_csv(tmp_path, text)), row, column)
    assert_names_row(fails("-", input=text), row, column)


def test_fully_blank_rows_are_still_skipped_csv(tmp_path):
    clean = ok(write_csv(tmp_path, CLEAN_CSV, "clean.csv"))
    plain = "arm,users,conv\n,,\ncontrol,1000,50\n , ,\nb,1000,65\n,,\n\n"
    quoted = 'arm,users,conv\n\n"control",1000,50\n,,\nb,1000,65\n\n,,\n'
    assert ok(write_csv(tmp_path, plain, "plain.csv")) == clean
    assert ok(write_csv(tmp_path, quoted, "quoted.csv")) == clean


# --------------------------------------------------------------------------------------------
# --columns


MAP = "variant=arm,visitors=users,conversions=conv"


@pytest.mark.parametrize(
    ("text", "row"),
    [
        ("experiment,arm,users,conv\ne1,control,1000,50\ne1,b,1000,65\ne1,,1000,70\n", 4),
    ],
    ids=["plain"],
)
def test_columns_csv_row_without_variant_is_rejected(tmp_path, text, row):
    assert_names_row(fails(write_csv(tmp_path, text), "--columns", MAP), row)
    assert_names_row(fails("-", "--columns", MAP, input=text), row)


def test_in_memory_none_variant_is_an_empty_name_not_none():
    """Rows built in Python skip an unnamed row as CSV text did, rather than naming it "None"."""
    rows = [
        {"arm": "control", "users": 1000, "conv": 50},
        {"arm": "b", "users": 1000, "conv": 65},
        {"arm": None, "users": 1000, "conv": 70},
    ]
    assert [v["name"] for v in build_payload_from_rows(rows)["variants"]] == ["control", "b"]


# --------------------------------------------------------------------------------------------
# NULL-like variant cells (issue #601)


def assert_names_null_row(output: str, row: int, text: str, column: str = "arm") -> None:
    expected = f"Row {row} has the variant {text!r} (column '{column}'), a missing assignment"
    assert expected in output, output


@pytest.mark.parametrize("text", ["NULL", "None", "nan", " null "])
def test_null_like_variant_is_rejected_csv(tmp_path, text):
    csv = f"arm,users,conv\ncontrol,1000,50\nb,1000,65\n{text},1000,70\n{text},10,1\n"
    for args in [(write_csv(tmp_path, csv),), ("-",), ("--columns", MAP, "-")]:
        out = fails(*args, input=csv)
        assert_names_null_row(out, 4, text.strip())
        assert "(1 more row like it)" in out


def test_null_like_variant_is_rejected_quoted_csv_and_xlsx(tmp_path):
    quoted = 'arm,users,conv\n"control",1000,50\nb,1000,65\nNULL,1000,70\n'
    assert_names_null_row(fails(write_csv(tmp_path, quoted)), 4, "NULL")
    rows = [*ISSUE_ROWS[:3], ["None", 1000, 70]]
    assert_names_null_row(fails(write_xlsx(tmp_path, rows)), 4, "None")


def test_issue_601_row_level_null_variant_is_rejected(tmp_path):
    lines = ["user_id,variant,converted"]
    lines += [f"u{i},{'control' if i % 2 else 'treatment'},{i % 7 == 0:d}" for i in range(40)]
    lines += [f"x{i},NULL,0" for i in range(3)]
    path = write_csv(tmp_path, "\n".join(lines) + "\n")
    columns = "unit=user_id,variant=variant,outcome=converted"
    out = fails(path, "--method", "fixed", "--columns", columns, "--recommend")
    assert_names_null_row(out, 42, "NULL", "variant")
    assert "(2 more rows like it)" in out


@pytest.mark.parametrize(
    ("csv", "args"),
    [
        (
            "arm,users,conv,region\ncontrol,1000,50,eu\nb,1000,65,eu\n"
            "control,1000,50,us\nb,1000,65,us\nnan,10,1,us\n",
            (),
        ),
        (
            "arm,converted,region\n"
            + "control,0,eu\nb,1,eu\ncontrol,1,us\nb,0,us\n" * 2
            + "nan,1,us\n",
            (),
        ),
        (
            "arm,num,den,region\n"
            + "control,1,2,eu\nb,2,3,eu\ncontrol,1,2,us\nb,2,3,us\n" * 2
            + "nan,1,2,us\n",
            ("--primary-metric", "ratio"),
        ),
    ],
    ids=["aggregated", "row-level", "ratio"],
)
def test_null_like_variant_is_rejected_with_strata(tmp_path, csv, args):
    out = fails(write_csv(tmp_path, csv), "--stratum-column", "region", *args)
    assert_names_null_row(out, csv.count("\n"), "nan")


def test_null_like_text_inside_a_name_is_a_real_variant(tmp_path):
    csv = "arm,users,conv\ncontrol,1000,50\nnull_hypothesis,1000,65\nNone of the above,1000,60\n"
    out = json.loads(ok(write_csv(tmp_path, csv)))
    assert [c["treatment"] for c in out["comparisons"]] == ["null_hypothesis", "None of the above"]
