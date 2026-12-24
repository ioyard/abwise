"""A positional read that trips over a named header leads with the --columns fix (issue #316).

Without --columns, columns are read by position, so a warehouse export such as
``user_id,variant,converted`` reads ``variant`` as a count. The error should say so and
suggest a mapping that works, not blame the ``variant`` column for holding names.
"""

from __future__ import annotations

import shlex

import pytest
from click.testing import Result
from conftest import EXAMPLES, invoke_fails, run_cli

LEAD = "Columns without --columns are read by position"


def analyze(path: str, *extra: str) -> Result:
    return run_cli("analyze", path, "--method", "fixed", *extra)


def suggested_columns(output: str) -> str:
    line = next(line for line in output.splitlines() if line.strip().startswith("--columns "))
    return shlex.split(line)[1]


def test_named_header_suggests_a_mapping_that_runs(tmp_path):
    text = "User ID,Variant,Converted\nu1,control,0\nu2,treatment,1\nu3,control,1\nu4,treatment,0\n"
    want = "unit=User ID,variant=Variant,outcome=Converted"
    path = tmp_path / "export.csv"
    path.write_text(text)

    failed = invoke_fails(analyze(str(path)), 1)
    message = failed.output.split("Error: ", 1)[1]
    assert message.split(": ", 1)[1].startswith(LEAD), failed.output
    assert "must be numeric" not in failed.output
    assert suggested_columns(failed.output) == want

    fixed = analyze(str(path), "--columns", want)
    assert fixed.exit_code == 0, fixed.output


WAREHOUSE_MAPPING = (
    "variant=variant_name,visitors=exposed_users,conversions=converters,"
    "revenue_sum=revenue_sum,revenue_sum_squares=revenue_sum_squares,is_control=is_control"
)


def test_wide_aggregated_export_leads_with_the_aggregated_mapping():
    path = str(EXAMPLES / "warehouse_export.csv")
    failed = invoke_fails(analyze(path), 1)
    message = failed.output.split("Error: ", 1)[1]
    assert message.split(": ", 1)[1].startswith(LEAD), failed.output
    assert "Delete the column" not in failed.output
    assert "combine rows" not in failed.output
    assert suggested_columns(failed.output) == WAREHOUSE_MAPPING
    assert analyze(path, "--columns", WAREHOUSE_MAPPING).exit_code == 0


ROW_HEADER = "user_id,variant,revenue,device,purchased"
ROW_EXPORT = (
    f"{ROW_HEADER}\n1,control,0,ios,0\n2,treatment,9,ios,1\n3,control,8,ios,1\n4,treatment,0,ios,0\n"
    "5,control,0,web,0\n6,treatment,7,web,1\n7,control,6,web,1\n8,treatment,0,web,0\n"
)
AS_VISITORS = "variant=variant,visitors=user_id,conversions=purchased"
ROW_MAPPING = "unit=user_id,variant=variant,outcome=purchased"


@pytest.mark.parametrize(
    ("mapping", "want"),
    [
        (f"{AS_VISITORS},is_control=variant", ROW_MAPPING),
        (f"{AS_VISITORS},unit=user_id", ROW_MAPPING),
        (AS_VISITORS, ROW_MAPPING),
        (f"{AS_VISITORS},stratum=device", f"{ROW_MAPPING},stratum=device"),
    ],
)
def test_failed_aggregated_mapping_of_a_row_export_suggests_one_that_runs(mapping, want):
    failed = run_cli("analyze", "-", "--method", "fixed", "--columns", mapping, stdin=ROW_EXPORT)
    assert failed.exit_code != 0
    assert suggested_columns(failed.output) == want
    fixed = run_cli("analyze", "-", "--method", "fixed", "--columns", want, stdin=ROW_EXPORT)
    assert fixed.exit_code == 0, fixed.output


@pytest.mark.parametrize(
    ("metric", "outcome"),
    [((), "revenue"), (("arpu",), "revenue"), (("conversion_rate",), "purchased")],
)
def test_suggested_outcome_matches_the_requested_metric(metric, outcome):
    mapping = f"{AS_VISITORS},revenue_sum=revenue,revenue_sum_squares=device"
    args = ["--columns", mapping, *(f"--primary-metric={m}" for m in metric)]
    failed = run_cli("analyze", "-", "--method", "fixed", *args, stdin=ROW_EXPORT)
    want = f"unit=user_id,variant=variant,outcome={outcome}"
    assert suggested_columns(failed.output) == want


@pytest.mark.parametrize(
    ("id_header", "args"),
    [
        ("exposures", [AS_VISITORS.replace("user_id", "exposures")]),
        ("user_id", [f"{ROW_MAPPING},stratum=device,covariate=revenue"]),
        ("user_id", ["variant=variant,outcome=purchased", "--stratum-column", "country"]),
        ("user_id", [AS_VISITORS, "--primary-metric", "arpu"]),
    ],
)
def test_failed_mapping_without_a_better_one_gets_no_suggestion(id_header, args):
    text = ROW_EXPORT.replace("user_id", id_header)
    failed = run_cli("analyze", "-", "--method", "fixed", "--columns", *args, stdin=text)
    assert failed.exit_code != 0
    assert "\n  --columns " not in failed.output


def test_is_control_on_the_variant_column_says_how_the_control_is_chosen():
    mapping = f"{ROW_MAPPING},is_control=variant"
    failed = run_cli("analyze", "-", "--method", "fixed", "--columns", mapping, stdin=ROW_EXPORT)
    assert failed.exit_code == 2
    assert "the arm named 'control'" in failed.output
    assert "true/false column" in failed.output
