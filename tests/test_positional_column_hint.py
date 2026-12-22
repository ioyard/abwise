"""A positional read that trips over a named header leads with the --columns fix (issue #316).

Without --columns, columns are read by position, so a warehouse export such as
``user_id,variant,converted`` reads ``variant`` as a count. The error should say so and
suggest a mapping that works, not blame the ``variant`` column for holding names.
"""

from __future__ import annotations

import shlex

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
