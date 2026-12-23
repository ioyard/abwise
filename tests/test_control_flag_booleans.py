"""Postgres/Redshift ``t``/``f`` booleans and bad control-flag values (issue #598).

``psql \\copy`` and Redshift ``UNLOAD`` write booleans as ``t``/``f``. They are read like
``y``/``n``. A column headed like the control flag that holds anything else is named with
its values, instead of the table being read under another positional layout.
"""

from __future__ import annotations

import pytest
from click.testing import Result
from conftest import invoke_fails, invoke_ok, run_cli


def analyze(text: str, *extra: str) -> Result:
    return run_cli("analyze", "-", "--method", "fixed", *extra, stdin=text)


def test_aggregated_t_f_flag_picks_the_control():
    out = invoke_ok(
        "analyze",
        "-",
        "--method",
        "fixed",
        stdin="variant,visitors,conversions,is_control\na,24000,960,f\nb,24150,1062,T\n",
    )
    assert out["control_variant"] == "b"


def test_aggregated_1_0_flag_from_sql_picks_the_control():
    out = invoke_ok(
        "analyze",
        "-",
        "--method",
        "bayesian",
        stdin=(
            "name,visitors,conversions,revenue_sum,revenue_sum_squares,is_control\n"
            "treatment,5,3,115.0,4625.0,0\nbaseline,5,3,70.0,2100.0,1\n"
        ),
    )
    assert out["control_variant"] == "baseline"


def test_row_level_t_f_flag_picks_the_control():
    out = invoke_ok(
        "analyze",
        "-",
        "--method",
        "fixed",
        stdin="variant,converted,is_control\na,0,f\na,1,f\nb,1,t\nb,0,t\n",
    )
    assert out["control_variant"] == "b"


def test_mapped_t_f_flag_picks_the_control():
    out = invoke_ok(
        "analyze",
        "-",
        "--method",
        "fixed",
        "--columns",
        "variant=variant,outcome=converted,is_control=ctl",
        stdin="variant,converted,ctl\na,0,f\na,1,f\nb,1,t\nb,0,t\n",
    )
    assert out["control_variant"] == "b"


def test_t_f_outcome_reads_as_0_1():
    rows = [("control", 0), ("control", 1), ("control", 0), ("treatment", 1), ("treatment", 1)]
    as_words = "".join(f"{v},{'tf'[1 - y]}\n" for v, y in rows)
    as_digits = "".join(f"{v},{y}\n" for v, y in rows)
    words = invoke_ok("analyze", "-", "--method", "fixed", stdin="variant,converted\n" + as_words)
    digits = invoke_ok("analyze", "-", "--method", "fixed", stdin="variant,converted\n" + as_digits)
    assert words["comparisons"] == digits["comparisons"]


@pytest.mark.parametrize(
    "text",
    [
        "variant,visitors,conversions,is_control\ncontrol,24000,960,true\ntreatment,24150,1062,NULL\n",
        "variant,converted,is_control\ncontrol,0,true\ncontrol,1,true\ntreatment,1,NULL\ntreatment,0,NULL\n",
    ],
    ids=["aggregated", "row-level"],
)
def test_null_control_flag_is_named(text):
    result = invoke_fails(
        analyze(text), 1, "Column 'is_control' holds 'NULL'", "true/false, yes/no or 1/0"
    )
    assert "ARPU" not in result.output
    assert "Delete the column" not in result.output
