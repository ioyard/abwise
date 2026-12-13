"""Postgres/Redshift ``t``/``f`` booleans and bad control-flag values (issue #598).

``psql \\copy`` and Redshift ``UNLOAD`` write booleans as ``t``/``f``. They are read like
``y``/``n``. A column headed like the control flag that holds anything else is named with
its values, instead of the table being read under another positional layout.
"""

from __future__ import annotations

import json

import pytest
from click.testing import CliRunner

from abwise.cli import cli


def analyze(text: str, *extra: str):
    return CliRunner().invoke(cli, ["analyze", "-", "--method", "fixed", *extra], input=text)


@pytest.mark.parametrize(("yes", "no"), [("t", "f"), ("T", "F")])
def test_aggregated_t_f_flag_picks_the_control(yes, no):
    result = analyze(
        f"variant,visitors,conversions,is_control\na,24000,960,{no}\nb,24150,1062,{yes}\n"
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["control_variant"] == "b"


def test_row_level_t_f_flag_picks_the_control():
    result = analyze("variant,converted,is_control\na,0,f\na,1,f\nb,1,t\nb,0,t\n")
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["control_variant"] == "b"


def test_mapped_t_f_flag_picks_the_control():
    result = analyze(
        "variant,converted,ctl\na,0,f\na,1,f\nb,1,t\nb,0,t\n",
        "--columns",
        "variant=variant,outcome=converted,is_control=ctl",
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["control_variant"] == "b"


def test_t_f_outcome_reads_as_0_1():
    rows = [("control", 0), ("control", 1), ("control", 0), ("treatment", 1), ("treatment", 1)]
    as_words = "".join(f"{v},{'tf'[1 - y]}\n" for v, y in rows)
    as_digits = "".join(f"{v},{y}\n" for v, y in rows)
    words = analyze("variant,converted\n" + as_words)
    digits = analyze("variant,converted\n" + as_digits)
    assert words.exit_code == 0, words.output
    got = json.loads(words.stdout)["comparisons"]
    assert got == json.loads(digits.stdout)["comparisons"]


@pytest.mark.parametrize(
    "text",
    [
        "variant,visitors,conversions,is_control\ncontrol,24000,960,true\ntreatment,24150,1062,NULL\n",
        "variant,converted,is_control\ncontrol,0,true\ncontrol,1,true\ntreatment,1,NULL\ntreatment,0,NULL\n",
        "variant,visitors,conversions,revenue_sum,revenue_sum_squares,is_control\n"
        "control,100,10,50,400,true\ntreatment,100,12,60,500,NULL\n",
    ],
    ids=["aggregated", "row-level", "six-column"],
)
def test_null_control_flag_is_named(text):
    result = analyze(text)
    assert result.exit_code == 1, result.output
    assert "Column 'is_control' holds 'NULL'" in result.output
    assert "true/false, yes/no or 1/0" in result.output
    assert "ARPU" not in result.output
    assert "Delete the column" not in result.output


def test_several_bad_flag_values_are_listed():
    result = analyze(
        "variant,visitors,conversions,control_group\na,100,10,on\nb,100,12,off\nc,100,9,true\n"
    )
    assert result.exit_code == 1, result.output
    assert "Column 'control_group' holds 'on', 'off'" in result.output


def test_ratio_null_control_flag_is_named():
    result = analyze(
        "variant,num,den,is_control\ncontrol,1,2,true\ncontrol,2,3,true\n"
        "treatment,1,2,NULL\ntreatment,3,4,NULL\n",
        "--primary-metric",
        "ratio",
    )
    assert result.exit_code == 1, result.output
    assert "Column 'is_control' holds 'NULL'" in result.output
