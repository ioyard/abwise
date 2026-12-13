"""Without --primary-metric, the input's shape picks the metric, and the output says so."""

from __future__ import annotations

import json

import pytest
from click.testing import CliRunner

from abwise.cli import cli

FIVE_COLUMNS = (
    "name,visitors,conversions,revenue_sum,revenue_sum_squares\n"
    "control,10000,400,52000,2100000\n"
    "treatment,10000,450,56000,2300000\n"
)
THREE_COLUMNS = "name,visitors,conversions\ncontrol,10000,400\ntreatment,10000,450\n"
ROW_LEVEL_REVENUE = "variant,revenue\ncontrol,0\ncontrol,12.5\ntreatment,3\ntreatment,0\n"


def _analyze(text: str, *args: str) -> dict:
    res = CliRunner().invoke(
        cli, ["analyze", "-", "--no-config", "--method", "fixed", *args], input=text
    )
    assert res.exit_code == 0, res.output
    return json.loads(res.stdout)


@pytest.mark.parametrize(
    ("text", "metric"),
    [
        (FIVE_COLUMNS, "arpu"),
        (THREE_COLUMNS, "conversion_rate"),
        (ROW_LEVEL_REVENUE, "arpu"),
    ],
    ids=["five_columns", "three_columns", "row_level_revenue"],
)
def test_metric_chosen_from_the_input_is_marked_inferred(text, metric):
    settings = _analyze(text)["analysis_settings"]
    assert settings["primary_metric"] == metric
    assert settings["input_interpretation"]["primary_metric_source"] == "inferred"


def test_metric_passed_on_the_command_line_is_marked_requested():
    settings = _analyze(FIVE_COLUMNS, "--primary-metric", "conversion_rate")["analysis_settings"]
    assert settings["primary_metric"] == "conversion_rate"
    assert settings["input_interpretation"]["primary_metric_source"] == "requested"


def test_help_does_not_claim_a_fixed_conversion_rate_default():
    res = CliRunner().invoke(cli, ["analyze", "--help"], terminal_width=200)
    assert res.exit_code == 0
    help_text = " ".join(res.output.split())
    assert "[default: conversion_rate]" not in help_text
    assert "inferred from the input" in help_text


def test_ratio_metric_chosen_by_mapped_roles_is_marked_inferred():
    text = "arm,orders,sessions\ncontrol,1,2\ncontrol,0,1\ntreatment,2,3\ntreatment,1,2\n"
    settings = _analyze(text, "--columns", "variant=arm,numerator=orders,denominator=sessions")[
        "analysis_settings"
    ]
    assert settings["primary_metric"] == "ratio"
    assert settings["input_interpretation"]["primary_metric_source"] == "inferred"
