from __future__ import annotations

import pytest
from conftest import invoke_ok

FIVE_COLUMNS = (
    "name,visitors,conversions,revenue_sum,revenue_sum_squares\n"
    "control,10000,400,52000,2100000\n"
    "treatment,10000,450,56000,2300000\n"
)
THREE_COLUMNS = "name,visitors,conversions\ncontrol,10000,400\ntreatment,10000,450\n"
ROW_LEVEL_REVENUE = "variant,revenue\ncontrol,0\ncontrol,12.5\ntreatment,3\ntreatment,0\n"


def _analyze(text: str, *args: str) -> dict:
    return invoke_ok("analyze", "-", "--no-config", "--method", "fixed", *args, stdin=text)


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
