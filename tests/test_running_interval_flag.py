"""``running_interval_inconsistent``: a running interval that is empty or excludes the estimate.

Each user's revenue grows by 1.0 a week in control and 1.1 in treatment, and every look counts
revenue to date, so the absolute lift grows from look to look (issue #625).
"""

from __future__ import annotations

from pathlib import Path

import pytest
from conftest import invoke_ok
from test_schema import validate_json_schema

from abwise.schemas import get_schema

FLAG = "running_interval_inconsistent"
METHODS = {
    "sequential": ("sequential_state", ()),
    "group-sequential": ("group_sequential", ("--max-n-total", "100000", "--spending", "pocock")),
}


def write_look(path: Path, week: int, weeks_of_revenue: int) -> Path:
    n = 10_000 * week
    rows = ["variant,visitors,revenue_sum,revenue_sum_squares"]
    for name, weekly in (("control", 1.0), ("treatment", 1.1)):
        mean = weekly * weeks_of_revenue
        square = 16.0 * mean + mean * mean
        rows.append(f"{name},{n},{n * mean},{n * square}")
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("growing", [True, False])
def test_flags_a_running_interval_that_a_growing_metric_breaks(
    tmp_path: Path, method: str, growing: bool
) -> None:
    key, options = METHODS[method]
    report = tmp_path / "report.md"
    fired, reasons = [], []
    for week in range(1, 6):
        look = write_look(tmp_path / f"{week}.csv", week, week if growing else 1)
        args = ["--method", method, *options, "--experiment-name", "exp"]
        out = invoke_ok(
            "analyze",
            look,
            "--no-config",
            *args,
            "--state",
            tmp_path / "s.json",
            "--report",
            report,
        )
        comp = out["comparisons"][0]
        running = out["analysis_settings"][key]["running_intervals"]["treatment"]
        empty = running["ci_low"] is None
        excluded = not empty and not (
            running["ci_low"] <= comp["absolute_lift"] <= running["ci_high"]
        )
        assert (FLAG in out["risk_flags"]) == (empty or excluded)
        text = report.read_text(encoding="utf-8")
        assert (FLAG in text) == (empty or excluded)
        if FLAG in text:
            assert "interval across looks:" not in text.split("- **Evidence**")[0]
        assert (running["null_reason"] is not None) == empty
        assert validate_json_schema(out, get_schema("analyze-output")) == []
        fired.append(FLAG in out["risk_flags"])
        reasons.append(running["null_reason"])
    if growing:
        assert fired == [False, False, True, True, True]
        assert reasons[-1] == "the looks' intervals do not overlap"
    else:
        assert fired == [False] * 5
