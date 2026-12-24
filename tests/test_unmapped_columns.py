"""`unmapped_columns` and `not_checked`: what an empty `risk_flags` does not cover."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from conftest import EXAMPLES, conversion_payload, invoke_ok
from test_columns_mapping import write_xlsx
from test_schema import validate_json_schema

from abwise.schemas import get_schema

ROWS = "user_id,variant,device,prior,purchased\n" + "".join(
    f"{i},{'control' if i % 2 else 'treatment'},{'ios' if i % 4 < 2 else 'web'},{i % 7},{i % 3 == 0:d}\n"
    for i in range(400)
)
MAP = "variant=variant,outcome=purchased"
UNIT = ["duplicate_units", "cross_arm_units"]
STRATUM = ["stratum_srm_detected"]
COVARIATE = ["covariate_imbalance"]
BLANKS = ["blank_outcome_imbalance"]
COLLAPSE = ["one_arm_outcome_collapse"]
ANALYZE = ("analyze", "--method", "fixed")


def _source(tmp_path: Path, kind: str) -> tuple[str, str | None]:
    if kind == "stdin":
        return "-", ROWS
    if kind == "xlsx":
        return str(write_xlsx(tmp_path, "rows.xlsx", ROWS)), None
    path = tmp_path / "rows.csv"
    path.write_text(ROWS.replace("device", '"device"') if kind == "quoted" else ROWS)
    return str(path), None


@pytest.mark.parametrize("kind", ["plain", "quoted", "xlsx", "stdin"])
def test_unread_columns_are_named_in_every_output(tmp_path, kind):
    path, stdin = _source(tmp_path, kind)
    args = (*ANALYZE, path, "--no-config", "--columns", MAP + ",unit=user_id")
    report = tmp_path / "report.md"
    out = invoke_ok(*args, "--report", report, stdin=stdin)
    validation = invoke_ok(*args, "--validate-only", stdin=stdin)

    for result, schema in ((out, "analyze-output"), (validation, "validate-output")):
        validate_json_schema(result, get_schema(schema))
        assert result["risk_flags"] == []
        assert result["unmapped_columns"] == ["device", "prior"]
        assert result["unmapped_column_count"] == 2
        assert result["not_checked"] == STRATUM + COVARIATE + COLLAPSE
    text = report.read_text()
    assert "no risk flags; 2 columns not read" in text
    assert "- Columns not read: `device`, `prior`" in text
    assert (
        "- Not checked, or only in part, for lack of input: `stratum_srm_detected`, `covariate_imbalance`, "
        "`one_arm_outcome_collapse`"
    ) in text


@pytest.mark.parametrize(
    ("config", "flags", "unmapped", "not_checked"),
    [
        ("", ["--stratum-column", "device"], ["user_id", "prior"], UNIT + COVARIATE + COLLAPSE),
        ("", ["--covariate-column", "prior"], ["user_id", "device"], UNIT + STRATUM + COLLAPSE),
        ('covariate_column = "prior"', [], ["user_id", "device"], UNIT + STRATUM + COLLAPSE),
    ],
)
def test_a_column_read_through_any_role_is_not_listed(
    tmp_path, config, flags, unmapped, not_checked
):
    (tmp_path / "pyproject.toml").write_text(f'[tool.abwise]\ncolumns = "{MAP}"\n{config}\n')
    path, _ = _source(tmp_path, "plain")
    out = invoke_ok(*ANALYZE, path, *flags, cwd=tmp_path)
    assert out["unmapped_columns"] == unmapped
    assert out["not_checked"] == not_checked


def test_wide_exports_list_the_first_20_names_and_count_all():
    extra = [f"c{i}" for i in range(50)]
    header = ",".join(["arm", "n", "x", *extra])
    rows = "".join(
        f"{arm},1000,{x}" + ",0" * 50 + "\n" for arm, x in (("control", 100), ("b", 120))
    )
    out = invoke_ok(
        *ANALYZE,
        "-",
        "--no-config",
        "--columns",
        "variant=arm,visitors=n,conversions=x",
        stdin=f"{header}\n{rows}",
    )
    assert out["unmapped_columns"] == extra[:20]
    assert out["unmapped_column_count"] == 50
    assert out["not_checked"] == UNIT + STRATUM + COVARIATE + BLANKS + COLLAPSE


def test_positional_input_reads_every_column_and_json_has_none():
    out = invoke_ok(*ANALYZE, EXAMPLES / "checkout_test.csv", "--no-config")
    assert (out["unmapped_columns"], out["unmapped_column_count"]) == ([], 0)
    out = invoke_ok(*ANALYZE, "-", "--no-config", stdin=json.dumps(conversion_payload()))
    assert (out["unmapped_columns"], out["unmapped_column_count"]) == (None, None)
