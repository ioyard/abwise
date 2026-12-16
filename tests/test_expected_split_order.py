"""Which arm each positional --expected-split weight belongs to (issue #648).

Row-level arms come in the order they first appear in the rows, so positional weights are read
control first, then the treatments in that order, as `duration` takes them. JSON `variants` and
aggregated rows keep the order they are written in. `srm.variants` names the arm behind each
count.
"""

import json
from contextlib import chdir
from pathlib import Path

import pytest
from click.testing import CliRunner
from test_schema import validate_json_schema

from abwise.cli import cli
from abwise.connectors import build_payload_from_rows
from abwise.schemas import get_schema


def _invoke(*args: str):
    return CliRunner().invoke(cli, ["analyze", *args, "--method", "fixed"])


def _analyze(*args: str) -> dict:
    result = _invoke(*args, "--no-config")
    assert result.exit_code == 0, result.output
    return json.loads(result.stdout)


def _write(path: Path, header: str, rows: list[str]) -> str:
    path.write_text(header + "\n" + "\n".join(rows) + "\n", encoding="utf-8")
    return str(path)


def _holdout_rows(tmp_path: Path) -> str:
    """A correct 5/95 holdout whose first row is a treatment row."""
    rows = ["treatment,0"] + ["control,0"] * 50 + ["treatment,1"] * 949
    return _write(tmp_path / "holdout_rows.csv", "variant,converted", rows)


def test_row_level_positional_split_reads_control_first(tmp_path):
    path = _holdout_rows(tmp_path)
    positional = _analyze(path, "--expected-split", "5,95")
    named = _analyze(path, "--expected-split", "control=5,treatment=95")
    assert positional["srm"] == named["srm"]
    assert positional["srm"]["passed"] is True
    assert positional["srm"]["variants"] == ["treatment", "control"]
    assert positional["srm"]["observed"] == [950, 50]
    assert positional["srm"]["expected_proportions"] == [0.95, 0.05]
    assert "srm_detected" not in positional["risk_flags"]
    assert validate_json_schema(positional, get_schema("analyze-output")) == []


def test_row_level_treatments_keep_first_appearance_order(tmp_path):
    rows = ["v2,0"] * 20 + ["control,0"] * 70 + ["v1,0"] * 10
    data = _analyze(
        _write(tmp_path / "three.csv", "variant,converted", rows), "--expected-split", "70,20,10"
    )
    assert data["srm"]["variants"] == ["v2", "control", "v1"]
    assert data["srm"]["expected_proportions"] == [0.2, 0.7, 0.1]
    assert data["srm"]["passed"] is True


def test_row_level_control_column_is_read_first(tmp_path):
    rows = ["A,0,false"] * 900 + ["B,0,true"] * 100
    path = _write(tmp_path / "flagged.csv", "variant,converted,is_control", rows)
    data = _analyze(path, "--expected-split", "10,90")
    assert data["control_variant"] == "B"
    assert data["srm"]["variants"] == ["A", "B"]
    assert data["srm"]["expected_proportions"] == [0.9, 0.1]
    assert data["srm"]["passed"] is True


def test_row_level_payload_is_unchanged_when_the_control_appears_first():
    """A file whose control appears first keeps its weights as written, and so its input_hash."""
    rows = [{"variant": "control", "converted": "0"}, {"variant": "treatment", "converted": "1"}]
    rows += rows
    payload = build_payload_from_rows(rows, {"expected_split": [5.0, 95.0]})
    assert payload["expected_split"] == [5.0, 95.0]
    flipped = build_payload_from_rows(rows[::-1], {"expected_split": [5.0, 95.0]})
    assert [v["name"] for v in flipped["variants"]] == ["treatment", "control"]
    assert flipped["expected_split"] == [95.0, 5.0]


def test_pyproject_positional_split_is_read_control_first(tmp_path):
    path = _holdout_rows(tmp_path)
    (tmp_path / "pyproject.toml").write_text("[tool.abwise]\nexpected_split = [5, 95]\n")
    with chdir(tmp_path):
        result = _invoke(path)
    assert result.exit_code == 0, result.output
    srm = json.loads(result.stdout)["srm"]
    assert srm["passed"] is True
    assert srm["expected_proportions"] == [0.95, 0.05]


@pytest.mark.parametrize(
    ("split", "message"),
    [
        ("5,95,10", "expected_split length (3) must match number of variants (2)"),
        ("5,-1", "must be a finite positive number"),
    ],
)
def test_split_errors_name_the_weights_as_written(tmp_path, split, message):
    path = _holdout_rows(tmp_path)
    (tmp_path / "pyproject.toml").write_text(f"[tool.abwise]\nexpected_split = [{split}]\n")
    with chdir(tmp_path):
        result = _invoke(path)
    assert result.exit_code == 1, result.output
    assert message in result.stderr
    if split == "5,-1":
        assert "expected_split[1]" in result.stderr


def test_stratum_srm_reads_the_same_order(tmp_path):
    rows = []
    for country in ("us", "de"):
        rows += [f"treatment,0,{country}"] + [f"control,0,{country}"] * 50
        rows += [f"treatment,1,{country}"] * 949
    path = _write(tmp_path / "strata.csv", "variant,converted,country", rows)
    data = _analyze(path, "--stratum-column", "country", "--expected-split", "5,95")
    assert "stratum_srm_detected" not in data["risk_flags"]
    for stratum in data["stratified"]["strata"]:
        assert stratum["srm"]["variants"] == ["treatment", "control"]
        assert stratum["srm"]["expected_proportions"] == [0.95, 0.05]
        assert stratum["srm"]["passed"] is True


def test_aa_resamples_size_the_arms_control_first(tmp_path):
    path = _holdout_rows(tmp_path)
    data = _analyze(path, "--aa", "--aa-resamples", "100", "--expected-split", "5,95")
    assert data["aa_check"]["resampling"]["arm_sizes"] == {"treatment": 950, "control": 50}


def test_aggregated_and_json_positional_splits_keep_written_order(tmp_path):
    """Their arm order is written in the file, so a positional split follows it as before."""
    csv = _write(
        tmp_path / "agg.csv",
        "variant,visitors,conversions",
        ["treatment,950,95", "control,50,5"],
    )
    variants = [
        {"name": "treatment", "visitors": 950, "conversions": 95, "is_control": False},
        {"name": "control", "visitors": 50, "conversions": 5, "is_control": True},
    ]
    json_path = tmp_path / "agg.json"
    json_path.write_text(json.dumps({"variants": variants}), encoding="utf-8")
    for path in (csv, str(json_path)):
        srm = _analyze(path, "--expected-split", "95,5")["srm"]
        assert srm["variants"] == ["treatment", "control"]
        assert srm["expected_proportions"] == [0.95, 0.05]
        assert srm["passed"] is True


def test_validate_only_srm_reads_control_first(tmp_path):
    result = CliRunner().invoke(
        cli,
        ["analyze", _holdout_rows(tmp_path), "--method", "fixed", "--no-config"]
        + ["--validate-only", "--expected-split", "5,95"],
    )
    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)
    assert data["srm"]["variants"] == ["treatment", "control"]
    assert data["srm"]["passed"] is True
    assert validate_json_schema(data, get_schema("validate-output")) == []


def test_srm_command_names_named_counts_only():
    runner = CliRunner()
    named = runner.invoke(cli, ["srm", "--visitors", "treatment=950,control=50"])
    unnamed = runner.invoke(cli, ["srm", "--visitors", "950,50"])
    for result in (named, unnamed):
        assert result.exit_code == 0, result.output
        assert validate_json_schema(json.loads(result.stdout), get_schema("srm-output")) == []
    assert json.loads(named.stdout)["variants"] == ["treatment", "control"]
    assert json.loads(unnamed.stdout)["variants"] is None
