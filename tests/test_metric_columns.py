"""#486: guardrails and secondary metrics read from extra columns of a row-level table."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from conftest import invoke_fails, invoke_ok, run_cli
from scipy.stats import ttest_ind
from test_columns_mapping import write_xlsx
from test_schema import validate_json_schema

from abwise.schemas import get_schema

MAP = "variant=arm,outcome=converted,unit=user_id"
HEADER = ["user_id", "arm", "converted", "revenue", "sessions", "page_load_ms", "crashed"]
ARMS = ("control", "b", "c")
CONVERSION, ARPU, RATIO, P95 = (
    {"name": "crash_rate", "metric": "conversion_rate", "column": "crashed"},
    {"name": "revenue_per_user", "metric": "arpu", "column": "revenue"},
    {
        "name": "revenue_per_session",
        "metric": "ratio",
        "numerator_column": "revenue",
        "denominator_column": "sessions",
    },
    {"name": "p95_page_load_ms", "metric": "quantile", "quantile": 0.95, "column": "page_load_ms"},
)
MARGIN = {"direction": "decrease", "max_relative_change": 0.05}


def _rows(n: int = 900, blank_load: dict[str, float] | None = None) -> list[dict[str, str]]:
    """Users in three arms, with amounts in quarters so that their sums are exact in any order."""
    rng = np.random.default_rng(486)
    rows = []
    for i in range(n):
        arm = ARMS[i % 3]
        converted = rng.random() < 0.2
        blank = rng.random() < (blank_load or {}).get(arm, 0.0)
        rows.append(
            {
                "user_id": f"u{i}",
                "arm": arm,
                "converted": str(int(converted)),
                "revenue": str(round(4 * rng.gamma(2, 20) * converted) / 4),
                "sessions": str(1 + rng.poisson(2)),
                "page_load_ms": "" if blank else str(round(4 * rng.lognormal(6, 0.5)) / 4),
                "crashed": str(int(rng.random() < 0.05)),
            }
        )
    return rows


def _csv(rows: list[dict[str, str]]) -> str:
    out = io.StringIO()
    writer = csv.DictWriter(out, HEADER, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def _as_json(entry: dict[str, Any], rows: list[dict[str, str]]) -> dict[str, Any]:
    """The JSON form of ``entry``, aggregated here by hand rather than by abwise."""
    fields = [f for f in ("column", "numerator_column", "denominator_column") if f in entry]
    variants = []
    for arm in ARMS:
        kept = [
            [float(row[entry[f]]) for f in fields]
            for row in rows
            if row["arm"] == arm and all(row[entry[f]] for f in fields)
        ]
        x = np.array(kept)
        y = x[:, 0]
        totals: dict[str, Any] = {
            "conversion_rate": lambda y=y: {"conversions": int(y.sum())},
            "arpu": lambda y=y: {
                "revenue_sum": float(np.sum(y)),
                "revenue_sum_squares": float(np.sum(y * y)),
            },
            "quantile": lambda y=y: {"values": y.tolist()},
            "ratio": lambda y=y, d=x[:, -1]: {
                "numerator_sum": float(np.sum(y)),
                "numerator_sum_squares": float(y @ y),
                "denominator_sum": float(np.sum(d)),
                "denominator_sum_squares": float(d @ d),
                "numerator_denominator_sum": float(y @ d),
            },
        }[entry["metric"]]()
        variants.append({"name": arm, "visitors": len(kept), **totals})
    return {**{k: v for k, v in entry.items() if k not in fields}, "variants": variants}


def _write(path: Path, data: Any) -> Path:
    path.write_text(json.dumps(data))
    return path


def _metrics(tmp_path: Path, **lists: list[dict[str, Any]]) -> Path:
    return _write(tmp_path / "metrics.json", lists)


def _analyze(text: str, *args: object, method: str = "fixed") -> dict[str, Any]:
    out = invoke_ok(
        "analyze", "-", "--no-config", "--method", method, "--columns", MAP, *args, stdin=text
    )
    assert validate_json_schema(out, get_schema("analyze-output")) == []
    return out


def _assert_same(got: Any, want: Any) -> None:
    """Equal in every field, with floats within rounding of each other."""
    if isinstance(want, dict):
        assert got.keys() == want.keys()
        for key in want:
            _assert_same(got[key], want[key])
    elif isinstance(want, list):
        assert len(got) == len(want)
        for g, w in zip(got, want, strict=True):
            _assert_same(g, w)
    elif isinstance(want, float):
        assert got == pytest.approx(want, rel=1e-9, abs=1e-12)
    else:
        assert got == want


def _numbers(out: dict[str, Any]) -> dict[str, Any]:
    keys = ("comparisons", "guardrails", "secondary_metrics", "recommendation", "risk_flags")
    return {**{k: out[k] for k in keys}, "input_hash": out["analysis_settings"]["input_hash"]}


@pytest.mark.parametrize("method", ["fixed", "sequential", "bayesian"])
def test_columns_give_the_results_and_hash_of_the_same_metrics_as_json(tmp_path, method):
    quantile = [P95] if method == "fixed" else []
    lists = {
        "guardrails": [{**entry, **MARGIN} for entry in [CONVERSION, *quantile]],
        "secondary_metrics": [ARPU, RATIO, *quantile],
    }
    rows = _rows()
    from_columns = _analyze(
        _csv(rows), "--metrics", _metrics(tmp_path, **lists), "--recommend", method=method
    )
    as_json = {key: [_as_json(e, rows) for e in entries] for key, entries in lists.items()}
    from_json = _analyze(
        _csv(rows),
        "--metrics",
        _write(tmp_path / "json.json", as_json),
        "--recommend",
        method=method,
    )
    assert len(from_columns["guardrails"]) == 2 * len(lists["guardrails"])
    assert len(from_columns["secondary_metrics"]) == len(lists["secondary_metrics"])
    _assert_same(_numbers(from_columns), _numbers(from_json))


@pytest.mark.parametrize("offset", [0.0, 1.7e9])
def test_exact_row_moments_survive_a_constant_or_far_from_zero_column(tmp_path, offset):
    rows = _rows(300)
    for i, row in enumerate(rows):
        row["revenue"] = str(offset + i % 7) if offset else "5.1"
    out = _analyze(_csv(rows), "--metrics", _metrics(tmp_path, secondary_metrics=[ARPU, RATIO]))
    comp = out["secondary_metrics"][0]["comparisons"][0]
    control, treatment = (
        np.array([float(r["revenue"]) - offset for r in rows if r["arm"] == arm])
        for arm in ("control", "b")
    )
    want = ttest_ind(treatment, control, equal_var=False).pvalue if offset else 1.0
    assert comp["raw_p_value"] == pytest.approx(want, rel=1e-6)


def test_blank_cells_are_skipped_for_their_own_metric_only(tmp_path):
    rows = _rows(blank_load=dict.fromkeys(ARMS, 0.1))
    entry = {**P95, **MARGIN}
    out = _analyze(_csv(rows), "--metrics", _metrics(tmp_path, guardrails=[entry]))
    want = _analyze(_csv(rows), "--metrics", _metrics(tmp_path, guardrails=[_as_json(entry, rows)]))
    blanks = {arm: sum(r["arm"] == arm and not r["page_load_ms"] for r in rows) for arm in ARMS}
    [read] = out["analysis_settings"]["input_interpretation"]["metric_columns"]
    assert read["blank_outcomes"] == blanks
    assert read["blank_outcome_check"]["passed"] is True
    assert out["srm"]["observed"] == [300, 300, 300]
    assert out["risk_flags"] == want["risk_flags"] == []
    assert all(g.pop("diagnostics") == ["blank_outcomes"] for g in out["guardrails"])
    assert all(g.pop("diagnostics") == [] for g in want["guardrails"])
    assert _numbers(out) == _numbers(want)


def test_unbalanced_blanks_gate_on_a_guardrail_but_not_on_a_secondary_metric(tmp_path):
    text = _csv(_rows(blank_load={"b": 0.3}))
    as_guardrail = _metrics(tmp_path, guardrails=[{**P95, **MARGIN}])
    report = tmp_path / "report.md"
    out = _analyze(text, "--metrics", as_guardrail, "--recommend", "--report", report)
    assert out["risk_flags"] == ["blank_outcome_imbalance"]
    assert out["recommendation"]["action"] == "investigate_data_quality"
    assert "p95_page_load_ms" in out["recommendation"]["rationale"]
    assert "Blank cells of guardrail `p95_page_load_ms` balance: failed" in report.read_text()
    aa = _analyze(text, "--metrics", as_guardrail, "--aa")
    assert aa["aa_check"]["passed"] is False
    assert "p95_page_load_ms" in aa["aa_check"]["reason"]

    out = _analyze(text, "--metrics", _metrics(tmp_path, secondary_metrics=[P95]), "--recommend")
    assert "blank_outcome_imbalance" not in out["risk_flags"]
    assert out["recommendation"]["action"] != "investigate_data_quality"
    [secondary] = out["secondary_metrics"]
    assert secondary["diagnostics"] == ["blank_outcomes", "blank_outcome_imbalance"]


def test_same_named_metrics_keep_their_own_blank_diagnostics(tmp_path):
    text = _csv(_rows(blank_load={"b": 0.3}))
    same_name = [{**ARPU, "name": "x"}, {**ARPU, "name": "x", "column": "page_load_ms"}]
    entries = [{**entry, **MARGIN} for entry in same_name]
    out = _analyze(
        text, "--metrics", _metrics(tmp_path, guardrails=entries, secondary_metrics=same_name)
    )
    blank = {"blank_outcomes", "blank_outcome_imbalance"}
    found = [blank & set(m["diagnostics"]) for m in out["secondary_metrics"]]
    assert found == [set(), blank]
    found = [blank & set(g["diagnostics"]) for g in out["guardrails"]]
    assert found == [set(), set(), blank, blank]


def test_primary_adjustments_leave_the_other_metrics_alone(tmp_path):
    text = _csv(_rows())
    metrics = _metrics(tmp_path, secondary_metrics=[ARPU])
    columns = "variant=arm,outcome=revenue"
    args = ("analyze", "-", "--no-config", "--method", "fixed", "--metrics", metrics)
    plain = invoke_ok(*args, "--columns", columns, stdin=text)
    for flags in (
        ["--columns", columns, "--winsorize", "0.9"],
        ["--columns", f"{columns},covariate=sessions"],
        ["--columns", f"{columns},stratum=crashed"],
    ):
        adjusted = invoke_ok(*args, *flags, stdin=text)
        parts = ("comparisons", "stratified")
        assert [adjusted[k] for k in parts] != [plain[k] for k in parts]
        assert adjusted["secondary_metrics"] == plain["secondary_metrics"]


@pytest.mark.parametrize("suffix", ["csv", "quoted.csv", "xlsx"])
def test_config_entries_read_every_table_format(tmp_path, suffix):
    text = _csv(_rows(300))
    if suffix == "xlsx":
        path = write_xlsx(tmp_path, "rows.xlsx", text)
    else:
        path = tmp_path / f"rows.{suffix}"
        path.write_text(text.replace("arm", '"arm"', 1) if "quoted" in suffix else text)
    (tmp_path / "pyproject.toml").write_text(
        f'[tool.abwise]\nmethod = "fixed"\ncolumns = "{MAP}"\n'
        '[[tool.abwise.secondary_metrics]]\nname = "revenue_per_user"\nmetric = "arpu"\n'
        'column = "revenue"\nsequential_tau = 1.0\n'
        '[[tool.abwise.guardrails]]\nname = "p95_page_load_ms"\nmetric = "quantile"\n'
        'quantile = 0.95\ncolumn = "page_load_ms"\nmax_relative_change = 0.05\n'
    )
    out = invoke_ok("analyze", path, cwd=tmp_path)
    lists = {"guardrails": [{**P95, **MARGIN}], "secondary_metrics": [ARPU]}
    want = _analyze(text, "--metrics", _metrics(tmp_path, **lists), "--experiment-name", path.stem)
    assert _numbers(out) == _numbers(want)

    replaced = invoke_ok(
        "analyze", path, "--metrics", _metrics(tmp_path, guardrails=[]), cwd=tmp_path
    )
    assert replaced["guardrails"] == []
    assert replaced["secondary_metrics"] == out["secondary_metrics"]


def test_is_control_column_sets_the_control_of_every_metric(tmp_path):
    rows = _rows(300)
    text = _csv(rows).replace("user_id,", "is_ref,", 1)
    for row in rows:
        text = text.replace(f"{row['user_id']},", f"{int(row['arm'] == 'c')},", 1)
    out = invoke_ok(
        "analyze", "-", "--no-config", "--method", "fixed", "--columns",
        "variant=arm,outcome=converted,is_control=is_ref", "--metrics",
        _metrics(tmp_path, secondary_metrics=[ARPU]), stdin=text,
    )  # fmt: skip
    assert {c["control"] for c in out["secondary_metrics"][0]["comparisons"]} == {"c"}


def test_named_control_is_the_control_of_every_metric(tmp_path):
    rows = _rows()
    lists = {"guardrails": [{**CONVERSION, **MARGIN}], "secondary_metrics": [ARPU, RATIO, P95]}
    as_json = {key: [_as_json(e, rows) for e in entries] for key, entries in lists.items()}
    args = ("--control", "c", "--recommend", "--metrics")
    out = _analyze(_csv(rows), *args, _metrics(tmp_path, **lists))
    want = _analyze(_csv(rows), *args, _write(tmp_path / "json.json", as_json))
    assert out["control_variant"] == "c"
    comparisons = [g["comparison"] for g in out["guardrails"]]
    comparisons += [c for m in out["secondary_metrics"] for c in m["comparisons"]]
    assert {(c["control"], c["treatment"]) for c in comparisons} == {("c", "control"), ("c", "b")}
    _assert_same(_numbers(out), _numbers(want))


def test_aa_resampling_runs_beside_metric_columns(tmp_path):
    text = _csv(_rows(300))
    args = ("--aa", "--aa-resamples", "100")
    metrics = _metrics(tmp_path, guardrails=[{**CONVERSION, **MARGIN}])
    out = _analyze(text, "--metrics", metrics, *args)
    assert out["aa_check"]["resampling"] == _analyze(text, *args)["aa_check"]["resampling"]


@pytest.mark.parametrize(
    ("entry", "needles"),
    [
        ({**ARPU, "variants": []}, ["'variants'"]),
        ({**ARPU, "metric": "revenue"}, ["'metric' must be one of"]),
        ({**ARPU, "metric": "ratio"}, ["'numerator_column' and 'denominator_column'"]),
        ({**RATIO, "column": "revenue"}, ["no other column"]),
        ({**RATIO, "denominator_column": "revenue"}, ["must differ"]),
        ({**ARPU, "column": " "}, ["column header"]),
        ({**ARPU, "colum": "revenue"}, ["unknown field", "colum"]),
        (
            {**P95, "column": "arm_name"},
            ["Error: secondary_metrics[0].column: Header(s) not found: 'arm_name'"],
        ),
    ],
)
def test_bad_entries_name_the_metric(tmp_path, entry, needles):
    result = run_cli(
        "analyze", "-", "--no-config", "--method", "fixed", "--columns", MAP, "--metrics",
        _metrics(tmp_path, secondary_metrics=[entry]), stdin=_csv(_rows(30)),
    )  # fmt: skip
    invoke_fails(result, 2 if entry.get("column") == "arm_name" else 1, *needles)


def test_only_a_wrong_columns_header_gets_the_mapping_hint(tmp_path):
    metrics = _metrics(tmp_path, secondary_metrics=[{**ARPU, "column": "nope"}])
    for variant, hinted in (("arm", False), ("nope_either", True)):
        result = run_cli(
            "analyze", "-", "--no-config", "--method", "fixed", "--columns",
            f"variant={variant},outcome=converted", "--metrics", metrics, stdin=_csv(_rows(30)),
        )  # fmt: skip
        invoke_fails(result, 2, "'nope' (secondary_metrics[0].column)")
        assert ("map them as" in result.output) is hinted


def test_unread_columns_leave_out_the_metric_columns(tmp_path):
    metrics = _metrics(tmp_path, guardrails=[{**P95, **MARGIN}], secondary_metrics=[RATIO])
    out = _analyze(_csv(_rows(300)), "--metrics", metrics)
    assert out["unmapped_columns"] == ["crashed"]
    assert out["unmapped_column_count"] == 1


def test_columns_that_do_not_fit_the_metric_name_it(tmp_path):
    rows = _rows(30)
    rows[3]["revenue"] = "n.v.t."
    for entry, code, needle in (
        ({**CONVERSION, "column": "page_load_ms"}, 2, "is not 0/1"),
        ({**ARPU, "column": "arm"}, 2, "mapped as variant="),
        (ARPU, 1, "n.v.t."),
    ):
        result = run_cli(
            "analyze", "-", "--no-config", "--method", "fixed", "--columns", MAP, "--metrics",
            _metrics(tmp_path, secondary_metrics=[entry]), stdin=_csv(rows),
        )  # fmt: skip
        invoke_fails(result, code, f"Secondary metric {entry['name']!r}", needle)


def test_only_row_level_input_mapped_by_header_takes_columns(tmp_path):
    metrics = _metrics(tmp_path, guardrails=[{**ARPU, **MARGIN}])
    aggregated = "arm,n,x,revenue\ncontrol,100,10,5\nb,100,12,6\n"
    payload = {
        "variants": [{"name": n, "visitors": 100, "conversions": 9} for n in ("control", "b")]
    }
    base = ("analyze", "-", "--method", "fixed")
    for text, extra in (
        (aggregated, ["--columns", "variant=arm,visitors=n,conversions=x"]),
        ("arm,converted\ncontrol,1\nb,0\n", []),
        (json.dumps(payload), []),
    ):
        result = run_cli(*base, "--no-config", *extra, "--metrics", metrics, stdin=text)
        invoke_fails(result, 2, "row-level")

    (tmp_path / "pyproject.toml").write_text(
        '[[tool.abwise.guardrails]]\nname = "rev"\nmetric = "arpu"\ncolumn = "revenue"\n'
    )
    result = run_cli(*base, stdin=json.dumps(payload), cwd=tmp_path)
    invoke_fails(result, 1, "guardrails[0] ('rev')", "row-level", "[tool.abwise]", "--no-config")


@pytest.mark.parametrize("data", [[], {}, {"guardrails": {}}, {"variants": []}])
def test_metrics_file_holds_the_two_lists_only(tmp_path, data):
    path = _write(tmp_path / "metrics.json", data)
    result = run_cli("analyze", "-", "--method", "fixed", "--metrics", path, stdin="a,b\n")
    invoke_fails(result, 1, "metrics.json", "'guardrails'")
