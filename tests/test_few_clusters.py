"""``few_clusters`` on ratio analyses (#472): a diagnostic when an arm has fewer than 20
effective clusters, n_eff = (sum d)^2 / sum d^2 over its rows' denominators d.

Expected n_eff values are computed here from the rows, never from the abwise helper under test.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner
from test_schema import validate_json_schema

from abwise.cli import cli
from abwise.schemas import get_schema

ROOT = Path(__file__).resolve().parent.parent
COLUMNS = "variant=arm,numerator=converted,denominator=users,unit=account_id"


def _kish(sizes: Sequence[float]) -> float:
    d = np.asarray(sizes, dtype=float)
    return float(d.sum() ** 2 / (d @ d))


def _write_accounts(path: Path, control: list[int], treatment: list[int]) -> Path:
    """One row per account; about 12% of each account's users convert."""
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["account_id", "arm", "users", "converted"])
        for arm, sizes in (("control", control), ("treatment", treatment)):
            for i, size in enumerate(sizes):
                writer.writerow([f"{arm}_{i}", arm, size, (size * (12 + i % 5)) // 100])
    return path


def _analyze(*args: str) -> dict:
    result = CliRunner().invoke(cli, ["analyze", *args])
    assert result.exit_code == 0, result.output
    return json.loads(result.stdout)


SIX_PER_ARM = ([12, 40, 25, 60, 8, 33], [15, 52, 20, 71, 9, 30])


@pytest.mark.parametrize("method", ["fixed", "sequential", "bayesian", "group-sequential"])
def test_few_clusters_flags_a_ratio_with_few_clusters_per_arm(tmp_path: Path, method: str) -> None:
    path = _write_accounts(tmp_path / "accounts.csv", *SIX_PER_ARM)
    extra = (
        ["--state", str(tmp_path / "gs.json"), "--max-n-total", "40"]
        if method == "group-sequential"
        else []
    )
    out = _analyze(str(path), "--method", method, "--columns", COLUMNS, *extra)
    assert "few_clusters" in out["risk_flags"]
    denominator = out["comparisons"][0]["ratio_components"]["denominator"]
    assert denominator["control_effective_clusters"] == pytest.approx(_kish(SIX_PER_ARM[0]))
    assert denominator["treatment_effective_clusters"] == pytest.approx(_kish(SIX_PER_ARM[1]))
    assert validate_json_schema(out, get_schema("analyze-output")) == []


def test_validate_only_flags_few_clusters(tmp_path: Path) -> None:
    path = _write_accounts(tmp_path / "accounts.csv", *SIX_PER_ARM)
    out = _analyze(str(path), "--method", "fixed", "--validate-only", "--columns", COLUMNS)
    assert "few_clusters" in out["risk_flags"]
    assert validate_json_schema(out, get_schema("validate-output")) == []


@pytest.mark.parametrize(
    ("control", "flagged"),
    [
        ([37] * 20, False),  # 20 equal clusters: n_eff is exactly 20
        ([37] * 19, True),
        ([37] * 19 + [74], True),  # 20 rows, but one twice the size: n_eff about 19.8
    ],
)
def test_few_clusters_threshold_is_20_effective_clusters(
    tmp_path: Path, control: list[int], flagged: bool
) -> None:
    path = _write_accounts(tmp_path / "accounts.csv", control, [37] * 40)
    out = _analyze(str(path), "--method", "fixed", "--columns", COLUMNS)
    assert ("few_clusters" in out["risk_flags"]) is flagged
    denominator = out["comparisons"][0]["ratio_components"]["denominator"]
    assert denominator["control_effective_clusters"] == pytest.approx(_kish(control))


def _ratio_arm(name: str, sizes: list[float], *, control: bool) -> dict:
    d = np.asarray(sizes, dtype=float)
    y = np.floor(d * 0.12)
    return {
        "name": name,
        "visitors": len(d),
        "numerator_sum": float(y.sum()),
        "numerator_sum_squares": float(y @ y),
        "denominator_sum": float(d.sum()),
        "denominator_sum_squares": float(d @ d),
        "numerator_denominator_sum": float(y @ d),
        "is_control": control,
    }


def test_few_clusters_reads_aggregated_ratio_sums() -> None:
    # 100 accounts, one holding 30% of the arm's users: n_eff about 10 despite 100 rows.
    dominated = [40.0] * 99 + [1697.0]
    spread = [float(s) for s in range(10, 110)]
    payload = {
        "experiment_name": "agg",
        "method": "fixed",
        "primary_metric": "ratio",
        "variants": [
            _ratio_arm("control", dominated, control=True),
            _ratio_arm("treatment", spread, control=False),
        ],
    }
    result = CliRunner().invoke(cli, ["analyze", "-"], input=json.dumps(payload))
    assert result.exit_code == 0, result.output
    out = json.loads(result.stdout)
    assert _kish(dominated) < 20 < _kish(spread)
    assert "few_clusters" in out["risk_flags"]
    denominator = out["comparisons"][0]["ratio_components"]["denominator"]
    assert denominator["control_effective_clusters"] == pytest.approx(_kish(dominated))
    assert denominator["treatment_effective_clusters"] == pytest.approx(_kish(spread))

    payload["variants"][0] = _ratio_arm("control", spread, control=True)
    result = CliRunner().invoke(cli, ["analyze", "-"], input=json.dumps(payload))
    assert result.exit_code == 0, result.output
    assert "few_clusters" not in json.loads(result.stdout)["risk_flags"]


def test_the_cluster_example_has_enough_effective_clusters() -> None:
    path = ROOT / "examples" / "cluster_accounts.csv"
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    out = _analyze(
        str(path),
        "--method",
        "fixed",
        "--columns",
        "variant=arm,numerator=converted_users,denominator=users,unit=account_id",
    )
    assert out["risk_flags"] == []
    denominator = out["comparisons"][0]["ratio_components"]["denominator"]
    for arm in ("control", "treatment"):
        expected = _kish([float(r["users"]) for r in rows if r["arm"] == arm])
        assert 25 < expected < 40
        assert denominator[f"{arm}_effective_clusters"] == pytest.approx(expected)


def test_few_clusters_does_not_gate_a_recommendation(tmp_path: Path) -> None:
    control = [40, 40, 40, 40, 40, 40]
    path = tmp_path / "accounts.csv"
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["account_id", "arm", "users", "converted"])
        for i, size in enumerate(control):
            writer.writerow([f"c{i}", "control", size, 4 + i % 2])
            writer.writerow([f"t{i}", "treatment", size, 20 + i % 2])
    out = _analyze(str(path), "--method", "fixed", "--recommend", "--columns", COLUMNS)
    assert "few_clusters" in out["risk_flags"]
    assert out["recommendation"]["action"] == "ship_treatment"


def test_few_clusters_is_for_ratio_metrics_only(tmp_path: Path) -> None:
    path = tmp_path / "revenue.csv"
    path.write_text(
        "arm,revenue\n" + "".join(f"control,{v}\ntreatment,{v + 1}\n" for v in range(6)),
        encoding="utf-8",
    )
    out = _analyze(
        str(path),
        "--method",
        "fixed",
        "--primary-metric",
        "arpu",
        "--columns",
        "variant=arm,outcome=revenue",
    )
    assert "few_clusters" not in out["risk_flags"]
