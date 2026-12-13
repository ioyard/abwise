"""A ``--state`` look must cap revenue the way the earlier looks did (#500).

``--winsorize`` and ``--winsorize-covariates`` change the metric and the CUPED adjustment, so
a sequential or group-sequential look that drops, adds or changes them mixes capped and
uncapped looks in one test. The state file records them at the first look and later looks
are checked against them like any other setting.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest
from click.testing import CliRunner, Result
from test_schema import validate_json_schema

from abwise.cli import cli
from abwise.schemas import get_schema

METHODS = ("sequential", "group-sequential")


def _rows(n: int, seed: int) -> list[tuple[str, float, float]]:
    rng = random.Random(seed)
    return [
        (
            "control" if i % 2 == 0 else "treatment",
            0.0 if rng.random() < 0.9 else round(rng.lognormvariate(3, 1.2), 2),
            round(rng.lognormvariate(2, 1.5), 2),
        )
        for i in range(n)
    ]


@pytest.fixture
def looks(tmp_path: Path) -> tuple[Path, Path]:
    """Two cumulative row-level looks: the second holds the first's rows plus later ones."""
    first = _rows(4000, 1)
    second = first + _rows(4000, 2)
    paths = []
    for name, rows in (("w1.csv", first), ("w2.csv", second)):
        path = tmp_path / name
        body = "".join(f"{arm},{rev},{pre}\n" for arm, rev, pre in rows)
        path.write_text("variant,revenue,pre_revenue\n" + body, encoding="utf-8")
        paths.append(path)
    return paths[0], paths[1]


def _look(tmp_path: Path, data: Path, method: str, *extra: str) -> Result:
    args = ["analyze", str(data), "--no-config", "--method", method, "--primary-metric", "arpu"]
    args += ["--columns", "variant=variant,outcome=revenue"]
    args += ["--experiment-name", "w", "--state", str(tmp_path / "w.state.json")]
    if method == "group-sequential" and not (tmp_path / "w.state.json").exists():
        args += ["--max-n-total", "40000"]
    return CliRunner().invoke(cli, [*args, *extra])


def _state(tmp_path: Path) -> dict:
    return json.loads((tmp_path / "w.state.json").read_text(encoding="utf-8"))


CAPPED = ("--winsorize", "0.99")
COVARIATE = ("--covariate-column", "pre_revenue")


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize(
    ("first", "later", "recorded", "now"),
    [
        (CAPPED, (), "--winsorize 0.99", "no --winsorize"),
        ((), CAPPED, "no --winsorize", "--winsorize 0.99"),
        (CAPPED, ("--winsorize", "0.995"), "--winsorize 0.99", "--winsorize 0.995"),
        (
            (*CAPPED, *COVARIATE),
            (*CAPPED, *COVARIATE, "--winsorize-covariates"),
            "--winsorize 0.99",
            "--winsorize 0.99 --winsorize-covariates",
        ),
        (
            (*CAPPED, *COVARIATE, "--winsorize-covariates"),
            (*CAPPED, *COVARIATE),
            "--winsorize 0.99 --winsorize-covariates",
            "--winsorize 0.99",
        ),
    ],
    ids=["dropped", "added", "quantile", "covariates-added", "covariates-dropped"],
)
def test_a_look_that_changes_winsorization_is_rejected(
    tmp_path: Path, looks: tuple[Path, Path], method: str, first, later, recorded, now
) -> None:
    w1, w2 = looks
    assert _look(tmp_path, w1, method, *first).exit_code == 0
    before = (tmp_path / "w.state.json").read_text(encoding="utf-8")

    result = _look(tmp_path, w2, method, *later)

    assert result.exit_code == 1, result.output
    assert f"winsorization: {recorded} in the state file, {now} now" in result.output
    assert (tmp_path / "w.state.json").read_text(encoding="utf-8") == before


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize(
    ("args", "recorded"),
    [
        ((), None),
        (CAPPED, {"quantile": 0.99, "covariates": False}),
        ((*CAPPED, *COVARIATE, "--winsorize-covariates"), {"quantile": 0.99, "covariates": True}),
    ],
    ids=["uncapped", "capped", "covariates"],
)
def test_the_same_winsorization_at_every_look_continues(
    tmp_path: Path, looks: tuple[Path, Path], method: str, args, recorded
) -> None:
    w1, w2 = looks
    assert _look(tmp_path, w1, method, *args).exit_code == 0
    result = _look(tmp_path, w2, method, *args)
    assert result.exit_code == 0, result.output
    state = _state(tmp_path)
    assert state["winsorization"] == recorded
    assert len(state["looks"]) == 2
    assert validate_json_schema(state, get_schema(f"{method}-state")) == []


def test_a_forced_sequential_look_keeps_the_recorded_winsorization(
    tmp_path: Path, looks: tuple[Path, Path]
) -> None:
    w1, w2 = looks
    assert _look(tmp_path, w1, "sequential", *CAPPED).exit_code == 0
    result = _look(tmp_path, w2, "sequential", "--force")
    assert result.exit_code == 0, result.output
    assert "state_mismatch" in json.loads(result.stdout)["risk_flags"]
    state = _state(tmp_path)
    assert state["winsorization"] == {"quantile": 0.99, "covariates": False}
    assert state["looks"][-1]["mismatches"] == [
        "winsorization: --winsorize 0.99 in the state file, no --winsorize now"
    ]


@pytest.mark.parametrize("method", METHODS)
def test_a_state_file_from_before_winsorization_was_recorded_still_continues(
    tmp_path: Path, looks: tuple[Path, Path], method: str
) -> None:
    w1, w2 = looks
    assert _look(tmp_path, w1, method, *CAPPED).exit_code == 0
    data = _state(tmp_path)
    del data["winsorization"]
    (tmp_path / "w.state.json").write_text(json.dumps(data), encoding="utf-8")

    result = _look(tmp_path, w2, method)

    assert result.exit_code == 0, result.output
    assert "winsorization" not in _state(tmp_path)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("claimed", ["x", {}, {"quantile": 2}, {"quantile": 0.99}])
def test_json_input_cannot_claim_a_winsorization_it_did_not_have(
    tmp_path: Path, method: str, claimed: object
) -> None:
    payload = json.loads(CliRunner().invoke(cli, ["example-input"]).stdout)
    payload = {k: payload[k] for k in ("experiment_name", "variants")}
    payload["input_interpretation"] = {"winsorization": claimed}
    data = tmp_path / "look.json"
    data.write_text(json.dumps(payload), encoding="utf-8")
    args = ["analyze", str(data), "--no-config", "--method", method]
    args += ["--state", str(tmp_path / "w.state.json")]
    if method == "group-sequential":
        args += ["--max-n-total", "1000000"]

    result = CliRunner().invoke(cli, args)

    assert result.exit_code == 0, result.output
    assert _state(tmp_path)["winsorization"] is None
