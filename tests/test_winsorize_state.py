from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pytest
from click.testing import Result
from conftest import invoke_ok, run_cli
from test_schema import validate_json_schema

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
    args: list[object] = [
        "analyze",
        data,
        "--no-config",
        "--method",
        method,
        "--primary-metric",
        "arpu",
        "--columns",
        "variant=variant,outcome=revenue",
        "--experiment-name",
        "w",
        "--state",
        tmp_path / "w.state.json",
    ]
    if method == "group-sequential" and not (tmp_path / "w.state.json").exists():
        args += ["--max-n-total", "40000"]
    return run_cli(*args, *extra)


def _state(tmp_path: Path) -> dict:
    return json.loads((tmp_path / "w.state.json").read_text(encoding="utf-8"))


def _quantile(data: Path, q: float) -> float:
    revenue = [float(line.split(",")[1]) for line in data.read_text("utf-8").splitlines()[1:]]
    return float(np.quantile(revenue, q))


def _block(result: Result) -> dict:
    assert result.exit_code == 0, result.output
    return json.loads(result.stdout)["analysis_settings"]["input_interpretation"]["winsorization"]


CAPPED = ("--winsorize", "0.99")
COVARIATE = ("--covariate-column", "pre_revenue")


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize(
    ("first", "later", "recorded", "now"),
    [
        (CAPPED, (), "--winsorize 0.99", "no --winsorize"),
        (
            (*CAPPED, *COVARIATE),
            (*CAPPED, *COVARIATE, "--winsorize-covariates"),
            "--winsorize 0.99",
            "--winsorize 0.99 --winsorize-covariates",
        ),
    ],
    ids=["dropped", "covariates-added"],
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
        ((*CAPPED, *COVARIATE, "--winsorize-covariates"), {"quantile": 0.99, "covariates": True}),
    ],
    ids=["uncapped", "covariates"],
)
def test_the_same_winsorization_at_every_look_continues(
    tmp_path: Path, looks: tuple[Path, Path], method: str, args, recorded
) -> None:
    w1, w2 = looks
    assert _look(tmp_path, w1, method, *args).exit_code == 0
    result = _look(tmp_path, w2, method, *args)
    assert result.exit_code == 0, result.output
    state = _state(tmp_path)
    settings = state["winsorization"]
    assert (settings and {k: settings[k] for k in ("quantile", "covariates")}) == recorded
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
    assert state["winsorization"] == {
        "quantile": 0.99,
        "covariates": False,
        "cap": _quantile(w1, 0.99),
        "cap_look": 1,
    }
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
def test_json_input_cannot_claim_a_winsorization_it_did_not_have(
    tmp_path: Path, method: str
) -> None:
    payload = invoke_ok("example-input")
    payload = {k: payload[k] for k in ("experiment_name", "variants")}
    payload["input_interpretation"] = {"winsorization": {"quantile": 0.99}}
    data = tmp_path / "look.json"
    data.write_text(json.dumps(payload), encoding="utf-8")
    args: list[object] = [
        "analyze",
        data,
        "--no-config",
        "--method",
        method,
        "--state",
        tmp_path / "w.state.json",
    ]
    if method == "group-sequential":
        args += ["--max-n-total", "1000000"]

    result = run_cli(*args)

    assert result.exit_code == 0, result.output
    assert _state(tmp_path)["winsorization"] is None


@pytest.mark.parametrize("method", METHODS)
def test_later_looks_reuse_the_cap_of_look_1(
    tmp_path: Path, looks: tuple[Path, Path], method: str
) -> None:
    cap = _quantile(looks[0], 0.99)
    assert cap != _quantile(looks[1], 0.99)
    capped = [_look(tmp_path, data, method, *CAPPED) for data in looks]
    assert [(b["cap_value"], b["cap_look"]) for b in map(_block, capped)] == [(cap, 1), (cap, 1)]
    before = (tmp_path / "w.state.json").read_bytes()
    replay = _look(tmp_path, looks[1], method, *CAPPED)
    assert _block(replay) == _block(capped[1])
    assert json.loads(replay.stdout)["analysis_settings"]["replayed_look"] is True
    assert (tmp_path / "w.state.json").read_bytes() == before

    # The same looks as data capped upstream at that value.
    upstream = tmp_path / "upstream"
    upstream.mkdir()
    for data, look in zip(looks, capped, strict=True):
        rows = [line.split(",") for line in data.read_text("utf-8").splitlines()]
        rows[1:] = [[arm, repr(min(float(rev), cap)), pre] for arm, rev, pre in rows[1:]]
        path = upstream / data.name
        path.write_text("\n".join(map(",".join, rows)), encoding="utf-8")
        reference = _look(upstream, path, method)
        assert json.loads(look.stdout)["comparisons"] == json.loads(reference.stdout)["comparisons"]


@pytest.mark.parametrize("method", METHODS)
def test_a_state_file_without_a_cap_keeps_each_looks_own_cap(
    tmp_path: Path, looks: tuple[Path, Path], method: str
) -> None:
    assert _look(tmp_path, looks[0], method, *CAPPED).exit_code == 0
    data = _state(tmp_path)
    del data["winsorization"]["cap"], data["winsorization"]["cap_look"]
    (tmp_path / "w.state.json").write_text(json.dumps(data), encoding="utf-8")

    report = tmp_path / "report.md"
    block = _block(_look(tmp_path, looks[1], method, *CAPPED, "--report", str(report)))

    assert (block["cap_value"], block["cap_look"]) == (_quantile(looks[1], 0.99), None)
    # Every look counts, so the report names no exception for the cap.
    assert "`--winsorize` cap" not in report.read_text(encoding="utf-8")
    assert _state(tmp_path)["winsorization"] == {"quantile": 0.99, "covariates": False}


def test_a_forced_look_at_another_quantile_uses_its_own_cap_and_leaves_look_1s(
    tmp_path: Path, looks: tuple[Path, Path]
) -> None:
    w1, w2 = looks
    assert _look(tmp_path, w1, "sequential", *CAPPED).exit_code == 0

    forced = _block(_look(tmp_path, w2, "sequential", "--winsorize", "0.95", "--force"))
    back = _block(_look(tmp_path, w2, "sequential", *CAPPED))

    assert (forced["cap_value"], forced["cap_look"]) == (_quantile(w2, 0.95), None)
    assert (back["cap_value"], back["cap_look"]) == (_quantile(w1, 0.99), 1)


def test_bayesian_looks_keep_their_own_cap(tmp_path: Path, looks: tuple[Path, Path]) -> None:
    blocks = [_block(_look(tmp_path, data, "bayesian", *CAPPED)) for data in looks]
    assert [b["cap_value"] for b in blocks] == [_quantile(data, 0.99) for data in looks]
    assert [b["cap_look"] for b in blocks] == [None, None]


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("payments", [[], [30.0, 45.5, 60.0, 80.0]], ids=["none", "too-few"])
def test_a_first_look_with_too_few_payments_leaves_the_cap_to_a_later_look(
    tmp_path: Path, looks: tuple[Path, Path], method: str, payments: list[float]
) -> None:
    # With 4 payers in 400 rows, the 0.99 quantile lies between 0 and the smallest payment.
    first = [f"{'control' if i % 2 else 'treatment'},{v}" for i, v in enumerate(payments)]
    first += [f"{'control' if i % 2 else 'treatment'},0" for i in range(400 - len(payments))]
    files = [tmp_path / f"day{n}.csv" for n in (1, 2, 3)]
    body = [line.rsplit(",", 1)[0] for line in looks[1].read_text("utf-8").splitlines()[1:]]
    for path, rows in zip(files, ([], body[:4000], body), strict=True):
        path.write_text("\n".join(["variant,revenue", *first, *rows]), encoding="utf-8")
    caps = [_quantile(path, 0.99) for path in files]
    if payments:
        assert 0 < caps[0] < min(payments)

    blocks = [_block(_look(tmp_path, files[0], method, *CAPPED))]
    assert _state(tmp_path)["winsorization"]["cap"] is None
    assert validate_json_schema(_state(tmp_path), get_schema(f"{method}-state")) == []
    second = _look(tmp_path, files[1], method, *CAPPED)
    blocks.append(_block(second))
    comparison = json.loads(second.stdout)["comparisons"][0]
    recorded = _state(tmp_path)["looks"][1]["comparisons"]["treatment"]
    # Look 1 tested another metric, so look 2's running interval is its own.
    for bound in ("ci_low", "ci_high"):
        assert recorded[f"running_{bound}"] == comparison[bound] is not None
    blocks.append(_block(_look(tmp_path, files[2], method, *CAPPED)))
    replay = _block(_look(tmp_path, files[2], method, *CAPPED))

    assert [(b["cap_value"], b["cap_look"]) for b in blocks] == [
        (caps[0], None),
        (caps[1], 2),
        (caps[1], 2),
    ]
    assert replay == blocks[-1]


def test_the_group_sequential_report_names_a_crossing_left_out_for_the_cap(tmp_path: Path) -> None:
    # Under 1% pay at look 1, so its cap is too low to keep; it crosses, and look 2 does not.
    report = tmp_path / "report.md"
    texts, verdicts = [], []
    for look, arms in enumerate([(60, 140), (280, 290)], start=1):
        lines = ["variant,revenue"]
        for arm, paid in zip(("control", "treatment"), arms, strict=True):
            lines += [f"{arm},20"] * paid + [f"{arm},0"] * (10_000 * look - paid)
        data = tmp_path / f"look{look}.csv"
        data.write_text("\n".join(lines), encoding="utf-8")
        extra = (*CAPPED, "--report", str(report))
        for _ in range(2):  # the second run replays the look
            result = _look(tmp_path, data, "group-sequential", *extra)
            assert result.exit_code == 0, result.output
            verdicts.append(json.loads(result.stdout)["comparisons"][0]["significant"])
            texts.append(report.read_text(encoding="utf-8"))
    assert verdicts == [True, True, False, False]
    needle = "Left out, from before the `--winsorize` cap was kept: look(s) 1"
    assert [needle in text for text in texts] == [False, False, True, True]


def test_a_flat_price_sets_the_cap_at_look_1(tmp_path: Path) -> None:
    data = tmp_path / "flat.csv"
    rows = [f"{arm},{9.99 if i < 20 else 0}" for i in range(200) for arm in ("control", "B")]
    data.write_text("\n".join(["variant,revenue", *rows]), encoding="utf-8")
    block = _block(_look(tmp_path, data, "sequential", *CAPPED))
    assert (block["cap_value"], block["cap_look"]) == (9.99, 1)


def test_the_report_says_when_a_reused_cap_covers_far_more_rows_than_asked(
    tmp_path: Path, looks: tuple[Path, Path]
) -> None:
    grown = tmp_path / "grown.csv"
    header, *rows = [line.split(",") for line in looks[1].read_text("utf-8").splitlines()]
    rows = [[arm, str(float(rev) * 5), pre] for arm, rev, pre in rows]
    grown.write_text("\n".join(map(",".join, [header, *rows])), encoding="utf-8")
    needle = "The cap was set at look 1 and now caps"
    for data, shown in ((looks[0], False), (looks[1], False), (grown, True)):
        report = tmp_path / "report.md"
        result = _look(tmp_path, data, "sequential", *CAPPED, "--report", str(report))
        assert result.exit_code == 0, result.output
        assert (needle in report.read_text(encoding="utf-8")) == shown


def test_a_default_tau_waits_for_the_look_that_sets_the_cap(tmp_path: Path) -> None:
    # Look 1's cap is under 1, so its default tau would be blind to any real lift.
    rng = np.random.default_rng(3)
    rows = [("control" if i % 2 else "treatment", v) for i, v in enumerate((30, 45.5, 60, 80))]
    rows += [("control" if i % 2 else "treatment", 0) for i in range(396)]
    more = [
        ("control" if i % 2 else "treatment", 0.0 if rng.random() > 0.1 else 20 + rng.random())
        for i in range(4000)
    ]
    files = tmp_path / "look1.csv", tmp_path / "look2.csv"
    for path, body in zip(files, (rows, rows + more), strict=True):
        lines = [f"{arm},{value}" for arm, value in body]
        path.write_text("\n".join(["variant,revenue", *lines]), encoding="utf-8")

    taus = []
    for path in files:
        assert _look(tmp_path, path, "sequential", *CAPPED).exit_code == 0
        taus.append(_state(tmp_path)["sequential_tau"]["treatment"])
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    assert _look(fresh, files[1], "sequential", *CAPPED).exit_code == 0
    assert taus == [None, _state(fresh)["sequential_tau"]["treatment"]]

    explicit = tmp_path / "explicit"
    explicit.mkdir()
    assert (
        _look(explicit, files[0], "sequential", *CAPPED, "--sequential-tau", "0.5").exit_code == 0
    )
    assert _state(explicit)["sequential_tau"]["treatment"] == 0.5


def test_the_report_says_when_every_one_of_few_payers_is_capped(tmp_path: Path) -> None:
    def rows(n: int, payment: float) -> list[str]:  # 2% pay
        return [
            f"{'control' if i % 2 else 'treatment'},{payment + i % 7 if i % 100 < 2 else 0}"
            for i in range(n)
        ]

    for name, body in (("1", rows(1000, 10.0)), ("2", rows(1000, 10.0) + rows(9000, 90.0))):
        (tmp_path / name).with_suffix(".csv").write_text(
            "\n".join(["variant,revenue", *body]), encoding="utf-8"
        )
        report = tmp_path / f"{name}.md"
        result = _look(
            tmp_path, tmp_path / f"{name}.csv", "sequential", *CAPPED, "--report", str(report)
        )
        block = _block(result)
        assert block["capped_rate"] < 0.02
        assert ("mainly measures who paid" in report.read_text("utf-8")) == (name == "2")


def test_a_cap_look_beyond_the_recorded_looks_is_an_error(
    tmp_path: Path, looks: tuple[Path, Path]
) -> None:
    assert _look(tmp_path, looks[0], "sequential", *CAPPED).exit_code == 0
    data = _state(tmp_path)
    data["winsorization"]["cap_look"] = 2
    (tmp_path / "w.state.json").write_text(json.dumps(data), encoding="utf-8")
    result = _look(tmp_path, looks[1], "sequential", *CAPPED)
    assert result.exit_code == 1
    assert "winsorization.cap_look is 2" in result.output


@pytest.mark.parametrize(
    ("payers", "verdicts"),
    [
        # Look 1 shows non-inferiority; look 2's estimate is within the margin, its bound not.
        ([(500, 500), (1300, 750)], [(1, True), (None, False)]),
        # Look 1 shows a loss beyond the margin; look 2's own verdict still stands at look 3.
        ([(900, 100), (1400, 1400), (2500, 1400)], [(None, False), (2, True), (2, True)]),
    ],
    ids=["verdict", "loss"],
)
def test_non_inferiority_does_not_carry_from_before_the_cap(
    tmp_path: Path, payers: list[tuple[int, int]], verdicts: list[tuple[int | None, bool]]
) -> None:
    # 1,000 payers in 100,000 rows put look 1's cap at 1% of the price, too low to keep. A given
    # tau is the same at every look, so only the cap leaves look 1 out.
    extra = (*CAPPED, "--non-inferiority-margin", "0.5", "--sequential-tau", "0.05")
    got = []
    for look, arms in enumerate(payers, start=1):
        lines = ["variant,revenue"]
        for arm, paid in zip(("control", "treatment"), arms, strict=True):
            lines += [f"{arm},20"] * paid + [f"{arm},0"] * (50_000 * look - paid)
        data = tmp_path / f"look{look}.csv"
        data.write_text("\n".join(lines), encoding="utf-8")
        result = _look(tmp_path, data, "sequential", *extra)
        assert _block(result)["cap_look"] == (None if look == 1 else 2)
        verdict = json.loads(result.stdout)["comparisons"][0]["non_inferiority"]
        got.append((verdict["non_inferior_look"], verdict["non_inferior"]))
    assert got == verdicts
