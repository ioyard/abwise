"""The report's note on a lift estimated at the look that crossed the boundary (issue #631)."""

from __future__ import annotations

from pathlib import Path

import pytest
from conftest import run_cli

SEQUENTIAL = ("--method", "sequential", "--sequential-tau", "0.004")


def crossed(tmp_path: Path, arms: dict[str, tuple[int, int]], *args: str) -> str | None:
    """The arms the note names in this look's report; None without the note."""
    rows = [f"{name},{n},{x}" for name, (n, x) in arms.items()]
    csv = "\n".join(["variant,visitors,conversions", *rows, ""])
    state = ("--state", str(tmp_path / "state.json"))
    result = run_cli("analyze", "-", "--no-config", *state, *args, "--text", stdin=csv)
    assert result.exit_code == 0, result.output
    names, found, _ = result.output.partition(" crossed the boundary at this look, and lifts ")
    return names.rpartition("). ")[2] if found else None


@pytest.mark.parametrize(
    "method", [SEQUENTIAL, ("--method", "group-sequential", "--max-n-total", "300000")]
)
def test_each_arm_is_named_only_at_the_look_it_crosses(
    tmp_path: Path, method: tuple[str, ...]
) -> None:
    looks = [
        {"control": (12000, 480), "B": (12000, 480), "C": (12000, 490)},
        {"control": (24000, 960), "B": (24000, 700), "C": (24000, 975)},  # B loses
        {"control": (36000, 1440), "B": (36000, 1100), "C": (36000, 1780)},  # C wins
    ]
    # Loss or win, the note names the arm that crosses; B's verdict only carries to look 3.
    assert [crossed(tmp_path, arms, *method) for arms in looks] == [None, "`B`", "`C`"]


def test_three_arms_that_cross_together_read_as_a_list(tmp_path: Path) -> None:
    arms = {"control": (12000, 480), "A": (12000, 700), "B": (12000, 710), "C": (12000, 720)}
    assert crossed(tmp_path, arms, *SEQUENTIAL) == "`A`, `B` and `C`"


@pytest.mark.parametrize(
    ("first", "last", "max_n", "split"),
    [
        # A split a little off the first look's leaves the final look's information below 1.
        pytest.param((12000, 12000), (23950, 24050), "48000", "1,1", id="final look"),
        pytest.param(
            (9000, 1000), (10000, 9000), "40000", "10,9", id="alpha spent early by a ramp"
        ),
    ],
)
def test_no_note_at_a_comparisons_last_group_sequential_look(
    tmp_path: Path, first: tuple[int, int], last: tuple[int, int], max_n: str, split: str
) -> None:
    args = ("--method", "group-sequential", "--max-n-total", max_n, "--expected-split", split)
    for (n, m), lift in ((first, 1.0), (last, 1.4)):
        arms = {"control": (n, n // 25), "B": (m, int(m / 25 * lift))}
        assert crossed(tmp_path, arms, *args) is None


def test_no_note_when_an_earlier_looks_evidence_carries_the_verdict(tmp_path: Path) -> None:
    # Under holm, B's look 1 e-value (about 30, below 40) first counts once C has crossed.
    args = (*SEQUENTIAL, "--correction", "holm")
    first = {"control": (10000, 400), "B": (10000, 502), "C": (10000, 400)}
    second = {"control": (20000, 800), "B": (20000, 880), "C": (20000, 1100)}
    assert crossed(tmp_path, first, *args) is None
    assert crossed(tmp_path, second, *args) == "`C`"


def test_no_note_on_a_look_that_fails_srm(tmp_path: Path) -> None:
    arms = {"control": (12000, 480), "B": (10000, 620)}
    assert crossed(tmp_path, arms, *SEQUENTIAL) is None
