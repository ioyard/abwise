"""`abwise inspect`: data checks on raw exports at every grain."""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pytest
from conftest import invoke_fails, invoke_ok, run_cli
from scipy import stats
from test_schema import validate_json_schema

from abwise.inspection import last_day_volume, partial_day_p_value, split_phases, split_threshold
from abwise.schemas import get_schema

START = datetime(2026, 11, 2)
HEAD = "user_id,variant,first_seen,event_ts,revenue"
UNIT_MAP = "unit=user_id,variant=variant,exposed_at=first_seen"


def _csv(rows, head=HEAD) -> str:
    return "\n".join([head, *(",".join(map(str, row)) for row in rows)]) + "\n"


def _inspect(rows, columns=None, head=HEAD):
    args = [] if columns is None else ["--columns", columns]
    out = invoke_ok("inspect", "-", *args, stdin=_csv(rows, head))
    assert validate_json_schema(out, get_schema("inspect-output")) == []
    return out, {check["id"]: check for check in out["checks"]}


def _users(per_day=100, days=14, treated=lambda day: 0.5):
    """(user, arm, exposure time): the first ``treated`` share of each day's users is treated."""
    for day in range(days):
        for i in range(per_day):
            arm = "treatment" if i < per_day * treated(day) else "control"
            yield f"u{day}-{i}", arm, START + timedelta(days=day, hours=12, seconds=i)


def _events(users, per_user=3):
    """Each user's exposure row, then events an hour apart, the last with revenue."""
    for user, arm, seen in users:
        for k in range(per_user):
            yield user, arm, seen, seen + timedelta(hours=k), 9.5 if k == per_user - 1 else ""


def test_a_clean_event_file_passes_and_only_says_to_aggregate():
    out, checks = _inspect(_events(_users()))
    assert out["columns"] == {
        "unit": "user_id",
        "variant": "variant",
        "exposed_at": "first_seen",
        "event_at": "event_ts",
        "outcome": "revenue",
    }
    assert out["data"]["units_by_arm"] == {"treatment": 700, "control": 700}
    statuses = {name: check["status"] for name, check in checks.items()}
    assert statuses == {
        "grain": "warn",
        "repeated_rows": "pass",
        "events_before_exposure": "pass",
        "split_by_day": "pass",
        "partial_last_day": "pass",
        "one_arm_outcome_collapse": "not_checked",
    }
    assert checks["grain"]["evidence"]["rows_are"] == "several_per_unit"


def test_grain_tells_unit_rows_from_user_day_rows():
    head = "user_id,variant,first_seen"
    _, checks = _inspect(_users(), head=head)
    assert checks["grain"]["status"] == "pass"
    assert checks["grain"]["evidence"]["rows_are"] == "one_per_unit"

    days = [
        (user, arm, seen.date(), (seen + timedelta(days=k)).date(), 1)
        for user, arm, seen in _users()
        for k in range(3)
    ]
    _, checks = _inspect(days)
    assert checks["grain"]["evidence"]["rows_are"] == "one_per_unit_and_day"
    assert checks["repeated_rows"]["status"] == "pass"


def test_split_counts_units_however_many_rows_each_has():
    users = list(_users())
    rows = [event for u in users for event in _events([u], 9 if u[1] == "treatment" else 1)]
    _, checks = _inspect(rows)
    assert checks["split_by_day"]["status"] == "pass"
    assert checks["split_by_day"]["evidence"]["phases"][0]["shares"] == {
        "treatment": 0.5,
        "control": 0.5,
    }


def test_repeated_rows_compare_unmapped_columns_too():
    rows = list(_events(_users()))
    fanned = [*rows, rows[4], rows[4], rows[10]]
    _, checks = _inspect(fanned)
    check = checks["repeated_rows"]
    assert check["status"] == "warn"
    assert check["evidence"] == {
        "repeated_rows": 3,
        "units_affected": 2,
        "most_copies_of_a_row": 3,
        "example_rows": [6, len(rows) + 2, len(rows) + 3],
    }
    with_id = [(*row, i) for i, row in enumerate(fanned)]
    _, checks = _inspect(with_id, head=HEAD + ",event_id")
    assert checks["repeated_rows"]["status"] == "pass"


def test_events_before_exposure_are_counted_by_arm():
    rows = [list(row) for row in _events(_users())]
    for row in rows[::300]:
        row[3] = row[2] - timedelta(minutes=5)
    _, checks = _inspect(rows)
    check = checks["events_before_exposure"]
    assert check["status"] == "fail"
    evidence = check["evidence"]
    assert evidence["compared_by"] == "time"
    assert evidence["events_before_exposure"] == evidence["units_affected"] == 14
    assert [a["units_with_early_events"] for a in evidence["by_arm"]] == [14, 0]


@pytest.mark.parametrize(
    ("exposed", "event", "compared_by", "early"),
    [
        ("2026-11-02", "2026-11-02 09:00:00", "day", 0),
        ("2026-11-02", "2026-11-01 23:00:00", "day", 1),
        ("2026-11-02T00:00:00", "2026-11-02T09:00:00", "day", 0),
        ("2026-11-02T10:00:00+02:00", "2026-11-02T08:30:00Z", "time", 0),
        ("2026-11-02T10:00:00+02:00", "2026-11-02T07:30:00Z", "time", 1),
        ("2026-11-02T10:00:00", "2026-11-02T08:30:00Z", "day", 0),
        ("2026-11-02T10:00:00.700", "2026-11-02T10:00:00", "time", 0),
        ("2026-11-02 10:00:00 UTC", "2026-11-02 09:59:59 UTC", "time", 1),
    ],
)
def test_times_are_compared_only_when_both_columns_can_be(exposed, event, compared_by, early):
    _, checks = _inspect([("u1", "a", exposed, event, 1), ("u2", "b", exposed, exposed, 0)])
    evidence = checks["events_before_exposure"]["evidence"]
    assert (evidence["compared_by"], evidence["events_before_exposure"]) == (compared_by, early)


def test_a_ramp_is_clean_steps_and_a_dip_is_irregular():
    head = "user_id,variant,first_seen"
    ramp = _users(200, 14, lambda d: 0.1 if d < 4 else 0.3 if d < 8 else 0.5)
    check = _inspect(ramp, head=head)[1]["split_by_day"]
    assert (check["status"], check["evidence"]["pattern"]) == ("warn", "clean_steps")
    assert [p["first_day"] for p in check["evidence"]["phases"]] == [
        "2026-11-02",
        "2026-11-06",
        "2026-11-10",
    ]
    assert "planned ramp" in check["summary"]
    assert "from 2026-11-10 on" in check["fix"]

    dip = _users(200, 14, lambda d: 0.25 if 5 <= d <= 7 else 0.5)
    check = _inspect(dip, head=head)[1]["split_by_day"]
    assert (check["status"], check["evidence"]["pattern"]) == ("fail", "irregular")
    assert "The first change is on 2026-11-07" in check["summary"]


def test_a_partial_last_day_is_flagged_in_either_date_column():
    users = list(_users())
    short = users[: 13 * 100 + 10]
    _, checks = _inspect(_events(short))
    assert checks["partial_last_day"]["status"] == "warn"
    assert [c["partial"] for c in checks["partial_last_day"]["evidence"]["by_column"]] == [
        True,
        True,
    ]
    _, checks = _inspect(_events(users[:700]))
    assert checks["partial_last_day"]["status"] == "not_checked"


def test_events_that_run_out_after_enrollment_ends_are_not_a_partial_day():
    users = list(_users())
    rows = [
        (user, arm, seen, seen + timedelta(days=lag), 1)
        for i, (user, arm, seen) in enumerate(users)
        for lag in range(3)
        if lag < 2 or i % 10 == 0
    ]
    check = _inspect(rows)[1]["partial_last_day"]
    assert check["status"] == "not_checked"
    assert "exposed_at ends earlier" in check["summary"]
    assert [c["partial"] for c in check["evidence"]["by_column"]] == [False, None]

    check = _inspect(rows, "unit=user_id,event_at=event_ts")[1]["partial_last_day"]
    assert check["status"] == "not_checked"
    assert "exposed_at is not mapped" in check["summary"]

    steady = [(*row[:3], row[3], 1) for row in rows if row[3] < START + timedelta(days=14)]
    assert _inspect(steady)[1]["partial_last_day"]["status"] == "pass"


def test_missing_and_thin_columns_are_never_a_pass():
    out, checks = _inspect([("u1", 3), ("u2", 4)], "unit=id", head="id,when")
    assert out["unmapped_columns"] == ["when"]
    assert [c["status"] for c in out["checks"]] == ["pass", "pass", *["not_checked"] * 4]
    assert checks["split_by_day"]["evidence"] is None
    assert "variant= to the arm and exposed_at=" in checks["split_by_day"]["fix"]

    _, checks = _inspect(_users(4, 10), head="user_id,variant,first_seen")
    assert checks["split_by_day"]["status"] == "not_checked"

    _, checks = _inspect([("", "a", "", "", ""), ("", "b", "", "", "")])
    assert {c["status"] for c in checks.values()} == {"not_checked"}


def test_a_missing_role_names_a_likely_header():
    _, checks = _inspect(_events(_users()), "unit=user_id,variant=variant")
    assert "exposed_at= to" in checks["split_by_day"]["fix"]
    assert "(perhaps 'first_seen')" in checks["split_by_day"]["fix"]


def test_only_a_text_column_that_is_fixed_per_unit_is_named_as_a_segment():
    rows = [
        (*row, "ios" if i % 6 < 3 else "web", "view" if i % 3 else "buy", i % 2, "2026-01-01")
        for i, row in enumerate(_events(_users()))
    ]
    _, checks = _inspect(rows, head=HEAD + ",os,event_name,flag,signup")
    check = checks["one_arm_outcome_collapse"]
    assert "not mapped ('os')" in check["summary"]


def test_units_in_two_arms_and_undated_units_are_left_out_and_counted():
    rows = [*_users(), ("u0-0", "control", START), ("lost", "control", "")]
    out, checks = _inspect(rows, head="user_id,variant,first_seen")
    assert out["data"]["units_in_two_arms"] == 1
    assert checks["split_by_day"]["evidence"]["units_left_out"] == 2
    assert (
        "2 units with no date, no arm or two arms were left out"
        in (checks["split_by_day"]["summary"])
    )


@pytest.mark.parametrize(
    ("args", "stdin", "code", "needle"),
    [
        ([], "a,b\n1,2\n", 2, "No header was recognised"),
        (["--columns", "unit=nope"], "a,b\n1,2\n", 2, "Header(s) not found"),
        (["--columns", "visitors=a"], "a,b\n1,2\n", 2, "Unknown role"),
        ([], "variant,visitors,conversions\na,9,1\nb,9,2\n", 1, "totals per arm"),
        ([], "user_id,variant\n", 1, "no data rows"),
        ([], None, 2, "Missing input"),
    ],
)
def test_errors(args, stdin, code, needle):
    source = [] if stdin is None else ["-"]
    invoke_fails(run_cli("inspect", *source, *args, stdin=stdin), code, needle, stderr_only=True)


def test_mapping_errors_point_to_inspect_on_their_own_line():
    csv = "user_id,variant,converted\n1,a,0\n2,b,1\n"
    res = run_cli("analyze", "-", "--method", "fixed", "--columns", "variant=arm", stdin=csv)
    invoke_fails(res, 2)
    assert res.stderr.strip().splitlines()[-1].endswith("run 'abwise inspect FILE'.")


def test_partial_day_p_value_matches_scipy():
    rng = np.random.default_rng(689)
    for _ in range(300):
        usual = int(rng.integers(5, 5000))
        last, trend = int(rng.integers(0, usual)), float(rng.uniform(0.2, 1))
        q = 0.5 * trend / (1 + 0.5 * trend)
        expected = stats.binom.cdf(last, last + usual, q) if last < (last + usual) * q else 1.0
        assert partial_day_p_value(last, usual, trend) == pytest.approx(expected, rel=1e-8)


def test_the_first_cut_matches_a_brute_force_search_with_scipy():
    rng = np.random.default_rng(689)
    n_cut = 0
    for i in range(60):
        arms, days = 2 + i % 2, int(rng.integers(2, 8))
        share = np.full((days, arms), 1 / arms)
        start = int(rng.integers(0, days))
        share[start:] = [0.6, *[0.4 / (arms - 1)] * (arms - 1)]
        counts = np.array([rng.multinomial(int(rng.integers(40, 400)), p) for p in share])
        runs = [(a, b) for a in range(days) for b in range(a + 1, days + 1) if b - a < days]
        best = max(
            (
                (stats.contingency.chi2_contingency(t, correction=False, lambda_=0)[0], a, b)
                for a, b in runs
                for arm in range(arms)
                for x in [counts[a:b].sum(axis=0)]
                for rest in [counts.sum(axis=0) - x]
                for t in [[[x[arm], x.sum() - x[arm]], [rest[arm], rest.sum() - rest[arm]]]]
            ),
        )
        inside = counts[best[1] : best[2]].sum(axis=0)
        outside = counts.sum(axis=0) - inside
        p = min(
            stats.fisher_exact(
                [[inside[a], inside.sum() - inside[a]], [outside[a], outside.sum() - outside[a]]]
            )[1]
            for a in range(arms)
        )
        tested = 1 if arms == 2 else arms
        threshold = 0.001 / ((days * (days + 1) / 2 - 1) * tested)
        assert split_threshold(days, arms) == pytest.approx(threshold)
        assert (len(split_phases(counts)) > 1) == (p <= threshold)
        n_cut += p <= threshold
    assert 10 < n_cut < 50


@pytest.mark.slow
def test_healthy_exports_raise_no_false_alarm_by_day():
    rng = np.random.default_rng(689)
    week = np.array([1, 1, 1, 1, 1, 0.5, 0.45])
    cut = partial = 0
    for i in range(2000):
        n, share, days = (300, 5000, 100_000)[i % 3], (0.5, 0.1)[i % 2], (8, 14, 28)[i % 5 % 3]
        volume = week[(np.arange(days) + i) % 7]
        units = rng.multinomial(n, volume / volume.sum())
        treated = rng.binomial(units, share)
        counts = np.stack([units - treated, treated], axis=1)
        cut += len(split_phases(counts[units > 0])) > 1
        partial += last_day_volume(units)[0] is True
    # Each is held to 0.1% of healthy exports; 8 or more of 2,000 has a chance near 0.1%.
    assert cut < 8
    assert partial < 8
