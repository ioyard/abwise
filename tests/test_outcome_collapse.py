"""`abwise inspect` flags days on which one arm's outcomes nearly vanish."""

from __future__ import annotations

from datetime import date, datetime, timedelta

import numpy as np
import pytest
from conftest import invoke_ok
from openpyxl import Workbook
from scipy import stats
from test_schema import validate_json_schema

from abwise.outcome_collapse import outcome_collapse_check
from abwise.schemas import get_schema

MAP = "unit=user,variant=arm,outcome=converted,exposed_at=day"
INSPECT = ("inspect", "-")

# Every arm-day-device cell has 1,000 rows and a rate of 10%, unless ``rates`` says otherwise.
DAYS = range(14)
DEVICES = ("ios", "android")


def _with_units(rows: list[str]) -> str:
    return "\n".join([f"user,{rows[0]}", *(f"u{i},{row}" for i, row in enumerate(rows[1:]))]) + "\n"


def _csv(rates=lambda arm, day, device: 0.1, *, day_text=str, n=1000, value="1") -> str:
    rows = ["arm,day,device,converted"]
    for arm in ("control", "treatment"):
        for day in DAYS:
            for device in DEVICES:
                hits = round(n * rates(arm, day, device))
                rows += [f"{arm},{day_text(day)},{device},{value}"] * hits
                rows += [f"{arm},{day_text(day)},{device},0"] * (n - hits)
    return _with_units(rows)


def _android_outage(arm, day, device):
    lost = arm == "control" and device == "android" and 5 <= day <= 8
    return 0.003 if lost else 0.1


def _run(columns, stdin):
    out = invoke_ok(*INSPECT, "--columns", columns, stdin=stdin)
    assert validate_json_schema(out, get_schema("inspect-output")) == []
    [check] = [c for c in out["checks"] if c["id"] == "one_arm_outcome_collapse"]
    return check


def test_an_outage_in_one_segment_is_located():
    check = _run(MAP + ",stratum=device", _csv(_android_outage))
    assert check["status"] == "warn"
    assert (
        "arm control in stratum android from 5 to 8, 0.30% of 4,000 units had an outcome, against "
        "10.00% in the other arms on those days and 10.00% in control on its other days"
    ) in check["summary"]
    assert "Broken tracking in one arm does this" in check["summary"]
    assert "A real breakage in that arm looks the same" in check["summary"]
    assert "before you ship" in check["fix"]
    assert "converts later" in check["fix"]
    assert check["evidence"]["collapses"] == [
        {
            "variant": "control",
            "stratum": "android",
            "first_day": "5",
            "last_day": "8",
            "visitors": 4000,
            "rate": 0.003,
            "other_arms_visitors": 4000,
            "other_arms_rate": 0.1,
            "other_days_visitors": 10_000,
            "other_days_rate": 0.1,
        }
    ]


def test_without_a_stratum_an_unseen_outage_is_not_a_pass():
    check = _run(MAP, _csv(_android_outage))
    assert check["status"] == "not_checked"
    assert "Map stratum=" in check["evidence"]["not_covered"]
    assert "not mapped ('device'), and an outage in one segment would not show" in check["summary"]
    assert check["fix"].endswith(f"--columns {MAP},stratum=device")


def test_strata_too_small_to_check_are_not_a_pass():
    rng = np.random.default_rng(859)
    n = 60_000
    arm, day, country = rng.integers(0, 2, n), rng.integers(0, 14, n), rng.integers(0, 13, n)
    # Country 12 takes a third of the users, so it can be checked. The others cannot.
    country = np.where(rng.random(n) < 0.3, 12, country)
    lost = (arm == 0) & (country < 4) & (day >= 5) & (day < 9)
    converted = rng.random(n) < np.where(lost, 0.0, 0.05)
    names = np.array(["control", "treatment"])
    rows = zip(names[arm], day, country, converted.astype(int), strict=True)
    csv = _with_units(
        ["arm,day,country,converted", *(f"{a},{d},c{c:02d},{y}" for a, d, c, y in rows)]
    )
    check = _run(MAP + ",stratum=country", csv)
    assert check["status"] == "not_checked"
    assert "In 12 of 13 strata (" in check["evidence"]["not_covered"]
    assert " and 9 more) no arm-day had enough outcomes" in check["evidence"]["not_covered"]


def test_a_collapse_found_without_a_stratum_is_a_warning():
    csv = _csv(lambda arm, day, device: 0.0 if arm == "control" and day == 6 else 0.1)
    check = _run(MAP, csv)
    assert check["status"] == "warn"
    assert "('device'), and an outage in one segment would not show" in check["summary"]


def test_an_outage_over_all_rows_is_listed_once():
    csv = _csv(lambda arm, day, device: 0.0 if arm == "treatment" and day in (2, 9) else 0.1)
    collapses = _run(MAP + ",stratum=device", csv)["evidence"]["collapses"]
    found = [(c["variant"], c["stratum"], c["first_day"]) for c in collapses]
    assert found == [("treatment", None, "2"), ("treatment", None, "9")]


@pytest.mark.parametrize(
    "rates",
    [
        lambda arm, day, device: 0.1,
        lambda arm, day, device: 0.01 if day % 7 > 4 else 0.1,
        lambda arm, day, device: (0.01 if day % 7 > 4 else 0.1) * (6 if arm == "control" else 1),
        lambda arm, day, device: 0.0 if day == 6 else 0.1,
        lambda arm, day, device: 0.05 if arm == "control" and day == 6 else 0.1,
        lambda arm, day, device: 0.7 if arm == "control" and day == 0 else 0.03 + day % 2 / 500,
    ],
    ids=[
        "steady",
        "weekend dip",
        "weekend dip and a large lift",
        "both arms down",
        "half drop",
        "one-day spike",
    ],
)
def test_other_patterns_stay_quiet(rates):
    check = _run(MAP + ",stratum=device", _csv(rates))
    assert check["evidence"]["cells_checked"] > 0
    assert check["evidence"]["collapses"] == []
    assert check["status"] == "pass"


def test_days_with_too_few_conversions_are_not_checked():
    csv = _csv(lambda arm, day, device: 0.0 if arm == "control" and day == 6 else 0.1, n=40)
    check = _run(MAP, csv)
    evidence = check["evidence"]
    assert (evidence["cells_checked"], evidence["cells_not_checked"]) == (0, 28)
    assert check["status"] == "not_checked"


def _iso(day: int) -> str:
    return str(date(2026, 1, 28) + timedelta(days=day))


@pytest.mark.parametrize(
    "day_text", [_iso, lambda d: f"{_iso(d)}T23:59:59Z", lambda d: f"{_iso(d)} 08:00:00 UTC"]
)
def test_dates_and_timestamps_are_read_as_days(day_text):
    check = _run(MAP + ",stratum=device", _csv(_android_outage, day_text=day_text))
    [found] = check["evidence"]["collapses"]
    assert (found["first_day"], found["last_day"]) == ("2026-02-02", "2026-02-05")


def test_xlsx_dates_and_blank_dates(tmp_path):
    book = Workbook()
    sheet = book.active
    assert sheet is not None
    sheet.append(["user", "arm", "day", "converted"])
    for arm in ("control", "treatment"):
        for day in range(6):
            lost = arm == "control" and day == 3
            for i in range(300):
                converted = int(i < 90 and not lost)
                sheet.append([f"{arm}{day}-{i}", arm, datetime(2026, 3, 1 + day, 9), converted])
        sheet.append([f"{arm}-undated", arm, None, 1])
    path = tmp_path / "rows.xlsx"
    book.save(path)
    out = invoke_ok("inspect", path, "--columns", MAP)
    checks = {check["id"]: check for check in out["checks"]}
    assert checks["split_by_day"]["evidence"]["units_left_out"] == 2
    collapses = checks["one_arm_outcome_collapse"]["evidence"]["collapses"]
    assert [c["first_day"] for c in collapses] == ["2026-03-04"]


@pytest.mark.parametrize(
    ("bad", "message"),
    [
        ("03/01/2026", "row 2 has '03/01/2026'"),
        ("2026-02-30", "row 2 has '2026-02-30'"),
        ("1767225600", "row 2 has '1767225600'"),
        ("1.5", "row 2 has '1.5'"),
        ("2026-03-01", "mixes dates"),
    ],
)
def test_unreadable_dates_are_not_checked(bad, message):
    csv = _csv(n=10).replace("control,0,", f"control,{bad},", 1)
    check = _run(MAP, csv)
    assert check["status"] == "not_checked"
    assert message in check["summary"]


def test_revenue_uses_the_share_with_a_nonzero_outcome():
    check = _run(MAP + ",stratum=device", _csv(_android_outage, value="12.5"))
    assert [c["rate"] for c in check["evidence"]["collapses"]] == [0.003]


def _simulate(rng, *, arms, days, n, rates):
    arm = rng.integers(0, arms, n)
    day = rng.integers(0, days, n)
    hits = rng.random(n) < rates[arm, day]
    result = outcome_collapse_check(
        header="day",
        names=[str(i) for i in range(arms)],
        arms=arm,
        days=[str(i) for i in range(days)],
        day_codes=day,
        hits=hits,
    )
    return arm, day, hits, result


def test_flagged_and_checked_cells_match_scipy():
    rng = np.random.default_rng(859)
    n_flagged = n_unchecked = 0
    for _ in range(60):
        arms, days = int(rng.integers(2, 5)), int(rng.integers(2, 9))
        rates = rng.uniform(0.01, 0.2, days) * rng.uniform(0.5, 1.5, (arms, 1))
        rates = np.where(rng.random((arms, days)) < 0.15, rates * 0.1, rates)
        arm, day, hits, result = _simulate(rng, arms=arms, days=days, n=8000, rates=rates)
        checked, flagged = 0, set()
        threshold = 0.001 / (arms * days)
        for a in range(arms):
            for d in range(days):
                groups = [
                    (hits[rows].sum(), rows.sum())
                    for rows in (
                        (arm == a) & (day == d),
                        (arm == a) & (day != d),
                        (arm != a) & (day == d),
                        (arm != a) & (day != d),
                    )
                ]
                (x, n), (own_x, own_n), (rest_x, rest_n), (base_x, base_n) = groups
                expected = n * own_x / own_n
                share = expected / (expected + rest_n * base_x / base_n)

                def p_value(k, n=n, own_x=own_x, own_n=own_n, rest_x=rest_x, share=share):
                    fisher = stats.hypergeom.cdf(k, n + own_n, k + own_x, n)
                    return max(fisher, stats.binom.cdf(k, k + rest_x, share))

                checked += p_value(0) <= threshold
                own_rate, rest_rate = own_x / own_n, rest_x / rest_n
                predicted = min(own_rate, own_rate * rest_rate / (base_x / base_n), rest_rate)
                if x / n <= 0.2 * predicted and p_value(x) <= threshold:
                    flagged.add((str(a), d))
        found = {
            (c["variant"], d)
            for c in result["collapses"]
            for d in range(int(c["first_day"]), int(c["last_day"]) + 1)
        }
        assert found == flagged
        assert result["cells_checked"] == checked
        n_flagged += len(flagged)
        n_unchecked += arms * days - checked
    assert n_flagged > 50
    assert n_unchecked > 50


@pytest.mark.slow
def test_healthy_tests_with_weekday_effects_raise_no_false_alarm():
    rng = np.random.default_rng(859)
    week = np.where(np.arange(28) % 7 > 4, 0.15, 1.0)
    flagged = 0
    for i in range(400):
        lift = np.array([[1.0], [(1.0, 6.0, 1 / 6)[i % 3]]])
        rates = (0.11, 0.02)[i % 2] * week * lift
        flagged += bool(_simulate(rng, arms=2, days=28, n=60_000, rates=rates)[3]["collapses"])
    # At most 0.1% of healthy tests should be flagged; 3 or more of 400 has a chance below 1%.
    assert flagged <= 2
