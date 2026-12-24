"""`--columns exposed_at=HEADER` flags days on which one arm's outcomes nearly vanish."""

from __future__ import annotations

from datetime import date, datetime, timedelta

import numpy as np
import pytest
from conftest import invoke_fails, invoke_ok, run_cli
from openpyxl import Workbook
from scipy import stats
from test_schema import validate_json_schema

from abwise.outcome_collapse import outcome_collapse_check
from abwise.schemas import get_schema

FLAG = "one_arm_outcome_collapse"
MAP = "variant=arm,outcome=converted,exposed_at=day"
ANALYZE = ("analyze", "-", "--no-config", "--method", "fixed")

# Every arm-day-device cell has 1,000 rows and a rate of 10%, unless ``rates`` says otherwise.
DAYS = range(14)
DEVICES = ("ios", "android")


def _csv(rates=lambda arm, day, device: 0.1, *, day_text=str, n=1000, value="1") -> str:
    rows = ["arm,day,device,converted"]
    for arm in ("control", "treatment"):
        for day in DAYS:
            for device in DEVICES:
                hits = round(n * rates(arm, day, device))
                rows += [f"{arm},{day_text(day)},{device},{value}"] * hits
                rows += [f"{arm},{day_text(day)},{device},0"] * (n - hits)
    return "\n".join(rows) + "\n"


def _android_outage(arm, day, device):
    lost = arm == "control" and device == "android" and 5 <= day <= 8
    return 0.003 if lost else 0.1


def _check(out):
    return out["analysis_settings"]["input_interpretation"]["outcome_collapse_check"]


def test_an_outage_in_one_segment_is_located_without_changing_the_verdict(tmp_path):
    csv = _csv(_android_outage)
    report = tmp_path / "report.md"
    args = (*ANALYZE, "--recommend", "--columns")
    out = invoke_ok(*args, MAP + ",stratum=device", "--report", report, stdin=csv)
    validate_json_schema(out, get_schema("analyze-output"))

    assert FLAG in out["risk_flags"]
    assert FLAG not in out["not_checked"]
    assert out["recommendation"]["action"] == "ship_treatment"
    assert FLAG in out["recommendation"]["risk_flags"]
    assert _check(out)["collapses"] == [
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
    assert "for `control` in stratum `android` from 5 to 8: 0.300% of 4,000" in report.read_text()

    without = invoke_ok(*args, "variant=arm,outcome=converted,stratum=device", stdin=csv)
    assert FLAG in without["not_checked"]
    for key in ("comparisons", "srm"):
        assert without[key] == out[key]
    for key in ("action", "rationale", "next_best_action"):
        assert without["recommendation"][key] == out["recommendation"][key]

    validation = invoke_ok(
        *ANALYZE, "--validate-only", "--columns", MAP + ",stratum=device", stdin=csv
    )
    validate_json_schema(validation, get_schema("validate-output"))
    assert FLAG in validation["risk_flags"]
    assert validation["outcome_collapse_check"] == _check(out)


def test_without_a_stratum_an_unseen_outage_stays_in_not_checked(tmp_path):
    report = tmp_path / "report.md"
    args = (*ANALYZE, "--columns", MAP)
    csv = _csv(_android_outage)
    out = invoke_ok(*args, "--recommend", "--report", report, stdin=csv)
    assert out["recommendation"]["action"] == "ship_treatment"
    assert FLAG not in out["risk_flags"]
    assert FLAG in out["not_checked"]
    assert FLAG in invoke_ok(*args, "--validate-only", stdin=csv)["not_checked"]
    assert "Map stratum=" in _check(out)["not_covered"]
    assert _check(out)["not_covered"] in report.read_text()


def test_strata_too_small_to_check_stay_in_not_checked():
    rng = np.random.default_rng(859)
    n = 60_000
    arm, day, country = rng.integers(0, 2, n), rng.integers(0, 14, n), rng.integers(0, 13, n)
    # Country 12 takes a third of the users, so it can be checked. The others cannot.
    country = np.where(rng.random(n) < 0.3, 12, country)
    lost = (arm == 0) & (country < 4) & (day >= 5) & (day < 9)
    converted = rng.random(n) < np.where(lost, 0.0, 0.05)
    names = np.array(["control", "treatment"])
    rows = zip(names[arm], day, country, converted.astype(int), strict=True)
    csv = "arm,day,country,converted\n" + "".join(f"{a},{d},c{c:02d},{y}\n" for a, d, c, y in rows)
    out = invoke_ok(*ANALYZE, "--columns", MAP + ",stratum=country", stdin=csv)
    assert FLAG not in out["risk_flags"]
    assert FLAG in out["not_checked"]
    assert "In 12 of 13 strata (" in _check(out)["not_covered"]
    assert " and 9 more) no arm-day had enough outcomes" in _check(out)["not_covered"]


def test_a_flagged_collapse_is_not_also_listed_as_not_checked():
    csv = _csv(lambda arm, day, device: 0.0 if arm == "control" and day == 6 else 0.1)
    out = invoke_ok(*ANALYZE, "--columns", MAP, stdin=csv)
    assert FLAG in out["risk_flags"]
    assert FLAG not in out["not_checked"]


def test_a_suggested_mapping_keeps_the_date():
    rows = "".join(
        f"{i},{('control', 'treatment')[i % 2]},{i % 14},{int(i % 9 == 0)}\n" for i in range(400)
    )
    columns = "variant=arm,visitors=user_id,conversions=converted,exposed_at=day"
    res = run_cli(*ANALYZE, "--columns", columns, stdin="user_id,arm,day,converted\n" + rows)
    assert res.exit_code == 2
    hint = res.stderr.rsplit("--columns ", 1)[1]
    assert set(hint.strip().split(",")) == {
        "unit=user_id",
        "variant=arm",
        "outcome=converted",
        "exposed_at=day",
    }


def test_an_outage_over_all_rows_is_listed_once():
    csv = _csv(lambda arm, day, device: 0.0 if arm == "treatment" and day in (2, 9) else 0.1)
    out = invoke_ok(*ANALYZE, "--columns", MAP + ",stratum=device", stdin=csv)
    found = [(c["variant"], c["stratum"], c["first_day"]) for c in _check(out)["collapses"]]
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
    out = invoke_ok(*ANALYZE, "--columns", MAP + ",stratum=device", stdin=_csv(rates))
    assert _check(out)["cells_checked"] > 0
    assert _check(out)["collapses"] == []
    assert FLAG not in out["risk_flags"] + out["not_checked"]


def test_days_with_too_few_conversions_are_not_checked():
    csv = _csv(lambda arm, day, device: 0.0 if arm == "control" and day == 6 else 0.1, n=40)
    out = invoke_ok(*ANALYZE, "--columns", MAP, stdin=csv)
    assert (_check(out)["cells_checked"], _check(out)["cells_not_checked"]) == (0, 28)
    assert FLAG in out["not_checked"]
    assert FLAG not in out["risk_flags"]


def _iso(day: int) -> str:
    return str(date(2026, 1, 28) + timedelta(days=day))


@pytest.mark.parametrize(
    "day_text", [_iso, lambda d: f"{_iso(d)}T23:59:59Z", lambda d: f"{_iso(d)} 08:00:00 UTC"]
)
def test_dates_and_timestamps_are_read_as_days(day_text):
    out = invoke_ok(
        *ANALYZE,
        "--columns",
        MAP + ",stratum=device",
        stdin=_csv(_android_outage, day_text=day_text),
    )
    [found] = _check(out)["collapses"]
    assert (found["first_day"], found["last_day"]) == ("2026-02-02", "2026-02-05")


def test_xlsx_dates_and_blank_dates(tmp_path):
    book = Workbook()
    sheet = book.active
    assert sheet is not None
    sheet.append(["arm", "day", "converted"])
    for arm in ("control", "treatment"):
        for day in range(6):
            lost = arm == "control" and day == 3
            for i in range(300):
                sheet.append([arm, datetime(2026, 3, 1 + day, 9), int(i < 90 and not lost)])
        sheet.append([arm, None, 1])
    path = tmp_path / "rows.xlsx"
    book.save(path)
    out = invoke_ok(
        "analyze", path, "--no-config", "--method", "fixed", "--columns", MAP, "--recommend"
    )
    assert _check(out)["undated_rows"] == 2
    assert [c["first_day"] for c in _check(out)["collapses"]] == ["2026-03-04"]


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
def test_unreadable_dates_are_rejected(bad, message):
    csv = _csv(n=10).replace("control,0,", f"control,{bad},", 1)
    invoke_fails(run_cli(*ANALYZE, "--columns", MAP, stdin=csv), 1, message)


def test_aggregated_rows_have_no_exposure_date():
    csv = "arm,n,x,day\ncontrol,100,10,1\ntreatment,100,12,1\n"
    res = run_cli(
        *ANALYZE, "--columns", "variant=arm,visitors=n,conversions=x,exposed_at=day", stdin=csv
    )
    invoke_fails(res, 2, "exposed_at=")


def test_revenue_and_ratio_rows_use_the_share_with_a_nonzero_outcome():
    revenue = _csv(_android_outage, value="12.5")
    out = invoke_ok(*ANALYZE, "--columns", MAP + ",stratum=device", stdin=revenue)
    assert out["comparisons"][0]["metric"] == "arpu"
    assert [c["rate"] for c in _check(out)["collapses"]] == [0.003]

    head, *rows = revenue.splitlines()
    ratio = "\n".join([f"{head},sessions", *(f"{row},{1 + i % 3}" for i, row in enumerate(rows))])
    columns = "variant=arm,numerator=converted,denominator=sessions,exposed_at=day,stratum=device"
    out = invoke_ok(*ANALYZE, "--columns", columns, stdin=ratio)
    assert out["comparisons"][0]["metric"] == "ratio"
    assert [c["rate"] for c in _check(out)["collapses"]] == [0.003]


def test_the_flag_does_not_fail_an_aa_check():
    csv = _csv(lambda arm, day, device: 0.0 if day == (3 if arm == "control" else 10) else 0.1)
    out = invoke_ok(*ANALYZE, "--aa", "--columns", MAP, stdin=csv)
    assert FLAG in out["risk_flags"]
    assert out["aa_check"]["passed"] is True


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
