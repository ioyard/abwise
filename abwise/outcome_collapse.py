"""Days on which one arm's outcomes all but vanish while the other arms' do not."""

from __future__ import annotations

import re
from datetime import date
from itertools import pairwise
from typing import Any

import numpy as np

from .frequentist import _falling_tail_sum, _log_binom_pmf, fisher_one_sided_p_value
from .table import NULL_TEXT, Column, Factor, parse_number, variant_name

COLLAPSE_ALPHA = 0.001
MAX_RATE_RATIO = 0.2
MAX_DAYS = 3_660
_MAX_DAY_NUMBER = 99_999_999
_ISO_DAY = re.compile(r"([0-9]{4}-[0-9]{2}-[0-9]{2})(?:[T ].*)?")


def _day(value: Any) -> date | int | None:
    text = variant_name(value)
    iso = _ISO_DAY.fullmatch(text)
    if iso is not None:
        try:
            return date.fromisoformat(iso[1])
        except ValueError:
            return None
    number = parse_number(text)
    if number is None or abs(number) > _MAX_DAY_NUMBER or number != int(number):
        return None
    return int(number)


def read_days(
    column: Column, header: str, row_numbers: np.ndarray, role: str = "exposed_at"
) -> tuple[list[str], np.ndarray]:
    """The distinct days in order, and each row's index into them (-1 for a blank cell)."""
    factor = (
        column if isinstance(column, Factor) else Factor.from_values(column.cells(), typed=False)
    )
    parsed: list[date | int | None] = []
    for code, value in enumerate(factor.distinct):
        text = variant_name(value)
        day = _day(value)
        if day is None and text and text.lower() not in NULL_TEXT:
            row = row_numbers[int(np.argmax(factor.codes == code))]
            raise ValueError(
                f"Column '{header}' ({role}) must hold dates such as 2026-03-01, timestamps "
                f"that start with one, or whole day numbers such as 14; row {row} has {text!r}."
            )
        parsed.append(day)
    dates = {day for day in parsed if isinstance(day, date)}
    numbers = {day for day in parsed if isinstance(day, int)}
    if dates and numbers:
        raise ValueError(
            f"Column '{header}' ({role}) mixes dates such as {min(dates)} with day numbers "
            f"such as {min(numbers)}; use one form."
        )
    days: list[Any] = sorted(dates or numbers)
    if len(days) > MAX_DAYS:
        raise ValueError(
            f"Column '{header}' ({role}) holds {len(days):,} different days, over the "
            f"{MAX_DAYS:,} limit. Map a column of dates or day numbers."
        )
    index = {day: i for i, day in enumerate(days)}
    lookup = np.array([-1 if day is None else index[day] for day in parsed], dtype=np.int64)
    return [str(day) for day in days], lookup[factor.codes]


def _same_day_p_value(
    x: int, n: int, rest_x: int, rest_n: int, normal_rate: float, rest_normal_rate: float
) -> float:
    """P(at most ``x`` hits in the arm), had the day moved every arm's normal rate alike.

    Given the day's hits, the arm's count is then Binomial with its expected share of them. A
    count of units, not events, is less variable than that, so the p-value is conservative.
    """
    expected, rest_expected = n * normal_rate, rest_n * rest_normal_rate
    q = expected / (expected + rest_expected)
    hits = x + rest_x
    if x >= hits * q:
        return 1.0
    return _falling_tail_sum(lambda k: _log_binom_pmf(k, hits, q, 1.0 - q), x, 0, -1)


def _collapsed_cells(
    visitors: np.ndarray, hits: np.ndarray, threshold: float
) -> tuple[np.ndarray, np.ndarray]:
    """Which (arm, day) cells could be flagged, and which are.

    A flagged cell is significantly below both the arm's other days (Fisher's exact test) and
    what the other arms predict for that day, and keeps at most ``MAX_RATE_RATIO`` of either and
    of the other arms' own rate that day. A cell could be flagged when no hits at all would have
    been significant.
    """
    checked = np.zeros(visitors.shape, dtype=bool)
    collapsed = np.zeros(visitors.shape, dtype=bool)
    arm_n, arm_x = visitors.sum(axis=1), hits.sum(axis=1)
    day_n, day_x = visitors.sum(axis=0), hits.sum(axis=0)
    total_n, total_x = int(arm_n.sum()), int(arm_x.sum())
    for arm, day in np.argwhere(visitors > 0).tolist():
        n, x = int(visitors[arm, day]), int(hits[arm, day])
        own_n, own_x = int(arm_n[arm]) - n, int(arm_x[arm]) - x
        rest_n, rest_x = int(day_n[day]) - n, int(day_x[day]) - x
        base_n, base_x = total_n - n - own_n - rest_n, total_x - x - own_x - rest_x
        if not (own_x and rest_x and base_x):
            continue
        own_rate, base_rate = own_x / own_n, base_x / base_n
        p_values = [
            max(
                fisher_one_sided_p_value(own_x, own_n, count, n, higher=False),
                _same_day_p_value(count, n, rest_x, rest_n, own_rate, base_rate),
            )
            for count in (0, x)
        ]
        checked[arm, day] = p_values[0] <= threshold
        rest_rate = rest_x / rest_n
        reference = min(own_rate, own_rate * rest_rate / base_rate, rest_rate)
        collapsed[arm, day] = x / n <= MAX_RATE_RATIO * reference and p_values[1] <= threshold
    return checked, collapsed


def _runs(days: np.ndarray) -> list[slice]:
    """The unbroken runs of true values."""
    edges = np.flatnonzero(np.diff(np.concatenate(([False], days, [False])).astype(np.int8)))
    return [slice(int(a), int(b)) for a, b in list(pairwise(edges.tolist()))[::2]]


def _not_covered(n_checked: int, strata: list[str] | None, unchecked: list[str]) -> str | None:
    if not n_checked:
        return "No arm-day had enough outcomes to check."
    if strata is None:
        return (
            "Only all rows together were checked. A collapse confined to one segment, such as one "
            "platform, would not show. Map stratum= to check segments."
        )
    if not unchecked:
        return None
    more = len(unchecked) - 3
    names = ", ".join(unchecked[:3]) + (f" and {more:,} more" if more > 0 else "")
    return (
        f"In {len(unchecked):,} of {len(strata):,} strata ({names}) no arm-day had enough outcomes "
        "to check. A collapse confined to them would not show."
    )


def outcome_collapse_check(
    *,
    header: str,
    names: list[str],
    arms: np.ndarray,
    days: list[str],
    day_codes: np.ndarray,
    hits: np.ndarray,
    stratum_header: str | None = None,
    strata: tuple[list[str], np.ndarray] | None = None,
) -> dict[str, Any]:
    """Check every arm and day, over all rows and then within each stratum."""
    dated = day_codes >= 0
    n_days = len(days)
    shape = (len(names), n_days)
    cells = arms[dated].astype(np.int64) * n_days + day_codes[dated]
    dated_hits = hits[dated]

    def table(rows: np.ndarray | slice) -> tuple[np.ndarray, np.ndarray]:
        size = len(names) * n_days
        n = np.bincount(cells[rows], minlength=size).reshape(shape)
        x = np.bincount(cells[rows][dated_hits[rows]], minlength=size).reshape(shape)
        return n, x

    tables: list[tuple[str | None, np.ndarray, np.ndarray]] = [(None, *table(slice(None)))]
    if strata is not None:
        stratum_codes = strata[1][dated]
        tables += [(name, *table(stratum_codes == i)) for i, name in enumerate(strata[0])]

    n_cells = sum(int(np.count_nonzero(n)) for _, n, _ in tables)
    n_checked = 0
    unchecked_strata: list[str] = []
    pooled = np.zeros(shape, dtype=bool)
    collapses: list[dict[str, Any]] = []
    for stratum, n, x in tables:
        checked, collapsed = _collapsed_cells(n, x, COLLAPSE_ALPHA / max(1, n_cells))
        n_checked += int(np.count_nonzero(checked))
        if stratum is None:
            pooled = collapsed
        else:
            if not checked.any():
                unchecked_strata.append(stratum)
            collapsed &= ~pooled
        for arm, name in enumerate(names):
            others = np.arange(len(names)) != arm
            normal = ~(collapsed[arm] | pooled[arm])
            for run in _runs(collapsed[arm]):
                groups = {
                    "": (n[arm, run], x[arm, run]),
                    "other_arms_": (n[others, run], x[others, run]),
                    "other_days_": (n[arm, normal], x[arm, normal]),
                }
                entry: dict[str, Any] = {
                    "variant": name,
                    "stratum": stratum,
                    "first_day": days[run.start],
                    "last_day": days[run.stop - 1],
                }
                for prefix, (group_n, group_x) in groups.items():
                    visitors = int(group_n.sum())
                    entry[f"{prefix}visitors"] = visitors
                    entry[f"{prefix}rate"] = int(group_x.sum()) / visitors if visitors else None
                collapses.append(entry)
    return {
        "date_column": header,
        "stratum_column": stratum_header,
        "cells_checked": n_checked,
        "cells_not_checked": n_cells - n_checked,
        "not_covered": _not_covered(
            n_checked, None if strata is None else strata[0], unchecked_strata
        ),
        "undated_rows": int(np.count_nonzero(~dated)),
        "max_rate_ratio": MAX_RATE_RATIO,
        "p_value_threshold": COLLAPSE_ALPHA / max(1, n_cells),
        "collapses": collapses,
    }
