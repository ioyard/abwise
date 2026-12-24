"""Data checks for a raw export behind ``abwise inspect``: no method and no inference."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from functools import cached_property
from statistics import NormalDist
from typing import Any

import numpy as np

from .connectors import columns_value, suggested_export_columns
from .frequentist import _falling_tail_sum, _log_binom_pmf, fisher_exact_p_value
from .models import MAX_UNMAPPED_COLUMNS, SCHEMA_VERSION
from .outcome_collapse import _ISO_DAY, outcome_collapse_check, read_days
from .table import NULL_TEXT, Column, Factor, Table, parse_number, select_headers, variant_name

ROLES = {
    "unit": "the id of the randomized unit, such as a user id",
    "variant": "the arm",
    "exposed_at": "the date each unit was first exposed",
    "event_at": "the date of the event in each row",
    "outcome": "the metric's value in each row",
    "stratum": "a segment, such as platform",
}
FALSE_ALARM_RATE = 0.001
MAX_ARMS = 50
MAX_STRATA = 100
PARTIAL_DAY_SHARE = 0.5
_WEEK = 7
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_LOCAL_EPOCH = datetime(1970, 1, 1)


class NotChecked(Exception):
    """Why a check could not run, and what would let it."""

    def __init__(self, summary: str, fix: str, evidence: dict[str, Any] | None = None) -> None:
        super().__init__(summary)
        self.fix = fix
        self.evidence = evidence


@dataclass(frozen=True)
class Finding:
    status: str
    summary: str
    evidence: dict[str, Any]
    fix: str | None = None


def _codes(column: Column) -> tuple[list[str], np.ndarray]:
    """The distinct texts, and each cell's index into them (-1 for a blank or null cell)."""
    factor = (
        column if isinstance(column, Factor) else Factor.from_values(column.cells(), typed=False)
    )
    texts = [variant_name(value) for value in factor.distinct]
    texts = ["" if text.lower() in NULL_TEXT else text for text in texts]
    index = {text: i for i, text in enumerate(dict.fromkeys(filter(None, texts)))}
    lookup = np.fromiter((index.get(t, -1) for t in texts), dtype=np.int64, count=len(texts))
    return list(index), lookup[factor.codes]


def _times(column: Column) -> tuple[np.ndarray, bool] | None:
    """Each cell's time and whether it has a UTC offset; None unless the column holds times.

    Whole seconds, since one column may be cut to seconds while the other keeps milliseconds.
    """
    if not isinstance(column, Factor):
        return None
    seconds = np.full(len(column.distinct), np.nan)
    offsets: set[bool] = set()
    midnight = True
    for i, value in enumerate(column.distinct):
        text = variant_name(value)
        if not text or text.lower() in NULL_TEXT:
            continue
        try:
            moment = datetime.fromisoformat(text[:-4] + "Z" if text.endswith(" UTC") else text)
        except ValueError:
            return None
        has_offset = moment.tzinfo is not None
        offsets.add(has_offset)
        midnight = midnight and moment.time() == time()
        seconds[i] = (moment - (_EPOCH if has_offset else _LOCAL_EPOCH)) // timedelta(seconds=1)
    # Exports write a plain date as midnight, so a column of midnights holds days, not times.
    if midnight or len(offsets) != 1:
        return None
    return seconds[column.codes], offsets.pop()


@dataclass(frozen=True)
class Dates:
    header: str
    days: list[str]
    codes: np.ndarray
    times: tuple[np.ndarray, bool] | None

    @property
    def numbered(self) -> bool:
        """Whether the days are plain day numbers, such as 14, rather than dates."""
        return self.days[0].count("-") < 2

    @property
    def calendar(self) -> np.ndarray:
        """Each distinct day as a number, so that consecutive days differ by 1."""
        return np.array(
            [int(d) if self.numbered else date.fromisoformat(d).toordinal() for d in self.days]
        )


class Export:
    """A raw table, its column roles, and the units in it."""

    def __init__(self, table: Table, roles: Mapping[str, str]) -> None:
        self.table = table
        headers = list(table.columns)
        keys = [headers[i] for i in select_headers(headers, roles)]
        self.roles = dict(roles)
        self.columns = {role: table.columns[key] for role, key in zip(roles, keys, strict=True)}
        self.unmapped = [h.strip() for h in headers if h.strip() and h not in keys]
        self.dates: dict[str, Dates] = {}
        self._unreadable: dict[str, str] = {}
        for role in ("exposed_at", "event_at"):
            if role in roles:
                self._read_dates(role)

    def _read_dates(self, role: str) -> None:
        header, column = self.roles[role], self.columns[role]
        try:
            days, codes = read_days(column, header, self.table.row_numbers, role)
        except ValueError as exc:
            self._unreadable[role] = str(exc)
            return
        if days:
            self.dates[role] = Dates(header, days, codes, _times(column))
        else:
            self._unreadable[role] = f"Column '{header}' ({role}) is blank in every row."

    def need(self, *roles: str) -> None:
        """Raise ``NotChecked`` unless every role is mapped to a column that can be read."""
        missing = [role for role in roles if role not in self.roles]
        if missing:
            likely = suggested_export_columns(self.unmapped)
            wanted = [
                f"{role}= to {ROLES[role]}"
                + (f" (perhaps {likely[role]!r})" if role in likely else "")
                for role in missing
            ]
            raise NotChecked(
                f"No column is mapped as {' or '.join(missing)}.",
                f"With --columns, map {' and '.join(wanted)}.",
            )
        for role in roles:
            if role in self._unreadable:
                raise NotChecked(
                    self._unreadable[role], f"Fix the column, or map another one as {role}=."
                )
        if "unit" in roles and not self.unit_names:
            raise NotChecked(
                f"Column '{self.roles['unit']}' (unit) is blank in every row.",
                "Export the unit ids.",
            )
        if "variant" in roles and len(self.arm_names) < 2:
            raise NotChecked(
                f"Column '{self.roles['variant']}' (variant) holds fewer than 2 arms.",
                "Export the rows of every arm.",
            )

    @cached_property
    def _unit_factor(self) -> tuple[list[str], np.ndarray]:
        return _codes(self.columns["unit"])

    @property
    def unit_names(self) -> list[str]:
        return self._unit_factor[0]

    @property
    def units(self) -> np.ndarray:
        """Each row's unit, or -1."""
        return self._unit_factor[1]

    @cached_property
    def _arm_factor(self) -> tuple[list[str], np.ndarray]:
        names, codes = _codes(self.columns["variant"])
        if len(names) > MAX_ARMS:
            raise ValueError(
                f"Column '{self.roles['variant']}' (variant) holds {len(names):,} different "
                f"values, over the {MAX_ARMS} limit. Map the column that names the arm."
            )
        return names, codes

    @property
    def arm_names(self) -> list[str]:
        return self._arm_factor[0]

    def per_unit_min(self, values: np.ndarray, rows: np.ndarray) -> np.ndarray:
        """The smallest value over each unit's ``rows``; the dtype's largest for a unit with none."""
        top = np.inf if values.dtype.kind == "f" else np.iinfo(values.dtype).max
        smallest = np.full(len(self.unit_names), top, dtype=values.dtype)
        np.minimum.at(smallest, self.units[rows], values[rows])
        return smallest

    @cached_property
    def unit_arms(self) -> np.ndarray:
        """Each unit's arm: -1 when it has none, -2 when its rows name more than one."""
        arms = self._arm_factor[1]
        rows = (self.units >= 0) & (arms >= 0)
        lowest, highest = self.per_unit_min(arms, rows), -self.per_unit_min(-arms, rows)
        result = np.where(lowest == highest, lowest, -2)
        result[lowest == np.iinfo(arms.dtype).max] = -1
        return result

    @cached_property
    def unit_days(self) -> np.ndarray:
        """The day of each unit's first exposure, or -1."""
        codes = self.dates["exposed_at"].codes
        days = self.per_unit_min(codes, (self.units >= 0) & (codes >= 0))
        return np.where(days == np.iinfo(days.dtype).max, -1, days)

    @cached_property
    def early_rows(self) -> tuple[np.ndarray, np.ndarray, str]:
        """Rows with an event and a known first exposure, those dated before it, and how compared."""
        exposed, event = self.dates["exposed_at"], self.dates["event_at"]
        if exposed.numbered != event.numbered:
            raise NotChecked(
                f"Columns '{exposed.header}' and '{event.header}' mix dates with day numbers.",
                "Export both as dates.",
            )
        known = self.units >= 0
        if exposed.times and event.times and exposed.times[1] == event.times[1]:
            compared_by = "time"
            exposed_values, event_values = exposed.times[0], event.times[0]
            exposed_rows, event_rows = ~np.isnan(exposed_values), ~np.isnan(event_values)
        else:
            compared_by = "day"
            exposed_values = np.append(exposed.calendar, 0)[exposed.codes].astype(float)
            event_values = np.append(event.calendar, 0)[event.codes].astype(float)
            exposed_rows, event_rows = exposed.codes >= 0, event.codes >= 0
        first = np.append(self.per_unit_min(exposed_values, known & exposed_rows), np.inf)
        first = first[self.units]
        compared = known & event_rows & np.isfinite(first)
        early = np.zeros_like(compared)
        early[compared] = event_values[compared] < first[compared]
        return compared, early, compared_by

    def summary(self) -> dict[str, Any]:
        has_unit, has_arm = "unit" in self.roles, "variant" in self.roles
        both = has_unit and has_arm
        return {
            "rows": self.table.n_rows,
            "units": len(self.unit_names) if has_unit else None,
            "units_by_arm": (
                dict(
                    zip(
                        self.arm_names,
                        np.bincount(
                            self.unit_arms[self.unit_arms >= 0], minlength=len(self.arm_names)
                        ).tolist(),
                        strict=True,
                    )
                )
                if both
                else None
            ),
            "units_in_two_arms": int(np.count_nonzero(self.unit_arms == -2)) if both else None,
            "rows_without_unit": int(np.count_nonzero(self.units < 0)) if has_unit else None,
            "rows_without_arm": (
                int(np.count_nonzero(self._arm_factor[1] < 0)) if has_arm else None
            ),
        }


def _plural(n: int, noun: str) -> str:
    return f"{n:,} {noun}{'' if n == 1 else 's'}"


def check_grain(export: Export) -> Finding:
    export.need("unit")
    units = export.units[export.units >= 0]
    rows = np.bincount(units)
    n_units, several = len(rows), int(np.count_nonzero(rows > 1))
    evidence = {
        "rows_are": "one_per_unit",
        "units_with_several_rows": several,
        "most_rows_for_a_unit": int(rows.max()),
    }
    if not several:
        return Finding("pass", f"Each of the {_plural(n_units, 'unit')} has one row.", evidence)
    dates = export.dates.get("event_at") or export.dates.get("exposed_at")
    what = "one row per event"
    evidence["rows_are"] = "several_per_unit"
    if dates is not None and (dates.codes[export.units >= 0] >= 0).all():
        days = units * len(dates.days) + dates.codes[export.units >= 0]
        if np.unique(days).size == days.size:
            evidence["rows_are"], what = "one_per_unit_and_day", "one row per unit and day"
    return Finding(
        "warn",
        f"{several:,} of {_plural(n_units, 'unit')} have more than one row, as in an export with "
        f"{what}. analyze would read the {units.size:,} rows as {units.size:,} units.",
        evidence,
        "Before abwise analyze, aggregate to one row per unit, keeping units with no outcome. "
        "Then map unit= so analyze checks it.",
    )


def _row_values(column: Column) -> np.ndarray:
    if isinstance(column, Factor):
        return column.codes.astype(np.int64)
    return np.unique(column.values, return_inverse=True)[1].astype(np.int64)


def _copied_rows(export: Export) -> tuple[np.ndarray, np.ndarray]:
    """Rows of a unit that another row repeats in every column, and which copies belong together."""
    rows = np.flatnonzero(export.units >= 0)
    keys = export.units[rows]
    for column in export.table.columns.values():
        if column is not export.columns["unit"]:
            values = _row_values(column)[rows]
            keys = keys * (int(values.max(initial=0)) + 1) + values
        _, keys, counts = np.unique(keys, return_inverse=True, return_counts=True)
        copied = counts[keys] > 1
        rows, keys = rows[copied], keys[copied]
    return rows, keys


def check_repeated_rows(export: Export) -> Finding:
    export.need("unit")
    rows, keys = _copied_rows(export)
    copies = np.unique(keys, return_counts=True)[1]
    extra = int(rows.size - copies.size)
    affected = int(np.unique(export.units[rows]).size)
    evidence = {
        "repeated_rows": extra,
        "units_affected": affected,
        "most_copies_of_a_row": int(copies.max(initial=1)),
        "example_rows": export.table.row_numbers[rows[keys == keys[:1]]][:5].tolist(),
    }
    if not extra:
        return Finding("pass", "No row is an exact copy of another.", evidence)
    event = export.dates.get("event_at")
    genuine = (
        ""
        if event is not None and event.times
        else " Without a time or an id per event, two real events can also look the same."
    )
    return Finding(
        "warn",
        f"{_plural(extra, 'row')} in {_plural(affected, 'unit')} "
        f"{'is an exact copy' if extra == 1 else 'are exact copies'} of another row, the usual "
        f"sign of a join that repeats rows. Sums and counts would be too high.{genuine}",
        evidence,
        "Check the keys of each join in the query. Remove the copies unless they are real events.",
    )


def check_events_before_exposure(export: Export) -> Finding:
    export.need("unit", "exposed_at", "event_at")
    compared, early, compared_by = export.early_rows
    dated = export.dates["event_at"].codes >= 0
    n_compared, n_early = int(np.count_nonzero(compared)), int(np.count_nonzero(early))
    not_compared = int(np.count_nonzero(dated & ~compared))
    early_units = np.unique(export.units[early])
    by_arm = None
    if "variant" in export.roles:
        arms = export.unit_arms
        by_arm = [
            {
                "variant": name,
                "units": int(np.count_nonzero(arms == i)),
                "units_with_early_events": int(np.count_nonzero(arms[early_units] == i)),
            }
            for i, name in enumerate(export.arm_names)
        ]
    evidence = {
        "compared_by": compared_by,
        "events_compared": n_compared,
        "events_not_compared": not_compared,
        "events_before_exposure": n_early,
        "units_affected": int(early_units.size),
        "by_arm": by_arm,
    }
    if not n_compared:
        raise NotChecked(
            "No dated event belongs to a unit with an exposure date.",
            "Export the first exposure date of every unit next to its events.",
            evidence,
        )
    rest = (
        f" {_plural(not_compared, 'more event')} had no unit or no exposure date to compare with."
        if not_compared
        else ""
    )
    if not n_early:
        same_day = "" if compared_by == "time" else ", comparing days only"
        return Finding(
            "pass",
            f"None of {_plural(n_compared, 'event')} is dated before its unit's first exposure"
            f"{same_day}.{rest}",
            evidence,
        )
    return Finding(
        "fail",
        f"{n_early:,} of {_plural(n_compared, 'event')}, from {_plural(early_units.size, 'unit')}, "
        f"{'is' if n_early == 1 else 'are'} dated before the unit's first exposure. The "
        f"experiment cannot have caused them.{rest}",
        evidence,
        "Check that both columns use one time zone and that exposed_at is the first exposure. "
        "Then count only events from the first exposure on, in every arm.",
    )


def _share_g(x: np.ndarray, n: np.ndarray, total_x: np.ndarray, total_n: int) -> np.ndarray:
    """The likelihood-ratio statistic of each 2x2 table: ``x`` of ``n`` against all the rest."""

    def term(observed: np.ndarray, expected: np.ndarray) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(observed > 0, observed * np.log(observed / expected), 0.0)

    share = total_x / total_n
    rest_x, rest_n = total_x - x, total_n - n
    return 2.0 * (
        term(x, n * share)
        + term(n - x, n * (1 - share))
        + term(rest_x, rest_n * share)
        + term(rest_n - rest_x, rest_n * (1 - share))
    )


def _tested_arms(n_arms: int) -> range:
    return range(1 if n_arms == 2 else n_arms)


def _smallest_p(inside: np.ndarray, outside: np.ndarray) -> float:
    """The smallest two-sided Fisher p-value over the arms, each against all the others."""
    n_in, n_out = int(inside.sum()), int(outside.sum())
    return min(
        fisher_exact_p_value(int(outside[a]), n_out, int(inside[a]), n_in)
        for a in _tested_arms(len(inside))
    )


def _odd_range(counts: np.ndarray) -> tuple[int, int]:
    """The run of days whose split differs most from the other days'."""
    n_days = len(counts)
    before = np.vstack([np.zeros(counts.shape[1]), np.cumsum(counts, axis=0)])
    best, found = -1.0, (0, 1)
    for start in range(n_days):
        stops = np.arange(start + 1, n_days + (start > 0))
        x = before[stops] - before[start]
        n = x.sum(axis=1, keepdims=True)
        g = _share_g(x, n, before[-1], int(before[-1].sum())).max(axis=1)
        i = int(np.argmax(g)) if g.size else 0
        if g.size and g[i] > best:
            best, found = float(g[i]), (start, int(stops[i]))
    return found


def split_threshold(n_days: int, n_arms: int) -> float:
    """Bonferroni over every run of days and every arm tested in it."""
    runs = n_days * (n_days + 1) // 2 - 1
    return FALSE_ALARM_RATE / (runs * len(_tested_arms(n_arms)))


def split_phases(counts: np.ndarray) -> list[tuple[int, int]]:
    """Cut the days (rows of ``counts``) into runs that each hold one steady split.

    Any run of days is a candidate, and the exact p-value of the one picked is held to a cutoff
    corrected for all of them. So a steady split is cut in at most ``FALSE_ALARM_RATE`` of tests.
    """
    threshold = split_threshold(*counts.shape)
    todo, phases = [(0, len(counts))], []
    while todo:
        lo, hi = todo.pop()
        if hi - lo > 1:
            start, stop = _odd_range(counts[lo:hi])
            start, stop = lo + start, lo + stop
            inside = counts[start:stop].sum(axis=0)
            if _smallest_p(inside, counts[lo:hi].sum(axis=0) - inside) <= threshold:
                todo += [r for r in ((lo, start), (start, stop), (stop, hi)) if r[0] < r[1]]
                continue
        phases.append((lo, hi))
    phases.sort()
    while len(phases) > 1:
        totals = [counts[lo:hi].sum(axis=0) for lo, hi in phases]
        p_values = [_smallest_p(b, a) for a, b in zip(totals, totals[1:], strict=False)]
        i = int(np.argmax(p_values))
        if p_values[i] <= threshold:
            break
        phases[i : i + 2] = [(phases[i][0], phases[i + 1][1])]
    return phases


def _is_ramp(totals: list[np.ndarray], threshold: float) -> bool:
    """Whether no arm's share goes both up and down from one phase to the next."""
    for arm in range(len(totals[0])):
        directions = set()
        for a, b in zip(totals, totals[1:], strict=False):
            n_a, n_b = int(a.sum()), int(b.sum())
            if fisher_exact_p_value(int(a[arm]), n_a, int(b[arm]), n_b) <= threshold:
                directions.add(b[arm] * n_a > a[arm] * n_b)
        if len(directions) > 1:
            return False
    return True


def _left_out(kept: np.ndarray) -> str:
    n = int(np.count_nonzero(~kept))
    return (
        f" {_plural(n, 'unit')} with no date, no arm or two arms {'was' if n == 1 else 'were'} left out."
        if n
        else ""
    )


def _days_text(first: str, last: str) -> str:
    return f"on {first}" if first == last else f"from {first} to {last}"


def check_split_by_day(export: Export) -> Finding:
    export.need("unit", "variant", "exposed_at")
    names, arms, days = export.arm_names, export.unit_arms, export.unit_days
    kept = (arms >= 0) & (days >= 0)
    size = len(export.dates["exposed_at"].days)
    counts = np.bincount(days[kept] * len(names) + arms[kept], minlength=size * len(names))
    counts = counts.reshape(size, len(names))
    used = np.flatnonzero(counts.sum(axis=1))
    counts, labels = counts[used], [export.dates["exposed_at"].days[i] for i in used]
    total = int(counts.sum())
    if len(labels) < 2 or np.count_nonzero(counts.sum(axis=0)) < 2:
        raise NotChecked(
            "Units of at least 2 arms, first exposed on at least 2 days, are needed.",
            "Export every arm and the whole test period.",
        )
    threshold = split_threshold(*counts.shape)
    phases = split_phases(counts)
    totals = [counts[lo:hi].sum(axis=0) for lo, hi in phases]
    smallest = float(counts.sum(axis=0).min()) / total
    z = NormalDist().inv_cdf(1 - threshold / 2) + NormalDist().inv_cdf(0.8)
    detectable = min(1.0, z * math.sqrt(4 * smallest * (1 - smallest) / total))
    pattern = "steady"
    if len(phases) > 1:
        pattern = "clean_steps" if _is_ramp(totals, threshold) else "irregular"
    evidence = {
        "pattern": pattern,
        "phases": [
            {
                "first_day": labels[lo],
                "last_day": labels[hi - 1],
                "units": int(n.sum()),
                "shares": {a: float(k / n.sum()) for a, k in zip(names, n, strict=True)},
            }
            for (lo, hi), n in zip(phases, totals, strict=True)
        ],
        "detectable_change": detectable,
        "units_left_out": int(np.count_nonzero(~kept)),
    }

    def shares(n: np.ndarray) -> str:
        return " / ".join(f"{k / n.sum():.1%}" for k in n)

    arms_text = " / ".join(names)
    if pattern == "steady":
        if detectable >= smallest:
            raise NotChecked(
                f"{_plural(total, 'unit')} over {len(labels)} days are too few to see even one arm "
                "stop halfway.",
                "Run this again with more units.",
                evidence,
            )
        return Finding(
            "pass",
            f"The split holds at {shares(totals[0])} ({arms_text}) on all {len(labels)} days. A "
            f"change of under {100 * detectable:.1f} points halfway through could go unseen. The "
            f"planned split is not known here, so abwise analyze or abwise srm must check it.{_left_out(kept)}",
            evidence,
        )
    steps = "; ".join(
        f"{shares(n)} {_days_text(labels[lo], labels[hi - 1])}"
        for (lo, hi), n in zip(phases, totals, strict=True)
    )
    start = labels[phases[-1][0]]
    if pattern == "clean_steps":
        return Finding(
            "warn",
            f"The split ({arms_text}) moves in {_plural(len(phases) - 1, 'clean step')} and holds "
            f"after each: {steps}. A planned ramp looks like this, and so does a bucketing bug "
            f"that began during the test.{_left_out(kept)}",
            evidence,
            f"If every step was planned, and on those days, analyze only units first exposed from "
            f"{start} on, against the split live then. If not, treat this as a failed SRM check and find what changed.",
        )
    return Finding(
        "fail",
        f"The split ({arms_text}) drifts and comes back, which a planned ramp does not do: "
        f"{steps}. The first change is on {labels[phases[1][0]]}.{_left_out(kept)}",
        evidence,
        "Treat this as a failed SRM check. Find what changed on those days, such as bucketing, "
        "redirects or lost logs, before you read any lift.",
    )


def partial_day_p_value(last: int, usual: int, trend: float = 1.0) -> float:
    """P(at most ``last``) if the last day's volume were ``PARTIAL_DAY_SHARE`` of ``usual * trend``.

    Given their total, one of two Poisson counts is Binomial with its share of the two means.
    """
    ratio = PARTIAL_DAY_SHARE * trend
    n, q = last + usual, ratio / (1 + ratio)
    if last >= n * q:
        return 1.0
    return _falling_tail_sum(lambda k: _log_binom_pmf(k, n, q, 1 - q), last, 0, -1)


def _usual_volumes(volumes: np.ndarray) -> list[tuple[int, float]]:
    """What the last day is compared with, as (units on an earlier day, trend since then).

    One is the quietest of the 7 days before. With two full weeks, the other is the same weekday
    a week earlier, times the steepest week-on-week fall seen on the days since.
    """
    usual = [(int(volumes[-1 - _WEEK : -1].min()), 1.0)]
    if len(volumes) >= 2 * _WEEK:
        now, before = volumes[-_WEEK:-1], volumes[-2 * _WEEK : -1 - _WEEK]
        if before.all() and now.all():
            usual.append((int(volumes[-1 - _WEEK]), min(1.0, float((now / before).min()))))
    return usual


def last_day_volume(volumes: np.ndarray) -> tuple[bool | None, float | None]:
    """Whether the last day is partial (None when it cannot be told), and the usual volume."""
    if len(volumes) <= _WEEK:
        return None, None
    usual = _usual_volumes(volumes)
    cutoff = FALSE_ALARM_RATE / 2
    expected = max(n * trend for n, trend in usual)
    if min(partial_day_p_value(int(volumes[-1]), *u) for u in usual) <= cutoff:
        return True, expected
    checkable = min(partial_day_p_value(1, *u) for u in usual) <= cutoff
    return (False if checkable else None), expected


def _enrolling_on(export: Export, day: int) -> bool:
    """Whether units were still first exposed on calendar ``day`` of event_at, or later.

    Once enrollment ends, events run out by themselves, which looks like a partial day.
    """
    exposed = export.dates.get("exposed_at")
    if exposed is None or exposed.numbered != export.dates["event_at"].numbered:
        return False
    return int(exposed.calendar[-1]) >= day


def check_partial_last_day(export: Export) -> Finding:
    mapped = [role for role in ("exposed_at", "event_at") if role in export.roles]
    export.need("unit", *(mapped or ["exposed_at"]))
    columns = []
    tail = None
    for role in mapped:
        dates = export.dates[role]
        if role == "exposed_at":
            active = export.unit_days[export.unit_days >= 0]
        else:
            rows = (export.units >= 0) & (dates.codes >= 0)
            active = np.unique(export.units[rows] * len(dates.days) + dates.codes[rows])
            active = active % len(dates.days)
        if not active.size:
            continue
        # Only the last weeks matter, and a stray year such as 9999 must not size an array.
        back = dates.calendar[active.max()] - dates.calendar[active]
        span = min(int(back.max()) + 1, 2 * _WEEK)
        volumes = np.bincount(back[back < span], minlength=span)[::-1]
        partial, usual = last_day_volume(volumes)
        if (
            partial
            and role == "event_at"
            and not _enrolling_on(export, dates.calendar[active.max()])
        ):
            partial, tail = None, dates
        columns.append(
            {
                "column": dates.header,
                "last_day": dates.days[int(active.max())],
                "units": int(volumes[-1]),
                "usual_units": usual,
                "partial": partial,
            }
        )
    evidence = {"by_column": columns}
    short = [c for c in columns if c["partial"]]
    if short:
        found = ". ".join(
            f"In '{c['column']}', {c['last_day']} has {_plural(c['units'], 'unit')}, against at "
            f"least {c['usual_units']:,.0f} expected from the days before"
            for c in short
        )
        return Finding(
            "warn",
            f"{found}. The export may have run before that day was complete, or traffic was cut.",
            evidence,
            "Export again once the day is complete, or leave that day out in every arm.",
        )
    if tail is not None:
        why = "ends earlier" if "exposed_at" in export.dates else "is not mapped"
        event = columns[-1]
        raise NotChecked(
            f"In '{tail.header}', {event['last_day']} has {_plural(event['units'], 'unit')}, against "
            f"at least {event['usual_units']:,.0f} expected from the days before. But exposed_at "
            f"{why}, and events also run out like this once enrollment ends.",
            f"Check by hand that the export covers all of {event['last_day']}."
            + ("" if "exposed_at" in export.dates else " Or map exposed_at=."),
            evidence,
        )
    unknown = [c for c in columns if c["partial"] is None]
    if unknown or not columns:
        raise NotChecked(
            "The last day needs 7 earlier days with enough units each to compare with"
            + (f" (column '{unknown[0]['column']}')." if unknown else "."),
            "Check by hand that the export covers the whole last day.",
            evidence,
        )
    return Finding(
        "pass",
        " ".join(
            f"{c['last_day']}, the last day in '{c['column']}', has {_plural(c['units'], 'unit')}, "
            f"which is not clearly under half of the {c['usual_units']:,.0f} expected."
            for c in columns
        ),
        evidence,
    )


def _nonzero_outcomes(export: Export) -> np.ndarray:
    """Rows whose outcome is not zero; a blank cell is no outcome."""
    column, header = export.columns["outcome"], export.roles["outcome"]
    if not isinstance(column, Factor):
        return np.nan_to_num(column.values) != 0
    if column.is_binary():
        return column.flags()
    values = np.zeros(len(column.distinct))
    for i, value in enumerate(column.distinct):
        text = variant_name(value)
        number = 0.0 if not text or text.lower() in NULL_TEXT else parse_number(value)
        if number is None:
            row = export.table.row_numbers[int(np.argmax(column.codes == i))]
            raise NotChecked(
                f"Column '{header}' (outcome) must hold numbers; row {row} has {text!r}.",
                "Map a numeric column as outcome=.",
            )
        values[i] = number
    return values[column.codes] != 0


def _unit_strata(export: Export) -> tuple[list[str], np.ndarray]:
    """Each unit's stratum on the first of its rows that names one."""
    names, codes = _codes(export.columns["stratum"])
    if len(names) > MAX_STRATA:
        raise NotChecked(
            f"Column '{export.roles['stratum']}' (stratum) holds {len(names):,} different values, "
            f"over the {MAX_STRATA} limit.",
            "Map a column with fewer segments, such as platform.",
        )
    n_rows = export.table.n_rows
    first = export.per_unit_min(np.arange(n_rows), (export.units >= 0) & (codes >= 0))
    unnamed = first == np.iinfo(first.dtype).max
    strata = np.where(unnamed, len(names), codes[np.where(unnamed, 0, first)])
    return [*names, "(blank)"] if unnamed.any() else names, strata


def _segment_headers(export: Export) -> list[str]:
    """Unmapped text columns with a few values, the same on every row of a unit."""
    found = []
    known = export.units >= 0
    for header, column in export.table.columns.items():
        if header.strip() not in export.unmapped or not isinstance(column, Factor):
            continue
        if len(column.distinct) > MAX_STRATA:
            continue
        names, codes = _codes(column)
        if len(names) < 2 or any(parse_number(n) is not None or _ISO_DAY.match(n) for n in names):
            continue
        rows = known & (codes >= 0)
        lowest, highest = export.per_unit_min(codes, rows), -export.per_unit_min(-codes, rows)
        seen = lowest != np.iinfo(codes.dtype).max
        if (lowest[seen] == highest[seen]).all():
            found.append(header.strip())
    return found


def _unmapped_segments(export: Export) -> tuple[str, str]:
    """What an unmapped segment column hides, and how to map it; both empty with stratum=."""
    if "stratum" in export.roles:
        return "", ""
    headers = _segment_headers(export)
    if not headers:
        return "", " Map stratum= to a segment such as platform."
    names = ", ".join(map(repr, headers[:3]))
    columns = columns_value({**export.roles, "stratum": headers[0]})
    return (
        f" The file has segment-like columns that are not mapped ({names}), and an outage in one "
        "segment would not show.",
        f" To check segments, run again with --columns {columns}",
    )


def _collapse_text(c: dict[str, Any]) -> str:
    where = "" if c["stratum"] is None else f" in stratum {c['stratum']}"
    own = c["other_days_rate"]
    return (
        f"arm {c['variant']}{where} {_days_text(c['first_day'], c['last_day'])}, {c['rate']:.2%} "
        f"of {c['visitors']:,} units had an outcome, against {c['other_arms_rate']:.2%} in the "
        "other arms on those days"
        + ("" if own is None else f" and {own:.2%} in {c['variant']} on its other days")
    )


def check_one_arm_outcome_collapse(export: Export) -> Finding:
    export.need("unit", "variant", "exposed_at", "outcome")
    nonzero = _nonzero_outcomes(export) & (export.units >= 0)
    with suppress(NotChecked):
        export.need("event_at")
        nonzero &= ~export.early_rows[1]
    hits = np.zeros(len(export.unit_names), dtype=bool)
    hits[export.units[nonzero]] = True
    kept = (export.unit_arms >= 0) & (export.unit_days >= 0)
    strata = None
    if "stratum" in export.roles:
        names, codes = _unit_strata(export)
        strata = (names, codes[kept])
    check = outcome_collapse_check(
        header=export.roles["exposed_at"],
        names=export.arm_names,
        arms=export.unit_arms[kept],
        days=export.dates["exposed_at"].days,
        day_codes=export.unit_days[kept],
        hits=hits[kept],
        strata=strata,
    )
    fields = ("cells_checked", "cells_not_checked", "not_covered", "collapses")
    evidence = {key: check[key] for key in fields}
    collapses = check["collapses"]
    unseen, stratum_fix = _unmapped_segments(export)
    if collapses:
        found = "; ".join(map(_collapse_text, collapses[:3]))
        more = f"; and {len(collapses) - 3:,} more" if len(collapses) > 3 else ""
        return Finding(
            "warn",
            f"One arm's outcomes nearly vanish, by day of first exposure: {found}{more}. Broken "
            "tracking in one arm does this and can create a false lift or loss. A real breakage in "
            f"that arm looks the same. This is not a segment that did well or badly.{unseen}",
            evidence,
            "Find the cause before you ship or trust any lift. If tracking broke, leave out those "
            "days (in that stratum) from every arm. If the product broke, keep them. If the days "
            "are the most recent and one arm simply converts later, analyze only units with a full "
            f"conversion window, in every arm.{stratum_fix}",
        )
    if check["not_covered"]:
        fix = stratum_fix.strip()
        if strata is not None or not check["cells_checked"]:
            fix = "Compare outcome rates by day and arm by hand, or use segments with more units."
        raise NotChecked(f"{check['not_covered']}{unseen}", fix, evidence)
    return Finding(
        "pass",
        f"No arm's outcomes vanish on a day of first exposure, over all units or within a stratum. "
        f"{check['cells_not_checked']:,} arm-days had too few outcomes to tell.{_left_out(kept)}",
        evidence,
    )


CHECKS: dict[str, Callable[[Export], Finding]] = {
    "grain": check_grain,
    "repeated_rows": check_repeated_rows,
    "events_before_exposure": check_events_before_exposure,
    "split_by_day": check_split_by_day,
    "partial_last_day": check_partial_last_day,
    "one_arm_outcome_collapse": check_one_arm_outcome_collapse,
}


def _run_check(check: Callable[[Export], Finding], export: Export) -> dict[str, Any]:
    try:
        finding = check(export)
    except NotChecked as exc:
        finding = Finding("not_checked", str(exc), exc.evidence or {}, exc.fix)
    return {
        "status": finding.status,
        "summary": finding.summary,
        "evidence": finding.evidence or None,
        "fix": finding.fix,
    }


def inspect_export(table: Sequence[dict[str, Any]], roles: Mapping[str, str]) -> dict[str, Any]:
    """Run every check on a table read with all its columns; ``roles`` maps role to header."""
    from . import __version__

    if not isinstance(table, Table) or not table.n_rows:
        raise ValueError("The file has no data rows.")
    export = Export(table, roles)
    return {
        "schema_version": SCHEMA_VERSION,
        "abwise_version": __version__,
        "columns": dict(roles),
        "unmapped_columns": export.unmapped[:MAX_UNMAPPED_COLUMNS],
        "unmapped_column_count": len(export.unmapped),
        "data": export.summary(),
        "checks": [{"id": name, **_run_check(check, export)} for name, check in CHECKS.items()],
    }
