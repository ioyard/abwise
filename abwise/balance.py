"""The ``balance=`` check: do the arms hold the same mix of a declared pre-exposure attribute?"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from .frequentist import SRM_THRESHOLD
from .models import BALANCE_MIN_EXPECTED, MAX_BALANCE_LEVELS
from .stats import chi2_independence
from .table import check_distinct_balance_levels

BALANCE_AUDIT = (
    "check whether the treatment could have changed the balance= column (would each user have the "
    "same value in the other arm?), or the arms record the column differently (such as NULL in one "
    "and blank in the other). Drop balance= only if the treatment could have changed it, and make "
    "the values match if they are recorded differently; otherwise audit randomization and confirm "
    "each row is one randomized unit"
)


def balance_check(
    column: str,
    levels: Sequence[str],
    level_codes: np.ndarray,
    arms: Sequence[str],
    arm_codes: np.ndarray,
) -> dict[str, Any]:
    """Pearson chi-square test of independence between arm and level, one code pair per row.

    A level code past ``levels`` is a blank cell, which is tested as a level of its own. Levels
    are pooled on their totals over all arms, which keeps the test valid under random assignment.
    """
    n_arms, n_levels = len(arms), len(levels) + 1
    cells = level_codes.astype(np.int64) * n_arms + arm_codes
    counts = np.bincount(cells, minlength=n_arms * n_levels).reshape(n_levels, n_arms).T
    level_rows, arm_rows = counts.sum(axis=0), counts.sum(axis=1)
    smallest_share = arm_rows.min() / arm_rows.sum()

    common = level_rows * smallest_share >= BALANCE_MIN_EXPECTED
    rare = ~common & (level_rows > 0)
    pooled = counts[:, rare].sum(axis=1)
    pool_tested = bool(pooled.sum() * smallest_share >= BALANCE_MIN_EXPECTED)
    names = [levels[i] if i < len(levels) else None for i in np.flatnonzero(common)]
    check_distinct_balance_levels([name for name in names if name is not None])
    tested = counts[:, common]
    if pool_tested:
        tested = np.column_stack([tested, pooled])

    def shares(level_counts: np.ndarray) -> dict[str, float]:
        return dict(zip(arms, (level_counts / arm_rows).tolist(), strict=True))

    level_count = int(np.count_nonzero(level_rows))
    result: dict[str, Any] = {
        "column": column,
        "passed": None,
        "p_value": None,
        "null_reason": None,
        "chi2_statistic": None,
        "degrees_of_freedom": None,
        "threshold": SRM_THRESHOLD,
        "level_count": level_count,
        "levels": [],
        "pooled": {
            "levels": int(np.count_nonzero(rare)),
            "rows": int(pooled.sum()),
            "tested": False,
            "shares": shares(pooled),
        },
    }
    if tested.shape[1] < 2:
        result["null_reason"] = (
            f"Every row holds the same value in '{column}', so there is no mix to compare."
            if level_count < 2
            else f"Fewer than two values of '{column}' are common enough to test: each needs at "
            f"least {BALANCE_MIN_EXPECTED} expected rows in the smallest arm."
        )
        return result
    chi2, df, p_value, contributions = chi2_independence(tested)
    order = np.argsort(-contributions[: len(names)], kind="stable")[:MAX_BALANCE_LEVELS]
    result.update(
        passed=p_value >= SRM_THRESHOLD,
        p_value=p_value,
        chi2_statistic=chi2,
        degrees_of_freedom=df,
        levels=[{"level": names[i], "shares": shares(tested[:, i])} for i in order],
    )
    result["pooled"]["tested"] = pool_tested
    return result


def widest_gap(check: dict[str, Any]) -> str | None:
    """The tested level whose share differs most between two arms, in words."""
    groups = [
        ("blank" if row.get("level") is None else f"'{row['level']}'", row.get("shares"))
        for row in check.get("levels") or []
    ]
    pooled = check.get("pooled") or {}
    if pooled.get("tested"):
        groups.append(("the pooled rare values", pooled.get("shares")))
    gaps = [
        (round(max(shares.values()) - min(shares.values()), 9), name, shares)
        for name, shares in groups
        if shares
    ]
    if not gaps:
        return None
    _, name, shares = max(gaps, key=lambda gap: gap[0])
    ends = (min(shares, key=shares.__getitem__), max(shares, key=shares.__getitem__))
    first, second = [arm for arm in shares if arm in ends][:2] if ends[0] != ends[1] else ends
    verb = "are" if name.startswith("the pooled") else "is"
    return f"{name} {verb} {shares[first]:.1%} of {first} and {shares[second]:.1%} of {second}"
