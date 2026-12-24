"""Staggered-rollout effects after Callaway & Sant'Anna (2021), for ``abwise.did``.

Every quantity here is a contrast of launch-cohort mean outcomes, so a unit enters once however
many cohorts it serves as a control for. The variance sums each cohort's own variance, which is
CR2 clustered by unit on the cohort-by-period regression.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np

NEVER_TREATED = "never-treated"
NOT_YET_TREATED = "not-yet-treated"


@dataclass(frozen=True)
class Cohorts:
    """Units grouped by launch period; ``launches`` is ``n_periods`` for never-treated units."""

    launches: np.ndarray
    member: np.ndarray  # each unit's index into launches
    n_periods: int

    @property
    def sizes(self) -> np.ndarray:
        return np.bincount(self.member, minlength=self.launches.size)

    def take(self, rows: np.ndarray) -> Cohorts:
        return replace(self, member=self.member[rows])

    def controls(self, period: int, comparison_group: str) -> np.ndarray:
        """Which cohorts may serve as controls in ``period``."""
        if comparison_group == NEVER_TREATED:
            return self.launches == self.n_periods
        return self.launches > period


@dataclass(frozen=True)
class CohortEffect:
    """One cohort's average effect over its ``periods`` that have a comparison unit."""

    cohort: int
    periods: range
    fewest_controls: int
    contrast: np.ndarray  # (cohorts, periods) coefficients on cohort mean outcomes


@dataclass(frozen=True)
class ContrastFit:
    estimate: float
    standard_error: float
    df: float
    rounding: float


def group_by_launch(treated: np.ndarray) -> Cohorts:
    """Cohorts of a panel whose units, once treated, stay treated."""
    n_periods = treated.shape[1]
    starts = np.where(treated.any(axis=1), np.argmax(treated, axis=1), n_periods)
    launches, member = np.unique(starts, return_inverse=True)
    return Cohorts(launches, member.reshape(-1), n_periods)


def cohort_effects(cohorts: Cohorts, comparison_group: str) -> list[CohortEffect]:
    """The average of ATT(g, t) over t for each launch cohort g, from base period g - 1."""
    sizes, effects = cohorts.sizes, []
    for g, launch in enumerate(cohorts.launches):
        if launch == cohorts.n_periods:
            continue
        contrast = np.zeros((cohorts.launches.size, cohorts.n_periods))
        end, fewest = int(launch), 0
        for t in range(int(launch), cohorts.n_periods):
            weight = np.where(cohorts.controls(t, comparison_group), sizes, 0)
            total = int(weight.sum())
            if not total:
                break
            gap = -weight / total
            gap[g] += 1.0
            contrast[:, t] += gap
            contrast[:, launch - 1] -= gap
            end, fewest = t + 1, total
        periods = range(int(launch), end)
        effects.append(CohortEffect(g, periods, fewest, contrast / max(1, len(periods))))
    return effects


def treated_cells(cohorts: Cohorts, effects: Sequence[CohortEffect]) -> np.ndarray:
    """Treated unit-periods behind each cohort effect."""
    return np.array([cohorts.sizes[e.cohort] * len(e.periods) for e in effects])


def combined_contrast(cohorts: Cohorts, effects: Sequence[CohortEffect]) -> np.ndarray:
    """The cohort effects averaged with equal weight per treated unit-period."""
    cells = treated_cells(cohorts, effects)
    return np.tensordot(cells / cells.sum(), np.array([e.contrast for e in effects]), axes=1)


def trend_bias_contrast(cohorts: Cohorts, effect: CohortEffect, time: np.ndarray) -> np.ndarray:
    """The bias that linear trends give ``effect``, estimated from the cohort's pre-launch periods.

    A trend shifts ATT(g, t) by the slope gap to the controls of period t, times the distance from
    the base period. Under not-yet-treated those controls change with t.
    """
    launch = effect.periods.start
    centred = time[:launch] - time[:launch].mean()
    contrast = np.zeros((cohorts.launches.size, cohorts.n_periods))
    contrast[:, :launch] = np.outer(effect.contrast @ time, centred / float(centred @ centred))
    return contrast


def fit_contrast(
    changes: np.ndarray, noise: float, cohorts: Cohorts, contrast: np.ndarray
) -> ContrastFit:
    """Estimate, CR2 standard error and Satterthwaite df of a contrast of cohort means.

    The df is the smaller of two. Welch's, from each cohort's own variance, rejects far too often
    when a tiny group happens to look quiet. The other takes one covariance pooled over cohorts,
    and is too large when a tiny group really is noisier.
    """
    sizes, member = cohorts.sizes, cohorts.member
    n_units, n_cohorts = member.size, sizes.size
    parts = changes @ contrast.T
    totals = np.zeros((n_cohorts, n_cohorts))
    np.add.at(totals, member, parts)
    means = totals / sizes[:, None]
    squares = (parts - means[member]) ** 2
    own = squares[np.arange(n_units), member]
    welch = np.bincount(member, weights=own, minlength=n_cohorts) / (sizes * (sizes - 1))
    pooled = squares.sum(axis=0) / ((n_units - n_cohorts) * sizes)

    def satterthwaite(variances: np.ndarray) -> float:
        return float(variances.sum() ** 2 / np.sum(variances**2 / (sizes - 1)))

    rounding = noise * float(np.abs(contrast).sum())
    standard_error = float(np.sqrt(welch.sum()))
    if standard_error <= rounding:
        df = satterthwaite(np.sum(contrast**2, axis=1) / sizes)
    else:
        df = min(satterthwaite(welch), satterthwaite(pooled))
    return ContrastFit(float(np.trace(means)), standard_error, df, rounding)
