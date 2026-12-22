"""docs/validation.md (issue #373): its counts, its claims, and that they still reproduce.

The fast tests read the counts embedded in the page. The slow ones rerun every (row, part)
with ``scripts/make_validation_page.py`` and compare the counts exactly, so a change that
moves a number must regenerate the page in the same diff.
"""

from __future__ import annotations

import math
import re
import sys
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np
import pytest
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import make_validation_page as page  # noqa: E402

TEXT = page.PAGE.read_text(encoding="utf-8")
DATA: dict[str, Any] = page.load(TEXT)
COUNTS: dict[str, dict[str, dict[str, Any]]] = DATA["rows"]

CALIBRATED = [r for r in page.ROWS if r.method in {"fixed", "sequential", "group-sequential"}]
CALIBRATED = [r for r in CALIBRATED if r.table == 1 or (r.table == 2 and r.method != "fixed")]
NON_INFERIORITY = [r for r in page.ROWS if r.table == 3]
MISUSE = [r for r in page.ROWS if r.table == 2 and r.method in {"fixed", "bayesian"}]
DEFAULT_PRIOR = "calibration/conv-5/default-prior"
REVENUE_5 = "calibration/revenue-heavy/lift-sd-5"
ADDITIVE_25 = "calibration/revenue-heavy/additive-lift-sd-25"


def _se(p: float, runs: int) -> float:
    return math.sqrt(p * (1.0 - p) / runs)


# --- Fast: the page and its rows -------------------------------------------------------------


def test_page_is_rendered_from_its_counts() -> None:
    assert page.render(DATA) == TEXT, "regenerate: uv run python scripts/make_validation_page.py"


# --- Fast: the claims ---------------------------------------------------------------------------


def test_calibrated_rows_meet_their_claims() -> None:
    """At most 5% false positives and at least 95% coverage, within 3 SE of the nominal rate."""
    failures: list[str] = []
    for row in CALIBRATED:
        counts = COUNTS[row.id]["0"]
        rate = counts["false_positives"] / counts["runs"]
        limit = 0.05 + 3 * _se(0.05, counts["runs"])
        if rate > limit:
            failures.append(f"{row.id}-fp: {rate:.4f} > {limit:.4f}")
        if "1" in COUNTS[row.id]:
            counts1 = COUNTS[row.id]["1"]
            floor = 0.95 - 3 * _se(0.05, counts1["runs"])
            for kind in ("abs", "rel"):
                if f"{kind}_covered" in counts1:
                    cov = counts1[f"{kind}_covered"] / counts1["runs"]
                    if cov < floor:
                        failures.append(f"{row.id}-{kind}: {cov:.4f} < {floor:.4f}")
    assert not failures, "\n".join(failures)


def test_rows_marked_approximate_are_the_rows_that_miss_a_claim() -> None:
    lines = re.findall(r"^\| `[\w-]+` \|.*$", TEXT, re.M)
    assert len(lines) == len(page.ROWS)
    marked = {r.id for r, line in zip(page.ROWS, lines, strict=True) if "approximate" in line}
    assert marked == {r.id for r in page.ROWS if page.claim_misses(r, COUNTS)}


def test_non_inferiority_rows_pass_at_the_margin_at_most_alpha_over_2() -> None:
    """A treatment exactly the margin worse is called non-inferior at most 2.5% of the time,
    within 3 SE."""
    failures: list[str] = []
    for row in NON_INFERIORITY:
        counts = COUNTS[row.id]["2"]
        rate = counts["non_inferior"] / counts["runs"]
        limit = 0.025 + 3 * _se(0.025, counts["runs"])
        if rate > limit:
            failures.append(f"{row.id}: {rate:.4f} > {limit:.4f}")
    assert not failures, "\n".join(failures)


def test_checking_a_fixed_or_bayesian_analysis_at_every_look_inflates_false_positives() -> None:
    failures: list[str] = []
    for row in MISUSE:
        counts = COUNTS[row.id]["0"]
        rate = counts["false_positives"] / counts["runs"]
        if rate < 0.10:
            failures.append(f"{row.id}: {rate:.4f} < 0.10")
    assert not failures, "\n".join(failures)


def _exact_size_of_pooled_z_test(n: int, p: float, alpha: float) -> float:
    """P(|z| >= z_crit) for the pooled two-proportion z-test, summed over a +/-9 SD grid."""
    sd = math.sqrt(n * p * (1 - p))
    x = np.arange(max(0, math.floor(n * p - 9 * sd)), math.ceil(n * p + 9 * sd) + 1)
    pmf = stats.binom.pmf(x, n, p)
    x1, x2 = np.meshgrid(x, x, indexing="ij")
    pooled = (x1 + x2) / (2 * n)
    z = (x2 - x1) / n / np.sqrt(pooled * (1 - pooled) * 2 / n)
    reject = np.abs(z) >= NormalDist().inv_cdf(1 - alpha / 2)
    return float(np.sum(np.outer(pmf, pmf) * reject))


def test_fixed_conversion_rate_matches_the_exact_size_of_the_z_test() -> None:
    size = _exact_size_of_pooled_z_test(10_000, 0.05, 0.05)
    assert size == pytest.approx(0.05, abs=0.002)
    counts = COUNTS["one-look/conv-5/fixed"]["0"]
    rate = counts["false_positives"] / counts["runs"]
    assert abs(rate - size) <= 3 * _se(size, counts["runs"])


def test_fixed_checked_at_20_looks_matches_armitage_mcpherson_rowe() -> None:
    # Armitage, McPherson & Rowe (1969): 20 looks at a nominal 5% two-sided test reject a true
    # null about 24.8% of the time (normal data, equal increments).
    counts = COUNTS[f"{page.LOOKS}-looks/conv-5/fixed"]["0"]
    rate = counts["false_positives"] / counts["runs"]
    assert abs(rate - 0.248) <= 3 * _se(0.248, counts["runs"]) + 0.02


# --- Fast: docs/methods.md's win rate of a reported probability (issue #433) -------------------

METHODS = (ROOT / "docs" / "methods.md").read_text(encoding="utf-8")
WIN_RATE_SECTION = METHODS.split("## How often a reported probability wins", 1)[1].split("\n## ")[0]
_N = NormalDist()


def _win_rate(reported: float, sigma_over_tau: float) -> float:
    return _N.cdf(_N.inv_cdf(reported) / math.sqrt(1.0 + sigma_over_tau**2))


def test_the_win_rate_table_follows_its_formula() -> None:
    lines = [line for line in WIN_RATE_SECTION.splitlines() if line.startswith("|")]
    reported = [float(cell.split()[-1]) for cell in lines[0].strip("|").split("|")[1:]]
    rows = {line.strip("|").split("|")[0].strip(): line for line in lines[2:]}
    assert reported == [0.80, 0.90, 0.95, 0.97, 0.99]
    assert list(rows) == ["1", "2", "4"]
    for ratio, line in rows.items():
        cells = [float(cell) for cell in line.strip("|").split("|")[1:]]
        assert cells == [round(_win_rate(p, float(ratio)), 3) for p in reported], ratio


def _conv_5_sigma_over_tau() -> float:
    # Both arms' rates ~ Beta(200, 3800), 10,000 visitors each, at the 5% mean.
    a, b, n = 200, 3800, 10_000
    tau = math.sqrt(2 * a * b / ((a + b) ** 2 * (a + b + 1)))
    sigma = math.sqrt(2 * 0.05 * 0.95 / n)
    return sigma / tau


def _revenue_relative_se() -> float:
    # 10% buyers spending exp(3 + 1.5 z): CV^2 = E[Y^2] / E[Y]^2 - 1 = exp(1.5^2) / 0.1 - 1,
    # and the difference of two arms of 5,000 has relative SE sqrt(2 CV^2 / 5,000).
    cv2 = math.exp(1.5**2) / 0.10 - 1
    return math.sqrt(2 * cv2 / 5_000)


REVENUE_5_SIGMA_OVER_TAU = _revenue_relative_se() / 0.05


def test_the_win_rate_formula_predicts_the_flat_prior_rows() -> None:
    failures: list[str] = []
    for row_id, sigma_over_tau in (
        (DEFAULT_PRIOR, _conv_5_sigma_over_tau()),
        (REVENUE_5, REVENUE_5_SIGMA_OVER_TAU),
    ):
        bins = [b for b in COUNTS[row_id]["3"]["bins"] if b["runs"] >= 100]
        if len(bins) != 14:
            failures.append(f"{row_id}: expected 14 bins >= 100 runs, got {len(bins)}")
        for b in bins:
            expected = _win_rate(b["reported_sum"] / b["runs"], sigma_over_tau)
            observed = b["wins"] / b["runs"]
            tol = 3 * _se(expected, b["runs"])
            if abs(observed - expected) > tol:
                failures.append(f"{row_id} {b}: |{observed:.4f} - {expected:.4f}| > {tol:.4f}")
    assert not failures, "\n".join(failures)


def _quoted(text: str) -> None:
    assert text in WIN_RATE_SECTION, text


def test_the_quoted_win_rates_follow_the_formula_and_the_counts() -> None:
    conv = _conv_5_sigma_over_tau()
    _quoted(f"σ/τ ≈ {conv:.2f}, so a reported 0.95 wins about {_win_rate(0.95, conv):.3f}")
    _quoted(f"a relative SE of about {_revenue_relative_se():.1%}")
    top = COUNTS[REVENUE_5]["3"]["bins"][page.CALIBRATION_EDGES.index(0.95)]
    _quoted(
        f"σ/τ near {REVENUE_5_SIGMA_OVER_TAU:.1f}, so a reported 0.97 wins about "
        f"{_win_rate(0.97, REVENUE_5_SIGMA_OVER_TAU):.2f} (observed {top['wins'] / top['runs']:.2f})"
    )
    power_80 = _N.inv_cdf(0.975) + _N.inv_cdf(0.80)
    _quoted(
        f"σ ≈ τ / {power_80:.1f}, so a reported 0.95 wins about {_win_rate(0.95, 1 / power_80):.2f}"
    )
    larger = [_win_rate(0.95, k / power_80) for k in (2, 3)]
    _quoted(
        f"wins about {larger[0]:.2f} when the planned lift is 2τ and {larger[1]:.2f} when it is 3τ"
    )
    # The reported probability whose win rate is 0.95.
    needed = [_N.cdf(_N.inv_cdf(0.95) * math.sqrt(1 + k**2)) for k in (1, 2)]
    _quoted(f"needs a reported {needed[0]:.3f} at σ/τ = 1 and {needed[1]:.4f} at σ/τ = 2")
    additive = [b for b in COUNTS[ADDITIVE_25]["3"]["bins"] if b["runs"] >= 100]
    gap = max(abs(b["wins"] - b["baseline_sum"]) / b["runs"] for b in additive)
    _quoted(f"was at most {gap:.3f} from a correctly specified model's")


def test_agents_md_quotes_the_win_rate_at_sigma_twice_tau() -> None:
    agents = (ROOT / "docs" / "agents.md").read_text(encoding="utf-8")
    assert f"a reported 0.95 wins about {_win_rate(0.95, 2.0):.0%} of the time" in agents


# --- Slow: the counts still reproduce ----------------------------------------------------------


@pytest.mark.slow
@pytest.mark.parametrize(
    ("row_id", "part"),
    [pytest.param(r.id, p, id=f"{r.id}-{p}") for r in page.ROWS for p in r.parts],
)
def test_counts_on_the_page_reproduce(row_id: str, part: int) -> None:
    """Integer counts and reported sums exactly; the two baseline sums, float sums of 20,000
    terms, to 1e-5, since their last bits can differ across platforms and NumPy versions."""
    counts = page.simulate(row_id, part)
    stored = COUNTS[row_id][str(part)]
    message = (
        "the counts moved: regenerate with uv run python scripts/make_validation_page.py --jobs 2"
    )
    if "bins" in counts:
        for got, want in zip(counts["bins"], stored["bins"], strict=True):
            assert got.keys() == want.keys(), message
            for key in ("baseline_sum", "posted_baseline_sum"):
                if key in got:
                    assert got.pop(key) == pytest.approx(want[key], abs=1e-5), message
                    want = {k: v for k, v in want.items() if k != key}
            assert got == want, message
        assert counts["runs"] == stored["runs"], message
    else:
        assert counts == stored, message
