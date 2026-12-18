"""Under a custom prior the report labels the observed lift apart from the posterior interval (#559)."""

from typing import Any

from abwise.engine import analyze, parse_payload
from abwise.reporting import build_markdown_report


def _report(**overrides: Any) -> str:
    payload: dict[str, Any] = {
        "experiment_name": "pricing_banner",
        "method": "bayesian",
        "primary_metric": "conversion_rate",
        "variants": [
            {"name": "control", "visitors": 30000, "conversions": 1200, "is_control": True},
            {"name": "treatment", "visitors": 30000, "conversions": 1310, "is_control": False},
        ],
        **overrides,
    }
    return build_markdown_report(analyze(parse_payload(payload)))


def _line(report: str, prefix: str) -> str:
    matches = [line for line in report.splitlines() if line.startswith(prefix)]
    assert len(matches) == 1, f"expected one line starting {prefix!r}, got {matches}"
    return matches[0]


_STRONG_BETA = {"beta": {"alpha_prior": 20500.0, "beta_prior": 479500.0}}


def test_custom_beta_summary_labels_observed_lift_and_posterior_interval() -> None:
    report = _report(priors=_STRONG_BETA)
    assert _line(report, "- **Lift**:") == (
        "- **Lift**: `treatment` conversion rate: 4.37% vs 4.00% for `control` "
        "(observed +0.37 pp, +9.2% relative; 95% credible interval under the custom prior "
        "Beta(20500, 479500): -0.05 pp to +0.10 pp, -1.3% to +2.4% relative)."
    )


def test_custom_beta_comparison_labels_observed_lift_and_posterior_interval() -> None:
    report = _report(priors=_STRONG_BETA)
    assert _line(report, "  - Observed absolute lift:") == "  - Observed absolute lift: +0.37 pp"
    assert _line(report, "  - Observed relative lift:") == "  - Observed relative lift: 9.167%"
    assert _line(report, "  - 95% credible interval under the custom prior (absolute lift):") == (
        "  - 95% credible interval under the custom prior (absolute lift): [-0.05 pp, +0.10 pp]"
    )
    assert "  - Absolute lift:" not in report


def test_custom_nig_summary_names_the_prior() -> None:
    arms = [
        ("control", 1000, 100, 5000.0, 400000.0),
        ("v1", 1000, 110, 5600.0, 450000.0),
    ]
    report = _report(
        primary_metric="arpu",
        variants=[
            {
                "name": name,
                "visitors": n,
                "conversions": x,
                "revenue_sum": s,
                "revenue_sum_squares": ss,
                "is_control": i == 0,
            }
            for i, (name, n, x, s, ss) in enumerate(arms)
        ],
        priors={"nig": {"mu0": 5.0, "kappa0": 1.0, "alpha0": 2.0, "beta0": 50.0}},
    )
    lift = _line(report, "- **Lift**:")
    assert "(observed +" in lift
    assert (
        "95% credible interval under the custom prior "
        "Normal-Inverse-Gamma(mu0=5, kappa0=1, alpha0=2, beta0=50): "
    ) in lift
    assert _line(report, "  - Observed absolute lift:")


def test_default_prior_report_keeps_plain_lift_labels() -> None:
    report = _report()
    assert "observed" not in _line(report, "- **Lift**:")
    assert "; 95% range: " in _line(report, "- **Lift**:")
    assert _line(report, "  - Absolute lift:")
    assert _line(report, "  - 95% credible interval (absolute lift):")


def test_custom_beta_stratified_tables_label_observed_lift() -> None:
    def arms(c: int, t: int) -> list[dict[str, Any]]:
        return [
            {"name": "control", "visitors": 15000, "conversions": c, "is_control": True},
            {"name": "treatment", "visitors": 15000, "conversions": t, "is_control": False},
        ]

    report = _report(
        variants=None,
        strata=[
            {"name": "a", "variants": arms(600, 655)},
            {"name": "b", "variants": arms(600, 655)},
        ],
        priors=_STRONG_BETA,
    )
    headers = [line for line in report.splitlines() if line.startswith("| Treatment |")]
    headers += [line for line in report.splitlines() if line.startswith("| Stratum |")]
    assert len(headers) == 3
    for header in headers:
        assert "| Absolute Lift |" not in header
        assert "(custom prior)" in header
