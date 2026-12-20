"""Sequential conversion analysis on sparse tables (issue #465)."""

import pytest

from abwise.engine import analyze, parse_payload, validate_analysis_input


def sequential(c: tuple[int, int], t: tuple[int, int], **extra):
    payload = {
        "method": "sequential",
        "primary_metric": "conversion_rate",
        "variants": [
            {"name": "control", "is_control": True, "visitors": c[1], "conversions": c[0]},
            {"name": "treatment", "visitors": t[1], "conversions": t[0]},
        ],
        **extra,
    }
    return analyze(parse_payload(payload))


@pytest.mark.parametrize(
    ("c", "t"),
    [((0, 1000), (0, 1000)), ((1, 1000), (0, 1000)), ((0, 1000), (1, 1000))],
)
def test_interval_stays_inside_feasible_difference(c, t):
    comp = sequential(c, t).comparisons[0]
    assert comp.ci_low is not None and comp.ci_high is not None
    assert -1.0 <= comp.ci_low <= comp.absolute_lift <= comp.ci_high <= 1.0


@pytest.mark.parametrize(
    ("c", "t", "sparse"),
    [
        ((0, 1000), (0, 1000), True),
        ((2, 1000), (3, 1000), True),
        ((400, 10_000), (460, 10_000), False),
    ],
)
def test_sparse_table_raises_the_flag_fixed_raises(c, t, sparse):
    assert ("sparse_conversions" in sequential(c, t).risk_flags) is sparse


def stratified_sequential(strata: dict[str, tuple[tuple[int, int], tuple[int, int]]]):
    def arms(c, t):
        return [
            {"name": "control", "is_control": True, "visitors": c[1], "conversions": c[0]},
            {"name": "treatment", "visitors": t[1], "conversions": t[0]},
        ]

    pooled_c = (sum(c[0] for c, _ in strata.values()), sum(c[1] for c, _ in strata.values()))
    pooled_t = (sum(t[0] for _, t in strata.values()), sum(t[1] for _, t in strata.values()))
    payload = {
        "method": "sequential",
        "primary_metric": "conversion_rate",
        "variants": arms(pooled_c, pooled_t),
        "strata": [{"name": name, "variants": arms(c, t)} for name, (c, t) in strata.items()],
    }
    return analyze(parse_payload(payload))


def test_stratified_overall_interval_stays_inside_feasible_difference():
    res = stratified_sequential({"web": ((0, 500), (0, 500)), "app": ((0, 500), (0, 500))})
    assert res.stratified is not None
    overall = res.stratified.overall[0]
    assert overall.ci_low is not None and overall.ci_high is not None
    assert -1.0 <= overall.ci_low <= 0.0 <= overall.ci_high <= 1.0


def test_sparse_strata_raise_the_flag_fixed_raises():
    # Each stratum alone is sparse, as is the pooled table (3 + 3 conversions in 2,000 visitors).
    sparse = stratified_sequential({"web": ((2, 500), (1, 500)), "app": ((1, 500), (2, 500))})
    assert res_flags(sparse) == (True, True)
    dense = stratified_sequential(
        {"web": ((200, 5000), (230, 5000)), "app": ((200, 5000), (230, 5000))}
    )
    assert res_flags(dense) == (False, False)


def res_flags(res) -> tuple[bool, bool]:
    assert res.stratified is not None
    return (
        "sparse_conversions" in res.stratified.risk_flags,
        "sparse_conversions" in res.risk_flags,
    )


def test_validate_only_raises_the_flag_too():
    payload = {
        "method": "sequential",
        "primary_metric": "conversion_rate",
        "variants": [
            {"name": "control", "is_control": True, "visitors": 1000, "conversions": 0},
            {"name": "treatment", "visitors": 1000, "conversions": 0},
        ],
    }
    assert "sparse_conversions" in validate_analysis_input(parse_payload(payload))["risk_flags"]


def test_conversion_guardrail_row_stays_inside_feasible_difference():
    guardrail = {
        "name": "crash_rate",
        "metric": "conversion_rate",
        "direction": "decrease",
        "max_relative_change": 0.05,
        "variants": [
            {"name": "control", "visitors": 1000, "conversions": 0},
            {"name": "treatment", "visitors": 1000, "conversions": 0},
        ],
    }
    res = sequential((400, 5000), (430, 5000), guardrails=[guardrail])
    row = res.guardrails[0].comparison
    assert row is not None and row.ci_low is not None and row.ci_high is not None
    assert -1.0 <= row.ci_low <= 0.0 <= row.ci_high <= 1.0


def test_interaction_contrast_stays_inside_feasible_range():
    # A contrast of two stratum lifts is a difference of two rate differences: inside [-2, 2].
    res = stratified_sequential({"web": ((0, 500), (0, 500)), "app": ((0, 500), (0, 500))})
    assert res.stratified is not None
    (contrast,) = res.stratified.interactions[0].contrasts
    assert contrast.ci_low is not None and contrast.ci_high is not None
    assert -2.0 <= contrast.ci_low <= 0.0 <= contrast.ci_high <= 2.0
