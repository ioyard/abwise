"""One ``random_seed`` gives the same posterior draws in every release."""

import numpy as np

from abwise.bayesian import _draw_bayesian_samples
from abwise.models import AnalysisInput, VariantInput
from abwise.stats import CupedArm

# Room for libm and BLAS rounding across platforms.
RTOL = 1e-6

CONVERSION_ARMS = [
    VariantInput("control", 1000, 100, is_control=True),
    VariantInput("B", 1000, 120),
    VariantInput("C", 1000, 90),
]


def seeded_draws(
    metric: str, arms: list[VariantInput], cuped_arms: dict[str, CupedArm] | None = None
) -> tuple[list[np.ndarray], np.ndarray | None]:
    inp = AnalysisInput("seeded", "bayesian", arms, primary_metric=metric, random_seed=7, samples=3)
    _, draws, control_denominator = _draw_bayesian_samples(inp, arms, cuped_arms=cuped_arms)
    return draws, control_denominator


def test_seeded_conversion_draws() -> None:
    draws, _ = seeded_draws("conversion_rate", CONVERSION_ARMS)
    expected = [
        [0.10137408, 0.09630376, 0.09474212],
        [0.12163042, 0.11427253, 0.10744014],
        [0.09921391, 0.09440939, 0.09409005],
    ]
    np.testing.assert_allclose(draws, expected, rtol=RTOL)


def test_seeded_arpu_draws() -> None:
    arms = [
        VariantInput("control", 50, 20, 500.0, 6000.0, is_control=True),
        VariantInput("B", 50, 22, 550.0, 7500.0),
    ]
    draws, _ = seeded_draws("arpu", arms)
    expected = [
        [10.03868359, 10.88672576, 9.66815235],
        [11.57444790, 9.99545924, 10.60913127],
    ]
    np.testing.assert_allclose(draws, expected, rtol=RTOL)


def ratio_arm(
    name: str, numerator: float, squares: float, cross: float, is_control: bool = False
) -> VariantInput:
    return VariantInput(
        name,
        100,
        numerator_sum=numerator,
        numerator_sum_squares=squares,
        denominator_sum=200.0,
        denominator_sum_squares=500.0,
        numerator_denominator_sum=cross,
        is_control=is_control,
    )


def test_seeded_ratio_draws() -> None:
    arms = [
        ratio_arm("control", 90.0, 130.0, 210.0, is_control=True),
        ratio_arm("constant", 100.0, 125.0, 250.0),
        ratio_arm("C", 110.0, 160.0, 240.0),
    ]
    draws, _ = seeded_draws("ratio", arms)
    expected = [
        [0.45004018, 0.45975814, 0.44104564],
        [0.50000000, 0.50000000, 0.50000000],
        [0.51923676, 0.53429455, 0.51574608],
    ]
    np.testing.assert_allclose(draws, expected, rtol=RTOL)


def test_seeded_cuped_draws() -> None:
    cuped_arms = {
        "control": CupedArm(0.101, 0.08, 80.0, 1000, theta_x_se=0.005, pool_loading=(0.002, 0.001)),
        "B": CupedArm(0.119, 0.09, 90.0, 1000, theta_x_se=0.006, pool_loading=(0.003, 0.001)),
        "C": CupedArm(0.090, 0.07, 70.0, 1000, theta_x_se=0.004, pool_loading=(0.001, 0.003)),
    }
    draws, control_denominator = seeded_draws("conversion_rate", CONVERSION_ARMS, cuped_arms)
    expected = [
        [0.10153837, 0.11307123, 0.09654868],
        [0.12412708, 0.10543023, 0.11564857],
        [0.09189529, 0.08778807, 0.06642559],
    ]
    np.testing.assert_allclose(draws, expected, rtol=RTOL)
    assert control_denominator is not None
    np.testing.assert_allclose(control_denominator, [0.09459124, 0.10908845, 0.09736968], rtol=RTOL)
