"""Sequential and ARPU planning do not depend on the unit, across the whole float range (#160).

Plans depend only on the standardised effect ``delta / sd`` and ``tau / sd``, so rescaling the
baseline mean and sd by ``c`` (and an explicit tau by ``c``) must leave every sample size and
power unchanged. Squaring ``sd`` or ``tau`` in the original unit used to underflow or overflow:
a mean of 1e-160 planned 2 users per arm, and 1e160 returned power NaN.
"""

import math
from statistics import NormalDist

import pytest

from abwise.planning import _msprt_boundary, _msprt_power_for_variance


def _reference_boundary_power(v, delta, tau, alpha, v_true=None):
    """The textbook form of the mSPRT power, valid wherever nothing overflows."""
    t2 = tau * tau
    c = math.sqrt(2 * v * (v + t2) / t2 * (math.log(1 / alpha) + 0.5 * math.log((v + t2) / v)))
    sd = math.sqrt(v if v_true is None else v_true)
    nd = NormalDist()
    return (1 - nd.cdf((c - delta) / sd)) + nd.cdf((-c - delta) / sd)


@pytest.mark.parametrize(
    ("v", "tau", "delta"),
    [(1e-8, 1e-3, 0.0), (1.0, 1.0, 0.3), (100.0, 30.0, 5.0)],
)
def test_scale_free_boundary_matches_the_textbook_form(v, tau, delta):
    got = _msprt_power_for_variance(v, delta, tau, 0.05)
    want = _reference_boundary_power(v, delta, tau, 0.05)
    assert got == pytest.approx(want, rel=1e-9, abs=1e-12)


def test_boundary_satisfies_the_mixture_likelihood_ratio():
    # Lambda(c) = sqrt(v / (v + tau^2)) exp(tau^2 c^2 / (2 v (v + tau^2))) = 1 / alpha, checked
    # in logs with v = 1 and tau = 1 / x: log Lambda = -0.5 log1p(1/x^2) + c^2 / (2 (1 + x^2)).
    alpha, x = 1e-10, 1.0
    c = _msprt_boundary(1.0, 1.0 / x, alpha)
    assert math.isfinite(c) and c > 0
    log_lambda = -0.5 * math.log1p(x**-2) + c * c / (2 * (1 + x * x))
    assert log_lambda == pytest.approx(-math.log(alpha), rel=1e-9, abs=1e-12)
