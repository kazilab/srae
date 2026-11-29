"""Regression test for the full logistic Laplace-evidence optimization."""

import numpy as np

from srae.inference import (
    BlockSpec,
    _laplace_evidence_and_gradient,
    fit_logistic_eb,
)


def test_logistic_precision_is_stationary_for_reported_laplace_evidence():
    """The old posterior-moment fixed point left a visible log-kappa slope.

    This deliberately small sample makes the derivative through IRLS curvature
    material, while avoiding a boundary optimum.
    """
    rng = np.random.default_rng(41)
    x = rng.normal(size=20)
    Z = np.column_stack([np.ones(len(x)), x])
    y = (rng.uniform(size=len(x)) < 1.0 / (1.0 + np.exp(-(-0.7 + 1.2 * x)))).astype(float)

    intercept = BlockSpec("(intercept)", slice(0, 1), np.array([0.0]))
    intercept.kap = 1e-6
    slope = BlockSpec("x", slice(1, 2), np.array([0.0]))
    out = fit_logistic_eb(Z, y, [intercept, slope], max_iter=200, tol=1e-10)

    evidence, gradient, *_ = _laplace_evidence_and_gradient(
        Z, y, [intercept, slope], out["beta"]
    )
    h = 1e-5
    log_kappa = np.log(slope.kap)
    slope.kap = np.exp(log_kappa + h)
    high = _laplace_evidence_and_gradient(Z, y, [intercept, slope], out["beta"])[0]
    slope.kap = np.exp(log_kappa - h)
    low = _laplace_evidence_and_gradient(Z, y, [intercept, slope], out["beta"])[0]
    slope.kap = np.exp(log_kappa)

    finite_difference = (high - low) / (2.0 * h)
    assert np.isclose(gradient[0], finite_difference, atol=1e-6)
    assert abs(gradient[0]) < 1e-5
    assert np.isclose(evidence, out["evidence"])
