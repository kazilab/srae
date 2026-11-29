"""Independent regression cases from the algorithm audit."""

import warnings

import numpy as np
import pytest
from scipy.linalg import eigvalsh
from scipy.stats import norm

from conftest import make
from srae import SRAERegressor, SRAERegressorSI
from srae.blocks import SplineBlock
from srae.inference import BlockSpec, _gaussian_null_log_evidence
from srae.scale_integration import (
    _chain_diagnostics, _mh_global_gaussian, _mh_global_logistic,
    _scale_start, _warn_if_unconverged,
)

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")


@pytest.mark.parametrize("scale", [0.0, 1e-9, 1e-7, 1.0])
def test_noise_only_baseline_uses_actual_rss_at_variance_floor(scale):
    residuals = np.random.default_rng(14).normal(size=80) * scale
    variance = max(float(residuals @ residuals) / len(residuals), 1e-12)
    expected = norm.logpdf(residuals, scale=np.sqrt(variance)).sum()
    assert _gaussian_null_log_evidence(residuals) == pytest.approx(expected, abs=1e-10)


@pytest.mark.parametrize("scale", [0.0, 1e-9, 1e-7])
def test_constant_and_tiny_responses_do_not_invent_interactions(scale):
    rng = np.random.default_rng(10)
    X = rng.normal(size=(160, 3))
    y = scale * (np.sin(X[:, 0]) + .2 * rng.normal(size=len(X)))
    assert SRAERegressor().fit(X, y).interactions_ == []


def test_constant_response_has_no_structure_or_factor_misfit(regressor_cls):
    rng = np.random.default_rng(10)
    X = np.column_stack([np.tile(np.arange(4), 40), rng.normal(size=(160, 2))])
    y = np.full(len(X), 3.0)
    model = make(regressor_cls, interactions="auto").fit(X, y)
    assert model.interactions_ == []
    assert model.needs_factor_ == []
    assert np.allclose(model.predict(X), y)


@pytest.mark.parametrize("shape", [.1, .2])
@pytest.mark.parametrize("seed", range(5))
def test_skewed_spline_null_space_contains_only_a_straight_line(shape, seed):
    x = np.random.default_rng(seed).gamma(shape, size=300)
    block = SplineBlock()
    Z = block.fit(x)
    null = block.s_ == 0
    assert null.sum() == 1
    assert Z.shape[1] == len(block.t_) - block.degree - 2
    grid = np.linspace(x.min(), x.max(), 501)
    values = block.transform(grid)[:, null]
    linear = np.column_stack([np.ones(len(grid)), grid])
    error = values - linear @ np.linalg.lstsq(linear, values, rcond=None)[0]
    assert np.max(abs(error)) < 1e-10 * max(1., np.max(abs(values)))


def test_rotated_spline_penalty_remains_the_integrated_roughness():
    x = np.random.default_rng(8).gamma(2., size=300)
    block = SplineBlock()
    block.fit(x)
    omega = block._penalty_matrix(len(block.t_) - block.degree - 1)
    expected = block.U_.T @ omega @ block.U_ / eigvalsh(omega)[-1]
    actual = np.diag(block.s_ * block.scale_**2)
    assert np.allclose(expected, actual, rtol=1e-7, atol=1e-12)


@pytest.mark.parametrize("mean", [-1000., -5., 5., 1000.])
@pytest.mark.parametrize("task", ["gaussian", "logistic"])
def test_all_retained_scale_draws_respect_both_bounds(task, mean):
    rng = np.random.default_rng(3)
    Z = rng.normal(size=(35, 1))
    block = BlockSpec("x", slice(0, 1), np.array([0.]))
    kw = dict(n_samples=30, n_burn=20, log_f_prior_mean=mean,
              min_f=1., max_f=50., rng=11)
    if task == "gaussian":
        y = .3*Z[:, 0] + rng.normal(size=len(Z))
        samples, _, _ = _mh_global_gaussian(Z, y, [block], 1., [1.], [1.], **kw)
        keys = ("f_lam", "f_kap", "f_sig")
    else:
        samples, _, _ = _mh_global_logistic(
            Z, (Z[:, 0] > 0).astype(float), [block], [1.], [1.], **kw)
        keys = ("f_lam", "f_kap")
    assert len(samples) == 30
    assert all(1. <= sample[key] <= 50. for sample in samples for key in keys)


@pytest.mark.parametrize("lower,upper", [(0., 50.), (-1., 50.), (2., 1.),
                                         (1., 1.), (1., np.inf), (np.nan, 50.)])
def test_invalid_scale_support_is_rejected(lower, upper):
    with pytest.raises(ValueError, match="scale bounds"):
        _scale_start(lower, upper, 0.)


def test_fixed_noise_is_excluded_from_convergence_diagnostics():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(35, 1)); y = .3*X[:, 0] + rng.normal(size=35)
    model = SRAERegressorSI(
        feature_types="linear", interactions=False, sample_sigma=False,
        n_chains=2, n_samples=20, n_burn=10, random_state=7,
    ).fit(X, y)
    assert set(model.ess_) == set(model.rhat_) == {"f_lam", "f_kap"}
    assert model.min_ess_ == min(model.ess_.values())
    # A fixed noise coordinate must not manufacture an alarm when the active
    # coordinates are independent draws with excellent ESS and R-hat.
    chains = [[dict(f_lam=float(a), f_kap=float(b), f_sig=1.)
               for a, b in np.random.default_rng(seed).lognormal(size=(1000, 2))]
              for seed in (1, 2, 3, 4)]
    ess, rhat = _chain_diagnostics(chains, tuple(model.ess_))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _warn_if_unconverged(ess, rhat, 4000)
    assert not caught
