"""Focused posterior-predictive tests for multiclass scale integration."""

from __future__ import annotations

import warnings

import numpy as np

from srae import SRAEClassifierSI
from srae.scale_integration import _multiclass_si_seed_streams


def _multiclass_data():
    rng = np.random.default_rng(12)
    X = rng.normal(size=(45, 2))
    # All heads see both outcomes, while the deliberately weak signal keeps the
    # short test chains numerically benign.
    y = np.arange(len(X)) % 3
    return X, y


def _fit_multiclass_si(random_state):
    X, y = _multiclass_data()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return SRAEClassifierSI(
            feature_types="linear",
            interactions=False,
            n_samples=8,
            n_burn=4,
            n_chains=1,
            max_iter=20,
            random_state=random_state,
        ).fit(X, y)


def test_multiclass_si_uses_unique_reproducible_head_seed_streams():
    """OvR MH chains and posterior prediction must not share one RNG stream."""
    first = _fit_multiclass_si(71)
    second = _fit_multiclass_si(71)

    assert len(set(first._si_head_fit_seeds_)) == len(first.classes_)
    assert len(set(first._si_head_prediction_seeds_)) == len(first.classes_)
    assert set(first._si_head_fit_seeds_).isdisjoint(
        first._si_head_prediction_seeds_
    )
    assert tuple(e.random_state for e in first.estimators_) == first._si_head_fit_seeds_
    assert tuple(
        e._si_prediction_seed_ for e in first.estimators_
    ) == first._si_head_prediction_seeds_

    # A fixed parent seed partitions the streams identically across fits, and
    # therefore preserves deterministic posterior-predictive probabilities.
    assert first._si_head_fit_seeds_ == second._si_head_fit_seeds_
    assert first._si_head_prediction_seeds_ == second._si_head_prediction_seeds_
    X, _ = _multiclass_data()
    assert np.allclose(first.predict_proba(X[:8]), second.predict_proba(X[:8]))


def _posterior_head(variance, prediction_seed, n_draws=128):
    """A minimal fitted SI head with one known design coefficient."""
    head = SRAEClassifierSI(random_state=prediction_seed)
    head._coerce = lambda X: np.asarray(X, dtype=float)
    head._design = lambda X: np.asarray(X, dtype=float)
    head.beta_ = np.array([0.0])
    head.Sigma_ = np.array([[variance]])
    head.samples_ = [
        {"beta": np.array([0.0]), "Sigma": np.array([[variance]])}
        for _ in range(n_draws)
    ]
    head._si_prediction_seed_ = prediction_seed
    return head


def _posterior_parent(first_head_variance):
    """A three-head SI parent whose only changing quantity is ``Sigma``."""
    parent = SRAEClassifierSI(random_state=41)
    parent.multiclass_link = "softmax"
    parent._coerce_predict = lambda X: np.asarray(X, dtype=float)
    _, prediction_seeds = _multiclass_si_seed_streams(parent.random_state, 3)
    parent._si_head_prediction_seeds_ = prediction_seeds
    parent.estimators_ = [
        _posterior_head(first_head_variance, prediction_seeds[0]),
        _posterior_head(0.0, prediction_seeds[1]),
        _posterior_head(0.0, prediction_seeds[2]),
    ]
    return parent


def test_multiclass_si_softmax_uses_stored_laplace_covariance():
    """Changing only a head's Sigma must change its posterior predictive."""
    X = np.ones((3, 1))
    no_uncertainty = _posterior_parent(0.0).predict_proba(X)
    with_uncertainty = _posterior_parent(16.0).predict_proba(X)

    # Without posterior covariance all three equal mean logits give 1 / 3.
    assert np.allclose(no_uncertainty, 1.0 / 3.0)
    # The old path used only Z @ beta and would return exactly the same result.
    assert not np.allclose(with_uncertainty, no_uncertainty)
    assert with_uncertainty[0, 0] > no_uncertainty[0, 0] + 0.05
    # Repeated rows and repeated calls share the same reproducible MC estimate.
    assert np.allclose(with_uncertainty, with_uncertainty[[0]])
    assert np.allclose(
        with_uncertainty, _posterior_parent(16.0).predict_proba(X)
    )
