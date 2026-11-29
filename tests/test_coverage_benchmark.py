"""Guardrails for the published coverage experiment, not coverage numerics."""

from __future__ import annotations

import importlib.util
import pathlib
import sys

import numpy as np
import pytest


@pytest.fixture(scope="module")
def coverage_benchmark():
    path = pathlib.Path(__file__).parents[1] / "benchmarks" / "run_coverage_sweep.py"
    spec = importlib.util.spec_from_file_location("_coverage_benchmark", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_in_support_test_draws_stay_in_fitted_range(coverage_benchmark):
    X, _ = coverage_benchmark._sample(3, 60)
    Xt, yt = coverage_benchmark._sample_test(4, X, n=300, domain="in-support")

    assert Xt.shape == (300, X.shape[1])
    assert yt.shape == (300,)
    assert np.all(Xt >= X.min(axis=0))
    assert np.all(Xt <= X.max(axis=0))


def test_sampler_gate_marks_invalid_replicates_and_excludes_them(coverage_benchmark):
    class FakeSI:
        def __init__(self, random_state=None, **kwargs):
            self.random_state = random_state

        def fit(self, X, y):
            self.min_ess_ = 20.0 if self.random_state == 20_001 else 250.0
            self.max_rhat_ = 1.01
            self.sigma2_ = 0.25
            return self

        def predict(self, X, return_std=False):
            mean = np.zeros(len(X))
            return (mean, np.ones(len(X))) if return_std else mean

    result = coverage_benchmark.sweep(
        FakeSI, 20, 2, n_test=10, check_sampler=True
    )

    assert result.n_valid == 1
    assert result.n_invalid == 1
    assert result.invalid[0][0] == 1
    assert "min_ess_" in result.invalid[0][1]
    with pytest.raises(RuntimeError, match="coverage is invalid"):
        result.require_valid()


def test_sampler_gate_rejects_missing_or_bad_diagnostics(coverage_benchmark):
    class Model:
        min_ess_ = 100.0
        max_rhat_ = 1.05

    assert coverage_benchmark._sampler_problem(Model()) is None
    Model.max_rhat_ = np.nan
    assert "non-finite" in coverage_benchmark._sampler_problem(Model())
