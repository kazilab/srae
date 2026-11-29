"""Measure in-support predictive-interval coverage against sample size.

Run from the repository root with::

    python benchmarks/run_coverage_sweep.py             # 40 replicates
    python benchmarks/run_coverage_sweep.py --reps 10   # quicker

The default test design samples a new Gaussian covariate conditional on every
coordinate being within the fitted training range.  That isolates in-support
interval calibration from the spline extrapolation/clamping policy.  Use
``--test-domain population`` to include extrapolation in a separate, explicitly
labelled experiment.

The SI comparison is intentionally stricter than an ordinary benchmark: every
replicate must pass its own ESS / split-Rhat gate before an aggregate SI
coverage number is printed.  A failed chain invalidates the comparison rather
than silently contributing a confident-looking interval.  The default sampler
settings are more conservative than the estimator defaults because this is a
published calibration experiment, not an interactive fit.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import pathlib
import sys

import numpy as np
from scipy.stats import norm

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from srae import SRAERegressor, SRAERegressorSI  # noqa: E402


SIGMA = 0.5
LEVEL = 0.90
N_TEST = 400
MIN_ESS = 100.0
MAX_RHAT = 1.05


@dataclass(frozen=True)
class SweepResult:
    """Aggregate result, with invalid SI replicates retained for inspection."""

    coverage: float
    sigma2: float
    n_valid: int
    n_invalid: int
    invalid: tuple[tuple[int, str], ...] = ()

    @property
    def is_valid(self):
        return self.n_invalid == 0 and self.n_valid > 0

    def require_valid(self, label="scale-integrated"):
        """Raise rather than permit a convergence-failed result to be quoted."""
        if self.is_valid:
            return
        details = "; ".join(
            f"replicate {replicate}: {reason}"
            for replicate, reason in self.invalid
        ) or "no valid replicates"
        raise RuntimeError(
            f"{label} coverage is invalid: {self.n_invalid} of "
            f"{self.n_valid + self.n_invalid} replicates failed sampler "
            f"diagnostics ({details}). Increase --si-samples / --si-burn / "
            f"--si-chains, then rerun."
        )


def _additive(X):
    return 1.2 * np.sin(1.5 * X[:, 0]) + 0.8 * X[:, 1] - 0.5 * X[:, 2]


def _sample(seed, n, sigma=SIGMA, p=3):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    return X, _additive(X) + rng.normal(0, sigma, n)


def _sample_test(seed, X_train, n=N_TEST, sigma=SIGMA, domain="in-support"):
    """Draw a fresh test response, optionally conditional on fitted support.

    ``in-support`` draws from the original Normal design conditional on the
    coordinate-wise training range.  This is deliberately not a population
    coverage estimate: ``population`` is available for that extrapolation-
    mixed experiment, but its results must not be confused with in-support
    spline calibration.
    """
    rng = np.random.default_rng(seed)
    X_train = np.asarray(X_train, dtype=float)
    if domain == "population":
        X = rng.normal(size=(n, X_train.shape[1]))
    elif domain == "in-support":
        lo = X_train.min(axis=0)
        hi = X_train.max(axis=0)
        accepted = []
        remaining = int(n)
        # Rejection sampling preserves the stated Gaussian design while making
        # the calibration target conditional on the model's fitted support.
        for _ in range(10_000):
            if remaining == 0:
                break
            proposal = rng.normal(
                size=(max(128, 2 * remaining), X_train.shape[1])
            )
            keep = proposal[np.all((proposal >= lo) & (proposal <= hi), axis=1)]
            if keep.size:
                keep = keep[:remaining]
                accepted.append(keep)
                remaining -= len(keep)
        if remaining:
            raise RuntimeError("could not draw enough in-support test points")
        X = np.concatenate(accepted, axis=0)
    else:
        raise ValueError("domain must be 'in-support' or 'population'")
    return X, _additive(X) + rng.normal(0, sigma, len(X))


def _sampler_problem(model, min_ess=MIN_ESS, max_rhat=MAX_RHAT):
    """Return a precise diagnostic failure reason, or ``None`` when usable."""
    ess = getattr(model, "min_ess_", None)
    rhat = getattr(model, "max_rhat_", None)
    problems = []
    if ess is None or not np.isfinite(ess):
        problems.append("min_ess_ is missing or non-finite")
    elif ess < min_ess:
        problems.append(f"min_ess_={ess:.1f} < {min_ess:.1f}")
    if rhat is None or not np.isfinite(rhat):
        problems.append("max_rhat_ is missing or non-finite")
    elif rhat > max_rhat:
        problems.append(f"max_rhat_={rhat:.3f} > {max_rhat:.3f}")
    return "; ".join(problems) or None


def sweep(
    cls,
    n,
    reps,
    *,
    n_test=N_TEST,
    test_domain="in-support",
    check_sampler=False,
    min_ess=MIN_ESS,
    max_rhat=MAX_RHAT,
    sampler_seed=20_000,
    **kw,
):
    """Return coverage, retaining only sampler-valid SI replicates.

    Invalid runs are recorded in :class:`SweepResult`.  Call
    :meth:`SweepResult.require_valid` to make them fatal, which ``main`` does
    by default.  There is deliberately no warning filter here: estimator
    convergence warnings remain visible in the benchmark log.
    """
    z = norm.ppf(0.5 + LEVEL / 2)
    cov, s2, invalid = [], [], []
    for r in range(reps):
        X, y = _sample(500 + r, n)
        Xt, yt = _sample_test(9000 + r, X, n=n_test, domain=test_domain)
        fit_kw = dict(interactions=False, **kw)
        if check_sampler:
            fit_kw.setdefault("random_state", sampler_seed + r)
        m = cls(**fit_kw).fit(X, y)
        if check_sampler:
            problem = _sampler_problem(m, min_ess=min_ess, max_rhat=max_rhat)
            if problem:
                invalid.append((r, problem))
                continue
        mean, std = m.predict(Xt, return_std=True)
        cov.append(np.mean(np.abs(yt - mean) <= z * std))
        s2.append(float(getattr(m, "sigma2_", np.nan)))
    return SweepResult(
        coverage=float(np.mean(cov)) if cov else float("nan"),
        sigma2=float(np.mean(s2)) if s2 else float("nan"),
        n_valid=len(cov),
        n_invalid=len(invalid),
        invalid=tuple(invalid),
    )


def _positive_int(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def _print_result(n, result):
    coverage = "--" if not np.isfinite(result.coverage) else f"{result.coverage * 100:5.1f}%"
    sigma2 = "--" if not np.isfinite(result.sigma2) else f"{result.sigma2:7.3f}"
    print(f"{n:8d} {coverage:>10} {sigma2:>9}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=_positive_int, default=40,
                    help="replicates per sample size (default 40)")
    ap.add_argument("--n-test", type=_positive_int, default=N_TEST,
                    help=f"fresh test rows per replicate (default {N_TEST})")
    ap.add_argument("--test-domain", choices=("in-support", "population"),
                    default="in-support",
                    help="in-support is the default calibration target; population includes extrapolation")
    ap.add_argument("--si-samples", type=_positive_int, default=4000,
                    help="retained SI draws per chain (default 4000)")
    ap.add_argument("--si-burn", type=_positive_int, default=2000,
                    help="SI burn-in iterations per chain (default 2000)")
    ap.add_argument("--si-chains", type=_positive_int, default=4,
                    help="independent SI chains (default 4; must be at least 2)")
    ap.add_argument("--si-seed", type=int, default=20_000,
                    help="base random seed for independent SI replicate chains")
    ap.add_argument("--min-ess", type=float, default=MIN_ESS,
                    help=f"per-replicate minimum ESS gate (default {MIN_ESS:g})")
    ap.add_argument("--max-rhat", type=float, default=MAX_RHAT,
                    help=f"per-replicate maximum split-Rhat gate (default {MAX_RHAT:g})")
    ap.add_argument("--allow-invalid", action="store_true",
                    help="report invalid SI replicates without failing; never quote their aggregate")
    args = ap.parse_args(argv)
    if args.si_chains < 2:
        ap.error("--si-chains must be at least 2 so split-Rhat is defined")
    if args.min_ess <= 0 or not np.isfinite(args.min_ess):
        ap.error("--min-ess must be finite and positive")
    if not np.isfinite(args.max_rhat) or args.max_rhat <= 0:
        ap.error("--max-rhat must be finite and positive")

    print(
        f"nominal {LEVEL:.0%} predictive intervals; test domain={args.test_domain}; "
        f"sigma={SIGMA} (true sigma^2={SIGMA**2:.2f}); reps={args.reps}"
    )
    print(f"{'n_train':>8} {'coverage':>10} {'sigma2_':>9}")
    plain_results = {}
    for n in (60, 100, 200, 400):
        result = sweep(
            SRAERegressor, n, args.reps, n_test=args.n_test,
            test_domain=args.test_domain,
        )
        plain_results[n] = result
        _print_result(n, result)

    plain = plain_results[100]
    integ = sweep(
        SRAERegressorSI,
        100,
        args.reps,
        n_test=args.n_test,
        test_domain=args.test_domain,
        check_sampler=True,
        min_ess=args.min_ess,
        max_rhat=args.max_rhat,
        sampler_seed=args.si_seed,
        n_samples=args.si_samples,
        n_burn=args.si_burn,
        n_chains=args.si_chains,
    )
    print(f"\nat n=100: Type-II {plain.coverage * 100:.1f}%")
    if integ.is_valid:
        print(
            f"at n=100: scale-integrated {integ.coverage * 100:.1f}% "
            f"({integ.n_valid}/{args.reps} sampler-valid replicates; "
            f"ESS >= {args.min_ess:g}, Rhat <= {args.max_rhat:g})"
        )
    else:
        print(
            "at n=100: scale-integrated result INVALID "
            f"({integ.n_invalid}/{args.reps} failed ESS/Rhat gates)"
        )
        for replicate, reason in integ.invalid:
            print(f"  replicate {replicate}: {reason}")
        if not args.allow_invalid:
            integ.require_valid()


if __name__ == "__main__":
    main()
