"""Empirical-Bayes inference engines.

Model:  y = Z beta + eps  (Gaussian)   or   y ~ Bernoulli(sigmoid(Z beta))
Prior:  beta_i ~ N(0, 1 / a_i),  a_i = lambda_j s_i (penalized dirs)
                                  a_i = kappa_j     (null dirs)

For the Gaussian model, hyperparameters (lambda_j, kappa_j, sigma^2) are
optimized by EM on the log marginal likelihood. Each M-step has closed form:

    lambda_j <- r_j / sum_i s_i (beta_i^2 + Sigma_ii)      [penalized dirs]
    kappa_j  <- m_j / sum_i (beta_i^2 + Sigma_ii)          [null dirs]
    sigma^2  <- (||y - Z beta||^2 + tr(Z Sigma Z')) / n

The binary logistic engine uses a Laplace approximation and directly optimizes
that approximate evidence over its precision parameters. The joint
multinomial and pooled logistic variants retain their documented approximate
moment updates. These procedures estimate continuous shrinkage parameters
without a cross-validated grid, but they do not determine structural choices
such as basis resolution or interaction-screening thresholds.
"""

from __future__ import annotations

import warnings

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import minimize

__all__ = ["BlockSpec", "fit_gaussian_eb", "fit_logistic_eb",
           "fit_multinomial_eb", "screen_logistic_laplace"]

_A_MIN, _A_MAX = 1e-10, 1e12


class BlockSpec:
    """Bookkeeping for one block inside the stacked design matrix."""

    #: When False, EM / shared-precision updates leave ``lam`` / ``kap`` alone.
    #: The intercept uses a fixed nearly-flat prior; see ``_InterceptSpec``.
    updates_hypers = True

    def __init__(self, name, sl, s):
        self.name = name
        self.sl = sl                      # slice into columns of Z
        self.s = np.asarray(s, float)     # penalty eigenvalues (0 => null dir)
        self.pen = self.s > 0
        self.lam = 1.0
        self.kap = 1.0

    def precisions(self):
        a = np.where(self.pen, self.lam * self.s, self.kap)
        return np.clip(a, _A_MIN, _A_MAX)

    def em_update(self, beta_b, diagSigma_b):
        if not self.updates_hypers:
            return
        e2 = beta_b**2 + diagSigma_b
        if self.pen.any():
            denom = float(np.sum(self.s[self.pen] * e2[self.pen]))
            self.lam = np.clip(self.pen.sum() / max(denom, 1e-300), _A_MIN, _A_MAX)
        if (~self.pen).any():
            denom = float(np.sum(e2[~self.pen]))
            self.kap = np.clip((~self.pen).sum() / max(denom, 1e-300), _A_MIN, _A_MAX)

    def edf(self, a, diagSigma_b, scale=1.0):
        """Effective degrees of freedom: tr(I - A Sigma) over the block.
        For the Gaussian case Sigma passed in is the posterior covariance."""
        return float(np.sum(1.0 - a * diagSigma_b / scale))


#: Relative diagonal jitter above which ``_cho`` stops being a rounding-level
#: repair and starts changing the answer, so the caller is told.
_JITTER_WARN = 1e-8


def _cho(H, what="posterior precision"):
    """``cho_factor`` with escalating diagonal jitter for ill-conditioned ``H``.

    Every matrix factorized in this module is a Gram matrix plus a positive
    diagonal precision, so it is positive definite in exact arithmetic.
    ``cho_factor`` can still fail on a near-collinear design once some
    :math:`a_i` is small enough that rounding dominates the smallest
    eigenvalue -- and failing there aborts a whole fit mid-EM for a condition
    that a rounding-level ridge repairs.

    A factor is returned rather than an ``lstsq`` solution because callers need
    the log-determinant, which a least-squares solve does not provide.  Jitter
    below ``_JITTER_WARN`` is numerically invisible; at or above it the result
    is perturbed enough to say so.
    """
    try:
        return cho_factor(H, lower=True)
    except np.linalg.LinAlgError:
        pass
    scale = float(np.mean(np.abs(np.diag(H))))
    if not np.isfinite(scale) or scale <= 0.0:
        scale = 1.0
    eye = np.eye(H.shape[0])
    for eps in (1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2):
        try:
            out = cho_factor(H + (eps * scale) * eye, lower=True)
        except np.linalg.LinAlgError:
            continue
        if eps >= _JITTER_WARN:
            warnings.warn(
                f"{what} needed a relative ridge of {eps:g} to factorize; the "
                f"design is close to collinear and the fit is regularized "
                f"beyond the estimated hyperparameters.",
                RuntimeWarning,
                stacklevel=3,
            )
        return out
    raise np.linalg.LinAlgError(
        f"{what} is not positive definite even with a 1e-2 relative ridge; "
        f"check the design for duplicated or constant columns."
    )


def _assemble_precision(blocks):
    return np.concatenate([b.precisions() for b in blocks])


def _gaussian_null_log_evidence(residuals):
    """Profile likelihood of zero-mean Gaussian noise, with the engine's floor.

    At the variance floor RSS / sigma2 need not equal n. Substituting n
    there invents evidence for a candidate when the residuals are tiny or
    exactly zero. The residual model has no additional fitted intercept.
    """
    residuals = np.asarray(residuals, dtype=float)
    n = residuals.size
    rss = float(residuals @ residuals)
    sigma2 = max(rss / n, 1e-12)
    return float(-0.5 * (n * np.log(2 * np.pi * sigma2) + rss / sigma2))


def fit_gaussian_eb(Z, y, blocks, max_iter=200, tol=1e-5, verbose=False):
    """EM / evidence maximization for the Gaussian additive model.

    Returns dict with beta, Sigma, sigma2, evidence trace, per-block edf.
    """
    Z = np.asarray(Z, float)
    y = np.asarray(y, float)
    n, p = Z.shape
    M = Z.T @ Z
    Zty = Z.T @ y
    yty = float(y @ y)
    sigma2 = max(float(np.var(y)), 1e-12)
    Ieye = np.eye(p)

    history = []
    prev = -np.inf
    it = -1        # bound even when max_iter == 0; n_iter is then 0
    for it in range(max_iter):
        a = _assemble_precision(blocks)
        H = M / sigma2 + np.diag(a)
        c, low = _cho(H, "Gaussian posterior precision")
        beta = cho_solve((c, low), Zty / sigma2)
        Sigma = cho_solve((c, low), Ieye)
        dSig = np.diag(Sigma).copy()

        resid = y - Z @ beta
        rss = float(resid @ resid)
        logdetH = 2.0 * float(np.sum(np.log(np.diag(c))))
        evidence = (
            -0.5 * n * np.log(2 * np.pi * sigma2)
            - 0.5 * rss / sigma2
            - 0.5 * float(beta @ (a * beta))
            + 0.5 * float(np.sum(np.log(a)))
            - 0.5 * logdetH
        )
        history.append(evidence)

        # EM updates
        for b in blocks:
            b.em_update(beta[b.sl], dSig[b.sl])
        trZSZ = float(np.sum(Sigma * M))
        sigma2 = max((rss + trZSZ) / n, 1e-12)

        if verbose:
            print(f"iter {it:3d}  evidence {evidence:.4f}  sigma2 {sigma2:.5f}")
        if it > 2 and abs(evidence - prev) < tol * (1 + abs(prev)):
            break
        prev = evidence

    # Refresh the posterior once using the final M-step hyperparameters so the
    # returned coefficients, covariance, sigma2, evidence, and edf are
    # synchronized.  Without this refresh, beta/Sigma correspond to the
    # previous hyperparameter values.
    a = _assemble_precision(blocks)
    H = M / sigma2 + np.diag(a)
    c, low = _cho(H, "Gaussian posterior precision")
    beta = cho_solve((c, low), Zty / sigma2)
    Sigma = cho_solve((c, low), Ieye)
    resid = y - Z @ beta
    rss = float(resid @ resid)
    logdetH = 2.0 * float(np.sum(np.log(np.diag(c))))
    evidence = (
        -0.5 * n * np.log(2 * np.pi * sigma2)
        - 0.5 * rss / sigma2
        - 0.5 * float(beta @ (a * beta))
        + 0.5 * float(np.sum(np.log(a)))
        - 0.5 * logdetH
    )
    history.append(evidence)
    edf = {b.name: b.edf(a[b.sl], np.diag(Sigma)[b.sl]) for b in blocks}
    return dict(
        beta=beta, Sigma=Sigma, sigma2=sigma2, evidence=evidence,
        history=np.array(history), edf=edf, n_iter=it + 1,
    )


def _sigmoid(x):
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    e = np.exp(x[~pos])
    out[~pos] = e / (1.0 + e)
    return out


def _map_logistic(Z, y, a, beta0, max_newton=50, tol=1e-8, offset=None):
    """Penalized MAP estimate via damped Newton (IRLS).

    ``offset`` adds a fixed contribution to the linear predictor, which is how
    a candidate block is fitted at a frozen main-effect fit during screening.
    """
    beta = beta0.copy()
    p_dim = Z.shape[1]
    Ieye = np.eye(p_dim)
    off = 0.0 if offset is None else np.asarray(offset, float)

    def objective(b):
        eta = Z @ b + off
        # log-lik: sum y*eta - log(1+exp(eta)), stable form
        ll = float(y @ eta - np.sum(np.logaddexp(0.0, eta)))
        return ll - 0.5 * float(b @ (a * b))

    obj = objective(beta)
    for _ in range(max_newton):
        eta = Z @ beta + off
        mu = _sigmoid(eta)
        w = np.clip(mu * (1 - mu), 1e-10, None)
        grad = Z.T @ (y - mu) - a * beta
        H = (Z.T * w) @ Z + np.diag(a)
        c, low = _cho(H, "logistic Newton Hessian")
        step = cho_solve((c, low), grad)
        t, improved = 1.0, False
        for _ls in range(30):
            cand = beta + t * step
            cobj = objective(cand)
            if cobj >= obj - 1e-12:
                improved = True
                break
            t *= 0.5
        if not improved:
            # Every backtrack still lost ground, so ``step`` is not an ascent
            # direction here -- an indefinite or badly scaled Hessian.  Taking
            # the candidate anyway would move the iterate *away* from the MAP,
            # which is worse than stopping: keep the last good point and let
            # the caller work from a penalized optimum it actually reached.
            break
        beta, new_obj = cand, cobj
        if abs(new_obj - obj) < tol * (1 + abs(obj)):
            obj = new_obj
            break
        obj = new_obj

    eta = Z @ beta + off
    mu = _sigmoid(eta)
    w = np.clip(mu * (1 - mu), 1e-10, None)
    H = (Z.T * w) @ Z + np.diag(a)
    c, low = _cho(H, "logistic posterior precision")
    Sigma = cho_solve((c, low), Ieye)
    logdetH = 2.0 * float(np.sum(np.log(np.diag(c))))
    ll = float(y @ eta - np.sum(np.logaddexp(0.0, eta)))
    return beta, Sigma, ll, logdetH


def _laplace_hyperparameters(blocks):
    """Free log-precision coordinates for a Laplace evidence optimization.

    The intercept is deliberately excluded: it carries the fixed weak prior
    installed by ``_InterceptSpec``.  All other block precisions are optimized
    on their log scale, which makes the positivity constraint exact and is the
    natural coordinate for the evidence derivative.
    """
    params = []
    for b in blocks:
        if b.name == "(intercept)":
            continue
        if b.pen.any():
            params.append((b, "lam"))
        if (~b.pen).any():
            params.append((b, "kap"))
    return params


def _set_log_precisions(params, log_values):
    for (block, attr), value in zip(params, log_values):
        setattr(block, attr, float(np.clip(np.exp(value), _A_MIN, _A_MAX)))


def _log_precision_derivative(block, attr, a, p):
    """``d a / d log(parameter)`` including clipping at precision bounds."""
    out = np.zeros(p)
    local = np.zeros(block.s.size)
    if attr == "lam":
        raw = block.lam * block.s
        active = block.pen & (raw > _A_MIN) & (raw < _A_MAX)
    else:
        raw = np.full(block.s.size, block.kap)
        active = (~block.pen) & (raw > _A_MIN) & (raw < _A_MAX)
    # Away from a clipping boundary the derivative in log-precision
    # coordinates is the realized diagonal precision itself.
    local[active] = a[block.sl][active]
    out[block.sl] = local
    return out


def _laplace_evidence_and_gradient(Z, y, blocks, beta0, offset=None):
    """Laplace log evidence and its *full* log-precision gradient.

    The familiar posterior-moment update differentiates the log-determinant as
    though the IRLS weights were fixed.  Here the omitted term is retained.
    At the MAP, ``d beta / d theta = -Sigma (dA/dtheta) beta`` and the
    derivative of ``W = mu (1-mu)`` supplies the final curvature term below.
    """
    a = _assemble_precision(blocks)
    beta, Sigma, ll, logdetH = _map_logistic(Z, y, a, beta0, offset=offset)
    evidence = (
        ll
        - 0.5 * float(beta @ (a * beta))
        + 0.5 * float(np.sum(np.log(a)))
        - 0.5 * logdetH
    )

    off = 0.0 if offset is None else np.asarray(offset, float)
    eta = Z @ beta + off
    mu = _sigmoid(eta)
    w = np.clip(mu * (1.0 - mu), 1e-10, None)
    # At the artificial clipping floor W is locally constant, matching the
    # Hessian used by ``_map_logistic``.
    wprime = np.where(
        (mu * (1.0 - mu) > 1e-10), w * (1.0 - 2.0 * mu), 0.0
    )
    diag_sigma = np.diag(Sigma)
    leverage = np.einsum("ij,jk,ik->i", Z, Sigma, Z)

    grads = []
    for block, attr in _laplace_hyperparameters(blocks):
        d = _log_precision_derivative(block, attr, a, Z.shape[1])
        if not np.any(d):
            grads.append(0.0)
            continue
        # ``zv`` is ``-d eta / d theta``.  The sign in the last term follows
        # from differentiating the Laplace Hessian through the IRLS weights.
        zv = Z @ (Sigma @ (d * beta))
        grad = (
            -0.5 * float(np.dot(beta * beta, d))
            + 0.5 * float(np.sum(d / a))
            - 0.5 * float(np.dot(diag_sigma, d))
            + 0.5 * float(np.dot(leverage * wprime, zv))
        )
        grads.append(grad)
    return evidence, np.asarray(grads), beta, Sigma, a


def _maximize_logistic_laplace(Z, y, blocks, max_iter, tol, verbose=False,
                                beta0=None, offset=None):
    """Optimize the stated Laplace objective over every free precision.

    Returns the synchronized posterior at the optimizer's final point.  A
    small L-BFGS-B problem is preferable to the old moment iteration here:
    it uses the exact derivative of the approximation that is reported as
    ``evidence_`` and respects the existing finite precision bounds.
    """
    Z = np.asarray(Z, float)
    y = np.asarray(y, float)
    params = _laplace_hyperparameters(blocks)
    beta_start = np.zeros(Z.shape[1]) if beta0 is None else np.asarray(beta0, float)

    if not params:
        evidence, _, beta, Sigma, a = _laplace_evidence_and_gradient(
            Z, y, blocks, beta_start, offset=offset
        )
        return dict(beta=beta, Sigma=Sigma, a=a, evidence=evidence,
                    history=np.array([evidence]), n_iter=0)

    x0 = np.array([np.log(getattr(block, attr)) for block, attr in params])
    x0 = np.clip(x0, np.log(_A_MIN), np.log(_A_MAX))
    state = {"beta": beta_start.copy()}

    def evaluate(x):
        _set_log_precisions(params, x)
        evidence, grad, beta, Sigma, a = _laplace_evidence_and_gradient(
            Z, y, blocks, state["beta"], offset=offset
        )
        state["beta"] = beta
        return evidence, grad, beta, Sigma, a

    initial, _, initial_beta, initial_sigma, initial_a = evaluate(x0)
    history = [initial]
    last_x = x0.copy()

    if max_iter <= 0:
        return dict(beta=initial_beta, Sigma=initial_sigma, a=initial_a,
                    evidence=initial, history=np.array(history), n_iter=0)

    def objective(x):
        evidence, grad, *_ = evaluate(x)
        return -evidence, -grad

    def callback(x):
        nonlocal last_x
        evidence, _, _, _, _ = evaluate(x)
        history.append(evidence)
        last_x = np.asarray(x, float).copy()
        if verbose:
            print(f"iter {len(history) - 1:3d}  evidence {evidence:.4f}")

    result = minimize(
        objective, x0, method="L-BFGS-B", jac=True,
        bounds=[(np.log(_A_MIN), np.log(_A_MAX))] * len(params),
        callback=callback,
        options={"maxiter": int(max_iter), "ftol": float(tol), "gtol": float(tol)},
    )
    _set_log_precisions(params, result.x)
    evidence, _, beta, Sigma, a = _laplace_evidence_and_gradient(
        Z, y, blocks, state["beta"], offset=offset
    )
    if not np.allclose(last_x, result.x, rtol=0.0, atol=1e-14):
        history.append(evidence)
    return dict(beta=beta, Sigma=Sigma, a=a, evidence=evidence,
                history=np.asarray(history), n_iter=int(result.nit))


def fit_logistic_eb(Z, y, blocks, max_iter=100, tol=1e-5, verbose=False):
    """Maximize the stated Laplace evidence for a binary logistic model."""
    out = _maximize_logistic_laplace(
        Z, y, blocks, max_iter=max_iter, tol=tol, verbose=verbose
    )
    edf = {
        b.name: b.edf(out["a"][b.sl], np.diag(out["Sigma"])[b.sl])
        for b in blocks
    }
    return dict(
        beta=out["beta"], Sigma=out["Sigma"], evidence=out["evidence"],
        history=out["history"], edf=edf, n_iter=out["n_iter"],
    )


def screen_logistic_laplace(T, y, eta_main, blocks, max_iter=30, tol=1e-4):
    """Laplace evidence gain for adding one block to a converged logistic fit.

    The candidate block ``T`` is fitted *inside* the linear predictor, at the
    frozen main-effect offset ``eta_main``, under the Bernoulli likelihood the
    model is actually fitted with.  With ``gamma ~ N(0, A^-1)`` the returned
    gain is the Laplace evidence of that model minus the exact log-likelihood
    of the offset alone:

        gain = [ ll(gamma*) - 1/2 gamma*' A gamma* + 1/2 log|A|
                 - 1/2 log|T' W T + A| ] - ll(0),

    with ``W = diag(mu (1 - mu))`` at ``gamma*``.  The offset-only model has no
    free parameters, so its evidence is its log-likelihood and the difference
    is a log Bayes factor for the block, conditional on the main-effect fit.

    This is the counterpart of the Gaussian screen rather than a reuse of it.
    Scoring ``y - mu`` with an unweighted Gaussian evidence instead gets three
    things wrong at once: the conditional variance of ``y - mu`` is
    ``mu_i (1 - mu_i)`` and so varies by row, the response is Bernoulli rather
    than Gaussian, and a free Gaussian ``sigma^2`` rescales the residuals in
    the fitted model but not in the null, inflating the gain.  Fitting inside
    the predictor removes all three: the row weights arise from the likelihood,
    and the curvature is re-evaluated at the fitted ``gamma`` instead of being
    frozen at ``gamma = 0``.

    Hyperparameters in ``blocks`` are optimized directly on the full Laplace
    objective, including the dependence of the IRLS curvature on the MAP.

    Returns dict with gain, block coefficients, posterior covariance, the gain
    trace, per-block edf, and the iteration count.
    """
    T = np.asarray(T, float)
    y = np.asarray(y, float)
    eta_main = np.asarray(eta_main, float)
    ll_null = float(y @ eta_main - np.sum(np.logaddexp(0.0, eta_main)))
    out = _maximize_logistic_laplace(
        T, y, blocks, max_iter=max_iter, tol=tol, beta0=np.zeros(T.shape[1]),
        offset=eta_main,
    )
    gain = out["evidence"] - ll_null
    edf = {
        b.name: b.edf(out["a"][b.sl], np.diag(out["Sigma"])[b.sl])
        for b in blocks
    }
    return dict(
        gain=gain, beta=out["beta"], Sigma=out["Sigma"],
        history=out["history"] - ll_null, edf=edf, n_iter=out["n_iter"],
    )


# --------------------------------------------------------------------------
# Joint multinomial (multiclass) engine
# --------------------------------------------------------------------------

def _contrast_basis(K):
    """Orthonormal basis of the sum-to-zero subspace, shape ``(K, K-1)``.

    Parametrizing the ``K`` class logits as ``beta = C gamma`` with
    ``C' C = I`` and ``C' 1 = 0`` is what makes the prior symmetric in the
    classes.  A reference-class parametrization would instead shrink every
    logit toward whichever class happened to be the reference -- an arbitrary
    choice that moved fitted probabilities by up to 0.68 under a measured
    relabelling.  The sum-to-zero subspace is permutation-invariant, so an
    isotropic prior on ``gamma`` induces a class-symmetric prior on the logits.
    """
    Q, _ = np.linalg.qr(np.eye(K) - np.ones((K, K)) / K)
    C = Q[:, :K - 1]
    C = C - C.mean(axis=0, keepdims=True)   # kill round-off along 1
    Q2, _ = np.linalg.qr(C)
    return Q2[:, :K - 1]


def _softmax_rows(Eta):
    """Row-wise softmax over all ``K`` logits."""
    E = Eta - Eta.max(axis=1, keepdims=True)      # overflow-safe
    P = np.exp(E)
    return P / P.sum(axis=1, keepdims=True)


def _multinomial_hessian(Z, P, C, a_full, n_heads):
    """``Z' W Z + diag(a)`` in the sum-to-zero contrast coordinates.

    Contracting the ``K x K`` multinomial weight blocks
    ``p_k (delta_kl - p_l)`` through ``C`` collapses each block to a single
    weighted Gram with weights

    .. code-block:: text

        w_ab = P @ (C[:, a] * C[:, b])  -  (P @ C[:, a]) * (P @ C[:, b])

    The off-diagonal blocks are exactly what independent one-vs-rest fits
    leave at zero.
    """
    p = Z.shape[1]
    H = np.zeros((n_heads * p, n_heads * p))
    U = P @ C                                     # (n, K-1)
    for a in range(n_heads):
        for b in range(a, n_heads):
            w = P @ (C[:, a] * C[:, b]) - U[:, a] * U[:, b]
            blk = (Z.T * w) @ Z
            H[a * p:(a + 1) * p, b * p:(b + 1) * p] = blk
            if b != a:
                H[b * p:(b + 1) * p, a * p:(a + 1) * p] = blk.T
    H[np.diag_indices_from(H)] += a_full
    return H


def _map_multinomial(Z, Y, C, a_full, beta0, n_heads, max_newton=50, tol=1e-8,
                     want_cov=False):
    """Penalized MAP for the multinomial likelihood via damped Newton."""
    n, p = Z.shape
    beta = beta0.copy()

    def logits(b):
        return Z @ b.reshape(n_heads, p).T @ C.T

    def objective(b):
        P = _softmax_rows(logits(b))
        ll = float(np.sum(Y * np.log(np.clip(P, 1e-300, None))))
        return ll - 0.5 * float(b @ (a_full * b))

    obj = objective(beta)
    cand = beta
    for _ in range(max_newton):
        P = _softmax_rows(logits(beta))
        grad = (C.T @ ((Y - P).T @ Z)).ravel() - a_full * beta
        H = _multinomial_hessian(Z, P, C, a_full, n_heads)
        try:
            c, low = _cho(H, "multinomial Newton Hessian")
            step = cho_solve((c, low), grad)
        except np.linalg.LinAlgError:
            # _cho already tried an escalating ridge; if even that failed the
            # Hessian is indefinite beyond repair, so fall back to a least-
            # squares Newton step and let the line search reject it if needed.
            step = np.linalg.lstsq(H, grad, rcond=None)[0]
        t, improved = 1.0, False
        for _ls in range(30):
            cand = beta + t * step
            cobj = objective(cand)
            if cobj >= obj - 1e-12:
                improved = True
                break
            t *= 0.5
        if not improved:
            # Every backtrack still lost ground, so ``step`` is not an ascent
            # direction here -- an indefinite or badly scaled Hessian.  Taking
            # the candidate anyway would move the iterate *away* from the MAP,
            # which is worse than stopping: keep the last good point and let
            # the caller work from a penalized optimum it actually reached.
            break
        beta, new_obj = cand, cobj
        if abs(new_obj - obj) < tol * (1 + abs(obj)):
            obj = new_obj
            break
        obj = new_obj

    P = _softmax_rows(logits(beta))
    H = _multinomial_hessian(Z, P, C, a_full, n_heads)
    c, low = _cho(H, "multinomial posterior precision")
    logdetH = 2.0 * float(np.sum(np.log(np.diag(c))))
    ll = float(np.sum(Y * np.log(np.clip(P, 1e-300, None))))
    if not want_cov:
        # The EM step needs only diag(Sigma). Inverting the Cholesky factor and
        # taking column norms costs about m^3/6 against the m^3 of solving
        # against a full identity, which matters here because the joint Hessian
        # is (K-1)p square -- the whole point of the model is that it does not
        # factor into K independent p-dimensional problems.
        Linv = solve_triangular(c, np.eye(H.shape[0]), lower=low)
        return beta, np.sum(Linv**2, axis=0), ll, logdetH
    Sigma = cho_solve((c, low), np.eye(H.shape[0]))
    return beta, Sigma, ll, logdetH


def _em_update_shared(b, B, D, n_heads):
    """M-step for a block whose precision is shared across the heads.

    ``B`` and ``D`` are ``(n_heads, block_dim)``.  Sharing one ``lambda_j`` per
    component across classes keeps ``summary()`` reporting a single precision
    per component, as in the binary case, and is the multiclass analogue of one
    smoothing parameter per smooth term.

    Blocks with ``updates_hypers=False`` (the intercept) are skipped: their
    precision is a fixed nearly-flat prior, not an ARD parameter.  Updating
    them here used to shrink class baselines toward ``1/K`` and broke the
    binary ``_InterceptSpec`` contract on the joint multiclass path.
    """
    if not getattr(b, "updates_hypers", True):
        return
    e2 = B**2 + D
    if b.pen.any():
        denom = float(np.sum(b.s[b.pen] * e2[:, b.pen]))
        b.lam = np.clip(n_heads * int(b.pen.sum()) / max(denom, 1e-300),
                        _A_MIN, _A_MAX)
    if (~b.pen).any():
        denom = float(np.sum(e2[:, ~b.pen]))
        b.kap = np.clip(n_heads * int((~b.pen).sum()) / max(denom, 1e-300),
                        _A_MIN, _A_MAX)


def fit_multinomial_eb(Z, Y, blocks, max_iter=100, tol=1e-5, verbose=False):
    """Joint multinomial Laplace fit with shared precision updates.

    Fits ``K - 1`` free linear predictors on a shared design, coupling them
    through one softmax likelihood.  This is the joint posterior that stacked
    one-vs-rest fits only approximate: the Hessian carries the cross-class
    blocks ``-Z' diag(p_k p_l) Z``, which independent binary fits set to zero.

    The free predictors are coordinates in the *sum-to-zero* subspace, via the
    orthonormal contrast basis from :func:`_contrast_basis` -- not a
    reference-class parametrization.  A reference class would shrink every
    logit toward whichever class happened to be the reference, making the fit
    depend on an arbitrary labelling; the sum-to-zero subspace is
    permutation-invariant.  ``beta`` is returned in those contrast coordinates
    and the basis itself is returned as ``contrasts``.

    At two classes this delegates to :func:`fit_logistic_eb`, including its
    direct optimization of the binary Laplace objective. With three or more
    classes, shared precisions are updated by the posterior-moment
    approximation; the resulting ``evidence`` is the Laplace criterion at that
    fixed point, not a claim of an exact multinomial evidence optimum.

    Parameters
    ----------
    Z : ndarray of shape (n_samples, n_columns)
        Shared design matrix.
    Y : ndarray of shape (n_samples, n_classes)
        One-hot response.
    blocks : list of BlockSpec
        Column blocks; each carries one ``lambda`` and ``kappa`` shared across
        the heads.

    Returns
    -------
    dict
        ``beta`` of shape ``(K-1, p)``, the full ``(K-1)p`` square ``Sigma``,
        ``evidence``, ``history``, per-block ``edf`` summed over heads, and
        ``n_iter``.
    """
    Z = np.asarray(Z, float)
    Y = np.asarray(Y, float)
    n, p = Z.shape
    n_heads = Y.shape[1] - 1
    if n_heads < 1:
        raise ValueError("multinomial engine needs at least 2 classes")
    C = _contrast_basis(Y.shape[1])

    # At K=2 the contrast-coordinate model is exactly a binary logistic
    # model.  Delegate so this route inherits the full Laplace-evidence
    # optimization rather than falling back to the older frozen-curvature
    # moment update below.  If d = C[1]-C[0], gamma = beta_logistic / d and
    # the contrast-space precision is d^2 times the logistic precision; the
    # prior-normalization and Hessian Jacobians cancel exactly in the evidence.
    if n_heads == 1:
        binary = fit_logistic_eb(
            Z, Y[:, 1], blocks, max_iter=max_iter, tol=tol, verbose=verbose
        )
        d = float(C[1, 0] - C[0, 0])
        d2 = d * d
        for b in blocks:
            if b.pen.any():
                b.lam = float(np.clip(b.lam * d2, _A_MIN, _A_MAX))
            if (~b.pen).any():
                b.kap = float(np.clip(b.kap * d2, _A_MIN, _A_MAX))
        return dict(
            beta=(binary["beta"] / d)[None, :],
            Sigma=binary["Sigma"] / d2,
            evidence=binary["evidence"], history=binary["history"],
            edf=binary["edf"], n_iter=binary["n_iter"], contrasts=C,
        )
    beta = np.zeros(n_heads * p)

    history = []
    prev = -np.inf
    it = -1        # bound even when max_iter == 0; n_iter is then 0
    for it in range(max_iter):
        a = _assemble_precision(blocks)
        a_full = np.tile(a, n_heads)
        beta, dSig, ll, logdetH = _map_multinomial(Z, Y, C, a_full, beta,
                                                   n_heads)
        evidence = (
            ll
            - 0.5 * float(beta @ (a_full * beta))
            + 0.5 * float(np.sum(np.log(a_full)))
            - 0.5 * logdetH
        )
        history.append(evidence)
        B = beta.reshape(n_heads, p)
        D = dSig.reshape(n_heads, p)
        for b in blocks:
            _em_update_shared(b, B[:, b.sl], D[:, b.sl], n_heads)
        if verbose:
            print(f"iter {it:3d}  evidence {evidence:.4f}")
        if it > 2 and abs(evidence - prev) < tol * (1 + abs(prev)):
            break
        prev = evidence

    a = _assemble_precision(blocks)
    a_full = np.tile(a, n_heads)
    beta, Sigma, ll, logdetH = _map_multinomial(Z, Y, C, a_full, beta, n_heads,
                                                want_cov=True)
    evidence = (
        ll
        - 0.5 * float(beta @ (a_full * beta))
        + 0.5 * float(np.sum(np.log(a_full)))
        - 0.5 * logdetH
    )
    history.append(evidence)
    D = np.diag(Sigma).reshape(n_heads, p)
    edf = {b.name: float(sum(b.edf(a[b.sl], D[h, b.sl]) for h in range(n_heads)))
           for b in blocks}
    return dict(
        beta=beta.reshape(n_heads, p), Sigma=Sigma, evidence=evidence,
        history=np.array(history), edf=edf, n_iter=it + 1, contrasts=C,
    )
