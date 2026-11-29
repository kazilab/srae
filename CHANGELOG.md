# Changelog

All notable changes to SRAE are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[semantic versioning](https://semver.org/spec/v2.0.0.html). While the major
version is 0, behaviour changes that alter fitted results may appear in a patch
release; each one is listed under **Changed** with the reason and the escape
hatch, if there is one.

The single source of truth for the version is `srae/_metadata.py`.

## [Unreleased]

### Added

- **Docker image for the workbench.** `Dockerfile` and `docker-compose.yml`
  publish the FastAPI app on `127.0.0.1:8770`. The container binds
  `0.0.0.0` internally; `SRAE_ALLOWED_HOSTS` lists extra `Host` values for a
  reverse proxy or Cloudflare Tunnel. Origin checks compare hostnames so an
  HTTPS public origin in front of HTTP to the container is accepted.

### Fixed

- **Gaussian screening invented structure at the variance floor.** The
  noise-only likelihood substituted `RSS / sigma2 = n` even when `sigma2`
  was floored at `1e-12`. For a constant response this understated the null
  by `n/2`, selecting false interactions and flagging false `needs_factor_`
  warnings. Both screens now share the actual zero-mean Gaussian likelihood
  with its profiled, floored variance and actual residual sum of squares.

- **Skewed spline knots turned curvature into null-space effects.** The
  relative eigenvalue cutoff on the squared roughness operator could retain
  eight or nine null directions instead of one. The integral-penalty path
  now constructs the affine null space explicitly and uses an SVD of a
  square root of the penalty on its complement. Positive curvature modes
  stay positive; centering leaves one straight-line null direction. The
  legacy difference-penalty path is preserved. Fitted results can change on
  knot grids that previously lost curvature directions.

- **Scale samplers started outside their truncated-prior support.** An
  underlying log-prior mean above `log(max_f)` could initialize every draw
  above `max_f`, where adaptation then stranded the chain. Both samplers
  now initialize within both bounds, clipping in log coordinates before
  exponentiation, and reject non-finite or invalid bounds and prior means.

- **Fixed noise variance manufactured failed SI convergence diagnostics.**
  With `sample_sigma=False`, the intentionally constant `f_sig` was assigned
  one effective sample per chain and controlled the reported worst-case
  ESS. Gaussian SI now computes ESS and R-hat only for sampled coordinates.

- **Pooled `loo_scale_factor_` / `loo_elpd_` mirrored holdout scores.** Under the
  default `holdout_calibrate=True`, both were set from the holdout factor/score
  even though LOO never ran. They are now `None` unless `loo_calibrate=True`.

- **SI `_multiclass_proba` used a dead `getattr(..., "softmax")` default.** The
  class attribute is always `"joint"`; the default is now `"joint"`, and the
  docstring states that SI has no joint multinomial engine so `"joint"` (and
  legacy `"softmax"`) use the paired-draw product-posterior path.

- **Binary→multiclass refits left stale `beta_` / `Sigma_` / histories.** Those
  attributes are documented as binary-only but survived on the multiclass
  parent beside `estimators_`. They are now deleted when entering the
  one-vs-rest path (plain, pooled, and SI).

- **Pooled `evidence_history_[-1]` disagreed with `evidence_`.** Prune,
  budget, and calibration refreshed the returned evidence without appending
  it to the history. Both Gaussian and logistic pooled engines now record
  that final value.

- **Joint multiclass `predict_proba` used a single average contrast
  variance.** Softmax is nonlinear, so shrinking mean logits by
  \(\bar\nu\) is not the Laplace posterior predictive. The joint link now
  Monte Carlo averages softmaxed draws from \(N(\hat\beta,\Sigma)\) in the
  sum-to-zero contrast basis (fixed draw count and seed).

- **SI `edf_` vs mixture `Sigma_` documented rather than forced equal.**
  Computing `edf_` from the mixture covariance made values negative (the
  between-draw variance of `beta` is not a conditional Gaussian posterior).
  `edf_` stays at the mean-scale conditional covariance; docstrings and the
  variants guide now state that `1 - a_i Sigma_ii` on returned `Sigma_` need
  not recover `edf_`.

- **`predict_interval` accepted invalid `level` values.** Levels outside
  `(0, 1)` produced NaNs, reversed bounds, or infinite widths. The method
  now raises `ValueError` unless `0 < level < 1`.

- **`joint_` was never set to `None` on decline, and went stale on refit.**
  Decline / failure paths wrote only `_joint_ = None`, so a fresh declined fit
  raised `AttributeError` on the documented public `joint_`, and a successful
  fit followed by a declined refit kept the previous dataset's joint dict while
  predicting from the fallback link. Both decline paths (and a binary refit)
  now set `joint_ = None` as well. The oversized-decline test asserts on the
  public attribute; a new refit test pins the stale-dict case.

- **`plot_interaction` built a dense linspace over factor codes.** Off-level
  grid points were zeroed by the unseen-level tensor guard and emitted a
  `RuntimeWarning`, leaving a nearly blank heatmap. Factor sides now evaluate
  on the fitted levels (as `shape_function` already did); continuous sides keep
  a linspace. Other factor columns held fixed in the grid use a real training
  level rather than a numeric midpoint.

- **Pooled / SI `edf_` omitted `(intercept)`.** The plain classifier reports it;
  `_total_edf` and the SI edf assembly skipped `_InterceptSpec`, so
  `sum(edf_.values())` across variants was off by ~1. The edf dict now includes
  the intercept; the pooled capacity budget total still excludes it.

- **`_map_multinomial`'s Newton step still called bare `cho_factor`.** It now
  goes through `_cho` like the other factorizations, keeping the `lstsq`
  fallback only when even the ridge retries fail.

### Documentation

- Corrected the interaction pre-filter surrogate marginal formula in
  `interactions.rst`: the code scales the whole `[c, c²]` block by
  `sd(c)`, not columnwise `[z, z²]` with standardized `z`.
- Softened the claim that conditional logistic screening always lies below a
  joint refit; noted the counterexample class where a positive screen gain
  can accompany a negative joint evidence change (user guide and README).
- Updated the multiclass probability section for Monte Carlo joint
  prediction; `predict_proba` Returns text matches the joint default.
- Marked `benchmarks/RESULTS.md` as historical for 0.0.10 and noted that SI
  coverage there is not uniformly closer to nominal than Type-II; README /
  variants guide tell readers to regenerate before quoting current numbers.
- Documented that SI `edf_` is mean-scale while `Sigma_` is the mixture.

- **Joint multinomial EM updated the intercept precision.** `_InterceptSpec`
  is a fixed nearly-flat prior (`kap = 1e-6`) whose binary `em_update` is a
  no-op, but `fit_multinomial_eb` called `_em_update_shared`, which wrote a
  data-dependent `kap` and could shrink class baselines toward `1/K`.
  `BlockSpec.updates_hypers` now gates both update paths; the intercept sets
  it to `False`. Multiclass joint fits keep `kap = 1e-6`, and K=2 with an
  explicit intercept block again matches logistic evidence (the contrast-space
  reparametrization still scales the frozen prior by `d^2 = 2`).

- **Gaussian LOO ELPD used the wrong predictive variance.**
  `_gaussian_loo_elpd` scored leave-one-out residuals under variance
  `sigma2` instead of `sigma2 / (1 - h_i)`, dropping the `log(1 - h)` term.
  Only affects `loo_calibrate=True` (off by default).

- **Pooled Gaussian prune/budget read edf from a new `A` against an old
  `Sigma`.** `_run_gaussian_em` now refreshes the posterior after the final
  M-step, matching the core Type-II engine.

- **Pooled holdout calibration left `sigma2` stale after tightening
  precisions.** After calibration the engine re-estimates
  `sigma2 = (RSS + tr(Z Sigma Z')) / n` and refreshes the posterior once more
  so returned noise matches the calibrated prior.

- **Pooled and scale-integration Gaussian paths still called bare
  `cho_factor`.** They now use `inference._cho`, so near-collinear designs get
  the same diagonal-jitter recovery as the main engines instead of aborting.

- **Reordered DataFrame columns silently produced wrong predictions.** Every
  block indexes its column by fit-time *position*, and no predict path compared
  `X` against `feature_names_in_`, so a frame whose columns were merely permuted
  was scored with each shape function evaluated on someone else's feature — no
  error, no warning. Measured on three features: regression predictions moved by
  up to 12 units and class probabilities by 0.997. A renamed column passed just
  as quietly, and a wrong column count surfaced as `IndexError: index 2 is out of
  bounds`. This was the only defect in the batch that corrupted results instead
  of raising.

  Prediction now validates `X` against the fitted design, following sklearn's
  semantics since these estimators advertise sklearn compatibility: a name
  mismatch raises `ValueError` (distinguishing "same names, different order",
  with the `X[list(model.feature_names_in_)]` remedy, from missing/unexpected
  names), a count mismatch raises, and a mismatch in whether names are present
  at all warns. Reindexing reproduces the original prediction exactly, so this
  is a guard rather than a behaviour change. Covered for all four estimator
  families across regression, binary and multiclass, on `predict`,
  `predict_proba` and `decision_function`.

  Multiclass parents check once, at the parent. Their one-vs-rest heads are
  fitted on the parent's already-coerced array and so carry no feature names of
  their own; the parent is the only object able to compare `X` against what fit
  saw.

- **`feature_names_in_` was set from the `feature_names` *parameter*.** Its own
  docstring says "column names seen during `fit`. Defined only when `X` has
  them", and sklearn defines it the same way, but it was also being filled in
  from the constructor argument. That made every model built with explicit
  labels — including the multiclass heads, which are always constructed with
  them — claim names its training array never had. Once prediction started
  checking names, such a model warned about the very array it was trained on.
  It now comes from the data only; component labels remain in `feature_names_`.

- **`plot_interaction` raised `AttributeError` on a multiclass parent.** It read
  `model._xmin`, which only a binary or regression fit sets, so the failure was
  an unrelated-looking missing attribute. A multiclass parent holds the union of
  the pairs its heads admitted but has no `beta_` of its own (documented as
  binary-only) and no training range, so the surface genuinely only exists per
  head. It now takes `cls=<class label>` and delegates, matching
  `SRAEClassifier.shape_function`, and names the available classes when `cls` is
  omitted.

- **`SRAEClassifier`'s docstring described the 0.0.6-0.0.9 multiclass path, not
  the shipped one.** The summary said multiclass log-odds are "coupled through a
  softmax" and that the default "does not apply binary moderation to each head",
  and the Notes called a joint multinomial Laplace approximation future work.
  The default has been `multiclass_link="joint"` since 0.0.10: the one-vs-rest
  heads discover structure, the union is refitted as one joint multinomial
  model, and its logits *are* moderated — toward `1/K`, by a single factor per
  row, reducing exactly to the binary case at `K = 2`. Nothing in the code was
  wrong; the documentation described a model the user was not getting, which is
  worse for anyone reasoning about the math than a missing docstring.

  Two adjacent claims went with it. `evidence_` was documented as "for
  multiclass, the sum over sub-models"; it is the joint value, and falls back to
  the sum only when the joint fit is skipped or fails (both already warn). An
  internal comment described the joint model as "a contrast parametrization
  against a reference class" — it is sum-to-zero, as `_contrast_basis` says.

- **`fit_multinomial_eb` documented a reference-class parametrization.** It said
  the `K - 1` free predictors use "class 0 as reference"; they are coordinates in
  the sum-to-zero subspace via `_contrast_basis`, whose own docstring explains
  why a reference class would be wrong — it shrinks every logit toward whichever
  class happened to be labelled first.

- **The Newton line search could accept a point worse than the one it started
  from.** In `_map_logistic` and `_map_multinomial`, if all 30 backtracking
  steps failed the last candidate was taken anyway, moving the iterate away from
  the MAP under an indefinite or badly scaled Hessian. A failed line search now
  keeps the last good point and stops.

- **`SRAERegressor.score` raised `ZeroDivisionError` on a constant `y`.** The
  total sum of squares is zero there and the ratio is undefined, but a target
  that happens to be constant in a test split is a data property, not an error.
  Now follows `sklearn.metrics.r2_score`: 1.0 if the prediction is exact, 0.0
  otherwise.

- **`max_iter=0` raised `UnboundLocalError`.** `for it in range(0)` never binds
  `it`, and every engine then computed `n_iter = it + 1`. The engines are public,
  so they are fixed rather than guarded at the estimator: `n_iter` is now 0.

- **Cholesky failures aborted the whole fit in the Gaussian and logistic
  engines.** Only the multinomial Newton step had a fallback. Every matrix
  factorized in `inference` is a Gram matrix plus a positive diagonal precision
  and so is positive definite in exact arithmetic, but `cho_factor` still fails
  on a near-collinear design once some `a_i` is small enough that rounding
  dominates. All six sites now go through `_cho`, which retries on an escalating
  relative ridge and returns a *factor* — callers need the log-determinant, which
  an `lstsq` fallback does not provide. Jitter below `1e-8` is numerically
  invisible; at or above it the fit is perturbed enough to warn. A matrix that a
  1e-2 ridge cannot repair still raises, now with a message naming the likely
  cause.

- **An unseen factor level picked up an interaction out of the purification
  correction.** An unseen level matches no indicator, so its tensor row is
  structurally zero — the block has no basis function covering it. The
  correction `P @ purify_coef_` is *not* zero there, since `P` still carries the
  intercept and the parent main-effect columns, so `T - P @ coef` returned a
  surface built entirely from the correction term. Purification exists to remove
  main-effect content from a real tensor row; applied to a structurally absent
  one it manufactures an interaction. Measured on a 3-level factor crossed with
  a continuous feature, an unseen level took a tensor contribution of about +5 on
  a response of order 1. Such rows are now zeroed — matching the documented
  reference-level fallback of the main effect — and warned about.

- **`FactorBlock` silently coded NaN as the reference level.** `==` is false for
  NaN, so a missing value fell through every free dummy onto the dropped
  category — an imputation, and the one the caller is least likely to have
  chosen. `fit` and `transform` now reject non-finite input.

### Added

- **`feature_kinds_`: the realized basis per input column.** `feature_types_`
  records the *request*, so under the default `feature_types='auto'` it reads
  `['auto', 'auto', ...]` whatever auto-dispatch actually built — the one thing
  a reader of it wants to know. The realized kind was recoverable only by
  walking `blocks_` (which also holds the intercept and the tensor blocks) or
  by reading `summary()`, which is ranked by importance rather than in input
  order. `feature_kinds_` gives `['spline', 'linear', 'spline']` aligned with
  `feature_names_`, on every estimator and every path; multiclass parents take
  it from their heads, which resolve identically on the same columns and are
  checked for agreement rather than assumed to agree.

### Documentation

- **Renamed `doc/` to `docs/`** so README, installation instructions, and
  `.readthedocs.yaml` resolve. Added `.github/workflows/ci.yml` for the
  claimed Python 3.12/3.13 pytest + Sphinx + sdist matrix.
- Refreshed stale user-guide copy: greedy re-screening in
  `interactions.rst` "Both paths", LinearBlock `needs_factor_` warning,
  tensor roughness (not ridge) wording, preprocessing validation,
  pooled multiclass `normalized_ovr` fallback, quick-start `n_coef`
  illustration, and README / sklearn-compat verification claims.

- **`interaction_gain_threshold` still described the retired ridge.** Its
  docstring said the default "is calibrated against a specific tensor basis
  convention -- a ridge on tensor B-spline coefficients is not invariant to how
  the marginals are parametrized -- so it does not transfer to a differently
  parametrized tensor basis." 0.0.8 replaced that ridge with a roughness
  penalty that *is* a functional of the fitted surface: basis dependence of the
  gain went from 1.7 nats to 8e-11. The threshold has not been tied to a
  coefficient convention since, only to the structural choices (marginal
  resolution, purification, the isotropic combination), which the user guide
  already said and the docstring contradicted.

- **The two coverage tables disagreed.** `README.md` and
  `SRAERegressor.predict_interval` quoted different numbers for the same
  experiment — 86.3/88.5/89.2/89.7 against 85.1/87.4/89.3/89.8, over "40" and
  "40-60" replicates, with different `SRAERegressorSI` comparisons. Running
  `benchmarks/run_coverage_sweep.py` reproduces the README exactly, so the
  docstring was the stale copy; it now matches, and says that both come from
  that one command rather than being maintained by hand. The n=200
  scale-integrated figure was re-measured at the same time (91.7% against
  89.2%, an overshoot rather than the previously quoted 90.5 against 89.3).

- **Why the joint multiclass parent rebuilds its main blocks** is now stated
  where it happens, and pinned by a test. It does fit the same basis twice:
  knots are quantiles of the same column, so parent and heads agree exactly.
  Sharing the blocks would alias each `BlockSpec`'s mutable `lam`/`kap`, and
  the joint fit would overwrite the per-class hyperparameters the heads report
  through `summary()` and `edf_`. The duplicate costs 0.6-1.8% of the
  multiclass fit, measured at `n=600, p=4, K=3` and `n=2000, p=10, K=4`, which
  is not worth that hazard. `TestJointParentBasis` now checks both halves — that
  the two bases are identical, and that a joint refit leaves head
  hyperparameters untouched.

### Performance

- **The pooled calibration split was quadratic on continuous targets.**
  `_stratified_holdout_idx` looped over `np.unique(y)` with an O(n) `y == c`
  scan inside. On a regression target every value is its own level, so it ran
  once per row — and each such level then held a single row, contributed
  nothing, and fell through to the random holdout anyway, making the whole
  quadratic pass wasted work. The Gaussian caller now says `stratify=False`
  rather than letting `np.unique` discover it the expensive way. The returned
  indices are *identical*, so no fitted result changes: 4.0 ms to 0.25 ms at
  n=2000, and 2.1 ms at n=20000 where the old path would have spent roughly
  250 ms. Stratification is untouched for classification.

### Changed

- **Input contract violations are refused at the boundary, with messages that
  name the problem.** `X` must be dense, numeric and finite; that was documented
  but unenforced, so violations surfaced later and less legibly — a sparse matrix
  became a 0-d array reported as `shape ()`, and a NaN travelled as far as a
  Cholesky before scipy said "Array must not contain infs or nans", naming
  neither the column nor which of the two it found. `_coerce` now rejects sparse
  input by name, reports non-finite values with their column indices, and
  validates `y`: non-finite is refused, a genuinely multi-output target is
  refused rather than ravelled into interleaved nonsense, and a column vector is
  accepted with sklearn's `DataConversionWarning`.

### Not changed

- The screening exception filter catches `ValueError` and not `LinAlgError`
  explicitly. This was reported as too narrow; it is not.
  `numpy.linalg.LinAlgError` subclasses `ValueError`, and `scipy.linalg`
  re-exports the numpy class rather than defining its own, so a failed Cholesky
  inside `fit_gaussian_eb` and a failed purification `lstsq` are both already
  caught and skip only their own candidate pair. Naming `LinAlgError` alongside
  `ValueError` would be redundant, not wider. The comment now says so, since the
  code reads as if it were relying on an accident.

## [0.0.12] — 2026-08-30

Three independent screening defects, all of which made SRAE report structure it
should not or miss structure it should. Selected interaction sets change for
every estimator at `p >= 10`, and change on any design where a strong
interaction is present.

### Changed

- **The candidate pre-filter is no longer linear in the product.** Affects any
  fit where `C(p,2) > max_screen_pairs` (default 40, so `p >= 10`).

  Pairs were ranked by the one-degree-of-freedom score statistic of the centered
  product `x_j * x_k` against the residuals. That statistic is *pure noise* for
  any surface even in one of its arguments: the product is odd there, so the
  population inner product is zero however strong the interaction. A pair
  dropped by the pre-filter is never scored at all, which no
  `interaction_gain_threshold` or `max_interactions` setting can recover from —
  strictly worse than a pair that is scored and rejected.

  Measured on `4*|x0|*|x1|` at `p = 30` (435 pairs, 40 kept), the product
  statistic ranked the true pair 73rd and 301st on two of six seeds, discarding
  a surface worth roughly 1450 nats before it could be scored. This was
  documented as a "known blind spot", which understated it.

  Pairs are now ranked by the multi-degree-of-freedom score statistic of a cheap
  *tensor surrogate*: products of a two-column quadratic marginal basis per side
  (drop-one indicators for a factor side with at most six levels),
  residualized against the additive span they sit in, scored in the same metric
  the full screen uses. It spans `{ab, a²b, ab², a²b²}`, so it sees interactions
  even in one or both arguments. The true pair now ranks first on all six seeds,
  and first on `|x0|*x1`, `x0*x1` and `x0^2*x1^2` as well — the extra columns
  cost nothing on the plain bilinear case. Indicator marginals also make the
  ranking invariant to how a factor's categories are numbered, matching the
  tensor block itself.

  The surrogate costs 0.13 ms per pair against 2.6 ms for the purification it
  avoids, so the filter still pays for itself by a factor of 20. The wider
  statistic buys recall without costing precision: on an additive truth at
  `p = 30` over 12 seeds, both the old and the new pre-filter leave 6 spurious
  pairs above threshold, since the threshold rather than the pre-filter is what
  gates admission. Two limits remain and are documented: a factor with more than
  six levels falls back to a quadratic in its numeric codes to keep the
  surrogate's width bounded, and a surface orthogonal to every degree-two
  product can still be missed.

- **Interaction blocks are admitted one at a time, with a refit between.**
  Changes `interactions_` on any design with a strong interaction, and changes
  the meaning of `screen_gain`.

  Every candidate was scored against residuals from the main-effect fit alone.
  A genuine surface is still in those residuals, so pairs sharing a feature with
  it clear the threshold on borrowed signal. On a measured design (`n = 400`,
  planted `2.0*x0*x1`) the real pair scored 467 nats and `x0*x4` and `x1*x4`
  scored 8.7 and 6.2 — both above 4.0, neither real. `max_interactions` was
  bounding the damage rather than the threshold doing its job, which was
  documented but is not a defensible division of labour.

  Screening now admits the best pair, refits, and rescores the retained
  candidates against residuals that carry the admitted surface, until nothing
  clears the threshold or `max_interactions` is reached. Across six seeds of
  that design admission fell from 1.4 pairs per fit to exactly 1.0, all real,
  while designs with two genuine interactions still recover both. The expensive
  pre-filter pass over all `C(p,2)` candidates still happens once, since
  re-screening rounds pass an explicit shortlist.

  **The shortlist carries every pair scored in the round, not only those above
  the threshold.** A dominant surface does not only lend signal to its
  companions, it also *deflates* everything else: the screening baseline is the
  profiled likelihood at `Var(r)`, and the unmodelled surface is still in `r`,
  so a genuine but weaker pair is scored against inflated noise. On a measured
  design (`n = 500`, planted `8.0*x0*x1` alongside a genuine `1.2*x2*x3`),
  `x2*x3` scored 2.5 nats against the main-effect residuals — under the 4.0
  threshold — and 217.6 in the very next round once `x0*x1` was admitted; scored
  with no dominant surface present it is worth about 400. Retaining only the
  pairs that cleared would have discarded a genuine ~250-nat surface
  permanently, repeating one stage later the pre-filter defect above: a
  candidate dropped before it is scored in the round that would have revealed
  it. Over five seeds of that design the weaker pair is now recovered 5/5,
  against 4/5 when the shortlist was truncated.

  A gain is therefore comparable to `interaction_gain_threshold` only within the
  round that produced it, and admission — never retention — is what the
  threshold gates. Retention costs recall-for-precision at a measured and modest
  rate: on a purely additive truth at `p = 30` over 24 seeds, spurious
  admissions go from 0.46 to 0.54 per fit, against a threshold already admitting
  0.46 there, for about 14% more screening time. The lower count under
  truncation was an artifact of dropping candidates, not false-discovery
  control. Per-round cost stays bounded by `max_screen_pairs` and is paid only
  per admitted block, so a fit that admits nothing is unaffected.

  `screen_gain` is consequently the gain in the round that admitted the block,
  conditional on every block admitted before it, not a gain against the
  main-effect fit alone.

### Added

- **`needs_factor_` and a warning for misspecified auto `LinearBlock`s.**

  Auto-dispatch gives a feature with at most `max_linear_card` (default 5)
  distinct values a single column linear in its numeric codes. For a nominal
  feature, or one whose effect is non-monotone in those codes, the least-squares
  slope is near zero and `kappa_j` then shrinks what remains, so the feature is
  fitted as flat. On a three-level symmetric U-shape with true level spread 2.0,
  the fitted spread was 0.016 at `edf = 0.209`. The feature did land in
  `at_boundary_` — which reads as "no effect", the opposite of the truth and the
  more dangerous of the two readings. The limitation was documented in
  `max_linear_card`; nothing detected it at fit time.

  `fit` now scores an indicator basis for each auto-assigned `LinearBlock` with
  at least three levels against the main-effect residuals, using the same
  evidence machinery and threshold scale as interaction screening (4.0 nats,
  `_LINEAR_MISFIT_GAIN`), and warns for any feature where the indicators explain
  substantially more. Those features are listed in `needs_factor_`, which for a
  multiclass classifier is the ordered union over the one-vs-rest heads —
  unlike `at_boundary_`, since this is a statement about the design rather than
  about one head's fit. Over four
  seeds each, the detector fires on all of a symmetric U-shape, a noisier
  U-shape, an alternating four-level effect and a monotone-but-convex effect,
  and on none of a genuinely linear low-cardinality effect, a feature with no
  effect at all (which also fits flat, and is what the flag has to distinguish
  itself from), a binary feature, or the same U-shape under
  `feature_types='factor'`, `feature_types='linear'` or `max_linear_card=2`. An
  explicit `feature_types='linear'` is never flagged: that is a modelling
  decision, not a default.

  The remedy — `feature_types='factor'`, or a lower `max_linear_card` — is not
  applied automatically, because changing a user's basis silently is worse than
  telling them.

- **Post-selection coverage is now measured** (`TestPostSelectionCoverage`).
  Every other coverage test in the suite runs with `interactions=False`, so the
  cost of conditioning intervals on a selected set was undocumented. At nominal
  90% on a 5-feature additive truth over 12 replicates, forcing all ten
  candidate pairs in costs about 2 coverage points at `n = 100` and 0.3 at
  `n = 400`; at the default threshold that truth admits 0.03–0.05 pairs per fit,
  so the cost is not separable from the 1–3 point small-`n` shortfall that
  `interactions=False` shows too. Admitting a *genuine* pair does not cost
  coverage, since it removes bias. The claim that reported uncertainty is
  optimistic whenever screening fired is therefore directionally right and
  quantitatively minor at shipped settings; the figures are now in the README,
  `docs/index.rst` and the estimator docstrings, and pinned by tests.

## [0.0.11] — 2026-08-30

### Changed

- **Classification interaction screening now uses the Bernoulli likelihood.**
  Selected pairs and their reported `screen_gain` change for classifiers;
  regression is untouched.

  Candidates were scored with `fit_gaussian_eb` on the gradient-space residuals
  `y - sigmoid(eta)`, against a Gaussian noise-only baseline. That is
  misspecified in three ways at once. The conditional variance of those
  residuals is `mu_i(1-mu_i)`, which varies by row, so a single Gaussian
  `sigma^2` cannot describe them; the response is Bernoulli, not Gaussian; and
  a free `sigma^2` rescales the residuals in the fitted model but not in the
  baseline, which inflates the gain. The screening likelihood was therefore not
  the fitted likelihood, and the shared 4.0-nat threshold was not comparable
  across the two paths.

  The candidate block is now fitted *inside* the linear predictor at the frozen
  main-effect offset and scored by Laplace evidence against the offset-only
  log-likelihood (`screen_logistic_laplace`). The offset-only model has no free
  parameters, so the difference is a log Bayes factor for the block under the
  same likelihood the model is fitted with, with `W = diag(mu(1-mu))` supplied
  by the likelihood rather than assumed away, and the curvature re-evaluated at
  the fitted `gamma` rather than frozen at `gamma = 0`.

  Two claims that motivated earlier drafts of this change do **not** hold and
  are not the reason for it. The baseline `-n/2[log(2*pi*v)+1]` uses the
  *centered* variance, so it is the fully profiled Gaussian log-likelihood and
  profiles out the mean as well as the variance; and the residuals are
  mean-zero anyway, since the intercept's score equation forces
  `sum(y - mu) ~ 1e-9` at the converged MAP. Neither the baseline nor a mean
  offset was biasing the gains. Heteroscedasticity, non-Gaussianity, and the
  free `sigma^2` were.

- **`interaction_gain_threshold` keeps its default of 4.0**, re-measured rather
  than assumed, as in 0.0.8. Five-feature design with a planted `x0*x1` term,
  four seeds: planted 8.2 vs 8.4 nats at n=150 and 39.3 vs 39.8 at n=400, best
  null pair 0.73 vs 0.77 and 0.93 vs 0.89. The scale carries over, so the
  threshold is unchanged — and on a balanced design the two screens agree
  closely, which is why the misspecification was invisible in the numbers that
  originally set the default.

  They diverge under class imbalance. At a 10% base rate, where `mu(1-mu)`
  spans more than two orders of magnitude, the Gaussian screen overstated the
  evidence change from an actual joint logistic refit by roughly 47%, while the
  new screen stayed below it. Over-statement is the dangerous direction for a
  fixed threshold.

- **The candidate pre-filter is weighted to match.** Above `max_screen_pairs`
  the cheap ranking is the one-degree-of-freedom score statistic of the
  centered product; for a Bernoulli response it is now taken in the same metric
  the screen uses, `(u'r)^2 / (u'Wu)`. Ranking by an unweighted metric would
  discard candidates the weighted screen would have kept. The unweighted branch
  is unchanged and still exactly the previous absolute correlation, so
  regression pre-ranking is bit-for-bit identical.

- **What this does not fix: screening power under a Bernoulli likelihood.**
  Detection sizes are unchanged — over four seeds the planted pair cleared the
  threshold in 1/4 seeds at n=80 and 4/4 at n=150 under both the old and the
  new screen. Binary observations carry intrinsically less information about a
  smooth interaction surface than Gaussian ones, so a coherent screen shrinks
  the gap to the Gaussian case only insofar as it stops mis-scoring. The
  documented `n=80` versus `n=400` contrast was never mostly a misspecification
  artifact, and the docs no longer imply that it was. The `n=400` test fixture
  is kept for margin across the four variants; the measured requirement on that
  design is closer to `n=150`.

  Screening costs roughly 1.4-1.5x more: 0.16s vs 0.11s at n=400 with 10
  candidate pairs, 0.50s vs 0.32s with 66 pairs filtered to 40.

### Added

- **`screen_logistic_laplace`** in `srae.inference`: the Laplace evidence gain
  for one block fitted at a fixed offset. Validated against an independent
  dense recomputation of the Laplace formula at its own MAP, against the
  stationarity of the penalized score there, and — the check that matters —
  against the evidence change from a full joint `fit_logistic_eb` refit, which
  it must approach from below and does.

- **`_map_logistic` takes an `offset`**, which is how the candidate is fitted at
  a frozen main-effect predictor. `offset=None` and `offset=0` agree exactly.

- **`TestLogisticScreen`** in `tests/test_api.py`: the Laplace assembly, the
  MAP stationarity, the offset threading, the conservatism against a joint
  refit *alongside* the Gaussian screen's failure of it on the same data (so
  the contrast cannot rot), the context carrying the engine's own curvature,
  the regression path staying Gaussian, and null pairs staying below threshold.

## [0.0.10] — 2026-08-01

### Added

- **A joint multinomial Laplace engine, `fit_multinomial_eb`**, and with it a
  genuine joint posterior for multiclass models. This is the fix the
  `_multiclass_proba` docstring had been calling "the principled fix" since
  0.0.6 while shipping something else.

  Independent one-vs-rest fits leave the cross-class blocks of the Hessian at
  zero, so they carry no covariance between class surfaces and no neutral point
  to moderate toward. The engine fits `K-1` contrasts on a shared design under
  one softmax likelihood, with Hessian blocks
  `Z' diag(P C_a * C_b - (PC_a)(PC_b)) Z`.

  Validated against: finite-difference gradient and Hessian, a general-purpose
  optimizer for the MAP, and — the strongest check — **exact reduction to the
  logistic engine at K = 2** (evidence and edf agree to 1e-8; coefficients
  agree after the fixed `sqrt(2)` contrast scaling).

### Changed

- **`multiclass_link` now defaults to `"joint"`.** Multiclass probabilities
  change. The logits are moderated toward the `K`-class neutral point,
  `p = softmax(eta / sqrt(1 + pi * vbar / 8))`, with `vbar` the mean variance
  of the pairwise logit contrasts. A *common* factor per row keeps the link
  independent of class labelling, and at `K = 2` it reduces exactly to the
  binary moderated probability.

  Measured held-out on synthetic multiclass data, 5 seeds, 5000 test points:

  | K | n | link | log-loss | ECE | accuracy |
  |---|---|---|---|---|---|
  | 3 | 1500 | **joint** | **0.9413** | **0.0191** | **0.5520** |
  | 3 | 1500 | softmax | 0.9762 | 0.0942 | 0.5499 |
  | 3 | 1500 | normalized_ovr | 0.9437 | 0.0267 | 0.5498 |
  | 10 | 300 | **joint** | **2.0900** | **0.0132** | **0.2244** |
  | 10 | 300 | softmax | 2.1955 | 0.0837 | 0.2090 |
  | 10 | 300 | normalized_ovr | 2.1451 | 0.0353 | 0.2083 |

  The joint route wins log-loss in every configuration tried (K in 3/5/10,
  n in 300/1500), is best or tied on ECE, and improves accuracy — by 1.5
  points at K = 10.

- **The 0.0.6 softmax change was a regression, and this corrects it.** That
  release replaced `normalized_ovr` on a theoretical argument, without a
  calibration measurement. Measured now, plain softmax over one-vs-rest logits
  is the *worst* of the three routes: 2-4x the ECE of the route it replaced,
  higher log-loss, on 5/5 seeds at every K and n. Coherent row sums are not
  calibrated probabilities.

  The theoretical argument was also partly wrong. It objected that per-head
  moderation shrinks toward 0.5 rather than `1/K` — but dividing by the row sum
  maps a uniform shrinkage toward 0.5 exactly onto a shrinkage toward `1/K`.
  Decomposing moderation x coupling shows the *coupling* drives the difference
  and the moderation barely registers. The genuine defect in `normalized_ovr`
  is incoherent row sums, measured between 0.37 and 1.83.

- **Class logits use a sum-to-zero contrast basis, not a reference class.**
  Caught by the permutation test rather than by inspection: a reference-class
  parametrization shrinks every logit toward whichever class is the reference,
  and relabelling the classes moved fitted probabilities by up to **0.68**.
  Parametrizing as `beta = C gamma` with `C'C = I`, `C'1 = 0` puts an isotropic
  prior on a permutation-invariant subspace, so the fit is now invariant to
  class labelling (pinned to 1e-6 by refitting on cyclically relabelled
  classes).

- **`evidence_` for multiclass is now the joint marginal likelihood** rather
  than the sum of the one-vs-rest evidences. The old value was not a marginal
  likelihood at all: summing `K` binary evidences scores the same data `K`
  times.

- Block precisions are warm-started from the one-vs-rest children (geometric
  mean across classes), and the EM step computes only `diag(Sigma)` from the
  Cholesky factor rather than a full inverse. Without both, the joint stage
  dominated fitting time.

### Kept as-is, deliberately

- **`summary()`, `shape_function()` and the plotting helpers still report the
  one-vs-rest children.** The joint model is a *contrast* parametrization with
  no coefficients for any single class in isolation, whereas the children carry
  an absolute surface per class — which is what those views are for. The joint
  fit is exposed separately as `joint_`, and `beta_` / `Sigma_` / `edf_` on the
  parent remain what they always were: binary-only.
- **Interaction screening remains one-vs-rest.** Structure discovery is
  orthogonal to the calibration problem and was already documented as
  uncoupled; the joint stage refits the union of what screening selected.
- **Pooled and scale-integrated variants keep their own multiclass paths.**
  They override the multiclass fit with machinery (edf budget, MH sampling over
  scales) that has no joint analogue yet. Their fallback is now
  `normalized_ovr` rather than `softmax`, since softmax measured worse on both
  metrics.

- The joint refit is declined above `_MAX_JOINT_DIM = 4000` for
  `(K-1) * n_columns`, with a `RuntimeWarning` naming the dimension and the
  fallback. The Hessian is that square, so memory grows as its square and time
  as its cube: sklearn's own `check_estimator` fits a 200-class problem that
  would ask for a 14129-square Hessian — 1.6 GB per matrix, and enough of them
  to be OOM-killed. The limit admits 10 classes over 40 features (3249, about
  half a minute) and declines rather than degrading silently.

### Documentation and test suite

- Swept every surface still describing pre-0.0.10 multiclass behaviour: the
  `multiclass_link` and `predict_proba` docstrings, `evidence_` (documented as
  a sum over sub-models, now the joint marginal likelihood), the glossary's
  `one-vs-rest` and moderated-probability entries, `docs/index.rst`,
  `interpretation.rst`, and the README's limitations. Added a
  `multiclass_link` section to `inference.rst` with the moderation formula and
  the measured comparison. Documented `joint_` as an attribute.
- **`benchmarks/RESULTS.md` regenerated for 0.0.10**, clearing four releases of
  staleness. The penalty and multiclass work shows up on real data:

  | dataset | metric | 0.0.5 | 0.0.10 |
  |---|---|---|---|
  | california(sub) | R² | 0.7324 | **0.7661** |
  | california(sub) | train−test gap | 0.0851 | **0.0488** |
  | wine (3-class) | log-loss | 0.2013 | **0.1666** |
  | breast_cancer | accuracy | 0.9649 | **0.9754** |
  | diabetes | R² | 0.4959 | **0.5001** |

  California has strongly skewed features, which is exactly where 0.0.7
  predicted the exact roughness penalty would help — and it does, with the
  generalization gap nearly halving. Wine is the multiclass case: log-loss
  improves 17% at unchanged accuracy, the real-data counterpart of the
  synthetic calibration result behind 0.0.10. Interval coverage stays nominal
  throughout (89.8-91.2% against a 90% target).

  TabPFN is absent from the new run — it needs a gated download and local
  weights, so the script skips it and the header records `not installed`. EBM
  is present via `interpret-core`, avoiding the `shap`/`llvmlite` chain that
  cannot build on Python 3.13.
- README: the Testing section now names what the property-based test classes
  pin, and the repository layout lists `conftest.py`, `test_metadata.py` and
  `benchmarks/`.
- pytest config: `-ra` so the 96 deliberate skips report their reasons rather
  than appearing as a bare count, plus `--strict-markers`, `--strict-config`
  and `xfail_strict`.

### Known issues

- Multiclass fitting is slower: the joint stage adds roughly 1.2-5x the
  one-vs-rest cost, scaling with the Hessian dimension `(K-1)p`. That is
  inherent to fitting one `(K-1)p`-dimensional Laplace posterior instead of `K`
  independent `p`-dimensional ones, not an implementation artifact.
- The calibration figures behind the multiclass change are synthetic, single
  DGP family, 5 seeds. `benchmarks/RESULTS.md` now corroborates the direction
  on one real 3-class dataset, but broader real-data validation remains an
  external responsibility — as the README has always said.
- **Every published measurement is now reproduced by a committed script.**
  Two sets of figures were quoted from experiments whose code was never
  committed, so neither could be checked or regenerated:

  - The nine-regime pooled/SI sweep in `variants.rst` (`n` 50–400, `p` 8–60),
    including the "R² 0.99 vs 0.53" claim echoed in the README and the
    `SRAERegressorPooled` docstring. **Removed.** The qualitative points it
    supported are true and are now stated from `RESULTS.md` instead, which
    does show the pooled stack behind the plain estimator on all four
    datasets, and SI improving held-out log-loss on both classification ones.
  - The README's interval-coverage table. **Kept, but regenerated and made
    reproducible** by a new `benchmarks/run_coverage_sweep.py`, whose design
    matches `TestCoverage` in the test suite so the documented numbers and the
    asserted bounds describe the same experiment. Over 40 replicates coverage
    is 86.3 / 88.5 / 89.2 / 89.7% at `n` = 60 / 100 / 200 / 400 (previously
    85.1 / 87.4 / 89.3 / 89.8), and scale integration lifts `n` = 100 from
    88.5% to 89.9%.

## [0.0.9] — 2026-07-31

### Changed

- **Spline blocks now carry one zero-penalty column instead of two collinear
  ones.** `n_coef` for a default spline block drops from 14 to 13, and the
  reported `kappa` rescales — by exactly 2 when the two columns were equally
  scaled.

  The order-2 roughness penalty annihilates a two-dimensional space, but
  centering removes the constant *fitted* contribution, so exactly one function
  survives: a straight line in raw `x`. An eigensolver returns an arbitrary
  mixture of the two zero-eigenvalue vectors — in practice always one leaving
  both columns non-constant, measured as 2 columns on every one of four
  x-distributions × six seeds — so the norm filter kept two perfectly collinear
  columns for that single function.

  **No fitted quantity changes.** Two collinear coordinates sharing an
  isotropic `κ_j` telescope to the same EM fixed point as one. Measured against
  the redundant parametrization built by hand: evidence, edf, `λ`, and fitted
  values agree to EM stopping tolerance (~1e-3 nats against a 4.0-nat selection
  threshold). What the redundancy cost was reporting — `n_coef` overstated by
  one, and the documented bound "edf cannot exceed the block's column count"
  loose by one for no reason.

  The retained column is exactly a straight line in raw `x` (verified to
  ~1e-12 across four x-distributions), completing what 0.0.7 started: the
  `κ_j` direction is now both exactly linear *and* exactly one coefficient.

  `LinearBlock` and `FactorBlock` are untouched — neither rotates into a
  penalty eigenbasis. `TensorBlock` already handled its own null space
  canonically as of 0.0.8, by dropping it; the two block types are now
  consistent in treating the penalty null space deliberately rather than
  leaving it to an eigensolver's arbitrary mixture.

### Added

- `TestRoughnessPenalty.test_null_space_is_one_canonical_column`, parametrized
  over four x-distributions, asserts one zero-penalty column and that no two
  design columns are collinear.
- `TestRoughnessPenalty.test_canonicalizing_the_null_space_changes_no_fitted_quantity`
  rebuilds the redundant parametrization by hand and pins that evidence, edf,
  `λ`, and fitted values are unchanged — so the collapse cannot silently become
  a modelling change.

## [0.0.8] — 2026-07-31

### Changed

- **The tensor interaction penalty is now the roughness of the fitted surface**,
  `∫∫[f_jj² + 2f_jk² + f_kk²]`, replacing the isotropic ridge on tensor
  B-spline coefficients. **Interaction screening decisions and every reported
  `evidence_`/`edf_` for tensor blocks change.**

  A ridge is not a functional of the surface — `I` is the identity in whatever
  coordinates it is written — so reparametrizing the marginals over the *same*
  function space moved the screening gain. The roughness penalty transforms
  correctly (`Ω → WᵀΩW` alongside `T_p → T_p W`), leaving the induced prior
  `T_p Ω⁺ T_pᵀ` unchanged. Measured on a continuous × continuous pair:

  | penalty | basis dependence of the gain | edf |
  |---|---|---|
  | isotropic ridge (to 0.0.7) | 1.7 nats | 11.6 |
  | roughness (0.0.8) | 8e-11 nats | 8.3 |

  The roughness penalty is also better supported on that pair (~12 nats) while
  spending less capacity. Computed in Kronecker form from one-dimensional
  derivative and Gram matrices, with each margin's knots rescaled to `[0,1]` —
  the three terms carry different powers of the domain length, so on raw knots
  their relative weighting would drift with the units of a feature.

  A single `λ_jk` per surface is kept rather than one per margin: the
  anisotropic form would double the hyperparameters of every candidate pair
  during screening, for a surface that is discarded unless it clears the gain
  threshold.

  Nominal sides have no smoothness to penalize, so all three one-dimensional
  parts become the identity. The penalty then reduces to a Sobolev-type
  penalty applied independently per category, which is permutation-invariant
  in the levels and so preserves the coding invariance the indicator marginals
  exist to provide.

  Set the `TensorBlock.penalty` **class** attribute to `"ridge"` to reproduce
  pre-0.0.8 numbers. Not a constructor parameter; absent from `get_params`;
  does not survive `sklearn.base.clone`.

- **`interaction_gain_threshold` keeps its default of 4.0**, re-measured rather
  than assumed. On a five-feature design with a planted `x₀x₁` term over four
  seeds, the gain scale is preserved (planted pair 412 vs 398 nats at n=400;
  best null pair 0.35 vs 0.74 under a pure null), so the threshold carries
  over. Under a pure null the new penalty is marginally more conservative.

- **The block now has 22 columns rather than 25.** The penalty's affine null
  space — `a + bx_j + cx_k`, three directions — is dropped outright instead of
  being handed to `κ_jk`. Purification has already removed the affine part, so
  those directions carry the zero function, and dropping them is what makes the
  induced prior exactly `T_p Ω⁺ T_pᵀ/λ_jk`. Selecting instead on the design's
  column norms would not be invariant: two bases disagree about whether a
  direction is dropped or merely unpenalized, and the gain moves. Design rank
  is unchanged at 16; the six remaining unidentified directions contribute
  nothing to `edf`. The bilinear `x_j x_k` is *not* in the null space — it is
  the simplest genuine interaction, penalized through the mixed term.

### Added

- `TestTensorPenalty` replaces `TestTensorRankInvariance` in
  `tests/test_api.py`: checks the Kronecker form against an independent dense
  quadrature, the affine null space and the bilinear term's exclusion from it,
  the basis invariance itself, the ridge's *lack* of it (so the contrast
  cannot rot), the 22/16 column-and-rank structure, and `transform` round-trip.

### Known issues

- `benchmarks/RESULTS.md` is now three default changes stale (0.0.6 multiclass
  softmax, 0.0.7 spline roughness, 0.0.8 tensor roughness). Regenerate before
  quoting any of it.
- Conditional residual screening leaks: with a strong planted interaction
  present, the best *null* pair scores 6–7 nats, above the 4.0 threshold, under
  both the old and new penalties. The genuine pair ranks far above it, but this
  is a pre-existing property of scoring pairs against main-effect residuals,
  not something the penalty change introduces or fixes.

## [0.0.7] — 2026-07-31

### Changed

- **The spline roughness penalty is now the exact integrated squared second
  derivative**, `Ω_ab = ∫ B_a''(x) B_b''(x) dx`, replacing the plain
  coefficient-difference penalty `D₂ᵀD₂`. **Every fitted spline model changes**:
  `evidence_`, `edf_`, `lam_`, and — through them — interaction screening
  decisions and the pooled variants' edf budget.

  The difference penalty of Eilers and Marx is a roughness measure only for
  *equally spaced* knots, and SRAE places knots at empirical quantiles. Under
  non-uniform spacing it is implicitly weighted by knot density and
  under-penalizes curvature exactly where knots are dense. Holding basis, data,
  and engine fixed and varying only the penalty on one continuous feature:

  | x distribution | knot spacing ratio | Δ evidence | edf (plain → exact) |
  |---|---|---|---|
  | uniform | 2.0 | −2.2 | 10.1 → 9.5 |
  | normal | 9.6 | −2.4 | 9.3 → 9.0 |
  | gamma(2) | 24.8 | −25.3 | 12.6 → 8.9 |
  | lognormal | 129.8 | −21.9 | 12.7 → 8.2 |

  The exact penalty is better supported in every case and the gap widens with
  knot non-uniformity. Fitted curves move little (1–6% of the signal standard
  deviation); it is the reported quantities that shift.

  `Ω` is computed in closed form as `DᵀGD` — the derivative coefficient
  operator times the exact Gram matrix of the degree-(k−2) basis, integrated by
  Gauss–Legendre with `m+1` nodes per knot span, which is exact for degree-`m`
  products. This factorization also stays finite when two quantile knots nearly
  coincide, where a directly weighted difference penalty would blow up.

  Set the `SplineBlock.penalty` **class** attribute to `"difference"` to
  reproduce pre-0.0.7 numbers. As with `multiclass_link`, it is deliberately
  not a constructor parameter: absent from `get_params`, and it does not
  survive `sklearn.base.clone`.

  Tensor blocks are unaffected — they carry an isotropic ridge, not a
  difference penalty.

  Penalty eigenvalues are normalized to a maximum of 1. `Ω` carries units of
  `x⁻³`, so the same feature in millimetres rather than metres moves every
  eigenvalue by `1e9`; without normalizing, the EM update for `λ` — which
  starts at 1 — lands in a degenerate fixed point where the prior already
  dominates, the update returns `λ` unchanged, and the component collapses to
  a straight line regardless of the data. Only the overall scale is removed,
  so this reparametrizes `λ_j` without changing the prior, and it makes fits
  exactly invariant to the units of `x` (pinned by
  `test_fit_is_invariant_to_the_units_of_x` over 8 orders of magnitude). The
  consequence for readers of `summary()` is that `λ_j` is an inverse roughness
  variance up to a fixed per-feature constant, and is not comparable across
  features.

- **The penalty null space is now exactly the straight lines in raw `x`.**
  A consequence of the above, and a user-visible improvement: the direction
  governed by `kappa_j` is exactly linear on any knot spacing, verified to
  ~1e-12. Under the difference penalty on quantile knots it was only
  *trend-like*, which is what forced the hedged wording throughout the docs
  ("need not be exactly linear in raw x"). That hedging has been removed from
  the glossary, `inference.rst`, `interpretation.rst`, `model.rst`, and the
  `summary()` docstring, because it is no longer true.

### Fixed

- **Corrected the name "Demmler–Reinsch parametrization".** `SplineBlock`
  diagonalizes the penalty alone via `eigh`; canonical Demmler–Reinsch
  diagonalizes the penalty and the design inner product *jointly*, leaving
  `ZᵀZ` diagonal. Measured, the shipped `ZᵀZ` has off-diagonal entries the
  size of its diagonal, against 1.5e-6 for a true DR basis.

  This was a naming error only — no formula was wrong and no behaviour
  changed. The transformation was always written out correctly in
  `model.rst`, nothing relied on a DR-specific property (edf is the general
  `tr(I − AΣ)`, not `Σ 1/(1+λμ)`), and the shipped basis represents the
  standard P-spline prior family exactly, verified to 2e-4 relative. Renamed
  to "penalty eigenbasis" in `blocks.py`, `model.rst`, the glossary, and the
  README, with an explicit note on what the stronger property would have
  meant. The `interactions.rst` proposal of a Demmler–Reinsch tensor
  parametrization is unchanged — the term is used there in its correct joint
  sense, and the contrast is now stated.

### Added

- `TestRoughnessPenalty` in `tests/test_api.py`: verifies `βᵀΩβ` equals
  `∫(f'')²` against adaptive quadrature (agrees to ~1e-10 relative), that the
  null space is exactly the straight lines, that the `kappa_j` direction is
  linear in raw `x`, that quantile knots really are non-uniform enough for the
  distinction to matter, that the exact penalty beats differences on a skewed
  design, and that the `"difference"` escape hatch restores the old penalty.

### Known issues

- `benchmarks/RESULTS.md` is now two default changes stale (0.0.6 multiclass
  softmax, 0.0.7 roughness penalty). The penalty change affects regression
  figures too, not only classification. Regenerate before quoting any of it.

## [0.0.6] — 2026-07-27

### Changed

- **Dependency and interpreter floors raised to current releases.** numpy
  `>=2.5`, scipy `>=1.18`, pandas `>=3.0`, matplotlib `>=3.11`, scikit-learn
  `>=1.9`. numpy 2.5 and scipy 1.18 both require Python 3.12, so
  `requires-python` moves from `>=3.9` to `>=3.12` — below that the dependency
  set is unsatisfiable and an install fails at resolution rather than at import.
  The floors in the `sklearn`, `test`, and `benchmark` extras were raised to
  match; they previously named `scikit-learn>=1.2`, `pandas>=1.5`, and
  `matplotlib>=3.6`, which no longer described anything installable.

  This also retires a latent inconsistency: `tests/test_sklearn_compat.py`
  calls `check_estimator(..., on_fail=None)`, a parameter added in
  scikit-learn 1.6, while the declared floor was 1.2.

  The full suite (524 passed, 96 skipped), the warning-clean documentation
  build, and all 24 doctests were verified against these floors on both
  Python 3.12 and 3.13.

- **Default multiclass probability coupling is now a softmax over the stacked
  one-vs-rest log-odds** (`SRAEClassifier` and the pooled / scale-integrated
  classifiers). Reported multiclass probabilities differ from 0.0.5. The
  previous route moderated each head separately and divided by the row sum,
  which had two defects that only appear for `K > 2`: the row sum is not close
  to 1 (measured between roughly 0.39 and 3.56 on a 10-class problem), so
  normalising rescaled each row by a random quantity; and the per-head
  moderation shrinks toward 0.5, the neutral point for a binary question rather
  than the `1/K` of a `K`-class one, unevenly across heads. Renormalising
  cannot undo uneven shrinkage toward the wrong target.

  Binary classification and regression are unaffected — the binary path is not
  routed through the multiclass link, and both defects vanish at `K = 2`.

  Set the `multiclass_link` **class** attribute to `"normalized_ovr"` to
  reproduce pre-0.0.6 numbers. It is deliberately not a constructor parameter:
  it is absent from `get_params` and does not survive `sklearn.base.clone`, and
  it exists to reproduce previously published results, not to be tuned.

  The softmax route drops the per-head moderation rather than retargeting it,
  so it is a corrected *link*, not a corrected posterior. A joint multinomial
  Laplace approximation remains the principled fix.

### Fixed

- **`fit` no longer mutates the `feature_names` constructor parameter.** The
  resolved labels were written back onto the parameter, and because the write
  was guarded on `is None` it latched the *first* dataset: refitting on a
  differently-named frame produced a correctly fitted model that reported the
  previous dataset's labels. This also broke the scikit-learn estimator
  contract (`check_dont_overwrite_parameters`,
  `check_estimators_overwrite_params`), which meant `clone`, `Pipeline`, and
  `GridSearchCV` reuse could carry stale labels.
- **Multiclass fits now set `n_features_in_` and `feature_names_in_` on the
  pooled and scale-integrated classifiers.** The multiclass `fit` overrides in
  `pooled.py` and `scale_integration.py` never called
  `_set_sklearn_fit_attrs`, so multiclass `SRAEClassifierPooled`,
  `SRAEClassifierSI`, and `SRAEClassifierSIPooled` models exposed neither
  attribute at all.

Both fixes are pinned by regression tests in
`tests/test_sklearn_compat.py::TestFeatureNameHandling`, and the
parameter-handling subset of `sklearn.utils.estimator_checks.check_estimator`
is asserted to pass for all eight public estimators.

### Packaging

- Added `MANIFEST.in`. The sdist previously shipped `tests/test_*.py` without
  `tests/conftest.py` — setuptools' default file discovery does not pick up
  `conftest.py` — so the test suite in the source distribution collected
  nothing and downstream packagers could not verify a build.
- Added project URLs (homepage, documentation, source, changelog) to
  `pyproject.toml`; the PyPI page for 0.0.5 carried none.

### Continuous integration

- Added `.github/workflows/ci.yml`, running on every push and pull request.
  Previously the only workflow was `pypi.yml`, which runs on a published
  release, so nothing tested a change before it was merged. The workflow covers
  the full declared interpreter range (Python 3.12–3.13), builds the docs with
  `-W` to mirror the Read the Docs `fail_on_warning` setting, runs the
  documentation doctests, and unpacks the built sdist to confirm its test suite
  is runnable.
- `pypi.yml` now tests Python 3.12 and 3.13 — the ends of the range declared by
  `requires-python` — instead of 3.10 and 3.12, which left the floor unverified.

### Documentation

- **Documented the numerical status of the purified tensor basis.**
  `TensorBlock.fit` drops only constant columns, so its design is
  rank-deficient by construction (25 columns, rank 16 with quadratic spline
  marginals). The deficiency is structural — both marginals partition unity,
  so the 9-dimensional span that purification removes lies inside the tensor's
  own column space — and inert under the isotropic ridge: the free directions
  contribute zero edf and reduce the EM fixed point to the rank-reduced one,
  and the evidence depends on the design only through `Z Zᵀ/λ`. Redundant and
  prior-preserving rank-reduced representations agree to 2e-9 nats. No
  behaviour changed; the reasoning is now recorded in `srae/blocks.py` and
  `docs/user_guide/interactions.rst` rather than left implicit.
- **Documented that `interaction_gain_threshold` is defined against a basis
  convention.** A ridge on tensor B-spline coefficients is not invariant to a
  non-orthogonal reparameterization of the marginals; a moderate one moved the
  block-level gain by about 6 nats, more than the 4.0-nat default. The
  threshold is meaningful only relative to the shipped convention (quadratic
  B-spline marginals at `n_knots=2`, indicator marginals for nominal sides,
  purified then scaled to unit RMS, isotropic ridge). Recorded in the user
  guide, both `interaction_gain_threshold` docstrings, and the README's
  limitations. A basis-invariant construction is not attempted in 0.0.6.
- Corrected the reported doctest count (24, not 23) and the interpreter
  coverage claim in the README's verification status.
- Added this changelog.

### Added

- `TestTensorRankInvariance` in `tests/test_api.py` pins the invariances the
  tensor parametrization relies on — agreement under prior-preserving rank
  reduction and under orthogonal reparameterization — plus the rank-deficiency
  fact itself. These hold *because* the tensor prior is isotropic; introducing
  non-uniform `s_i` would break them, which is the point of asserting them.
  A fourth characterization test records the marginal-basis dependence above,
  so removing it becomes a deliberate change with a docs update.

### Known issues

- The bundled benchmark results in `benchmarks/RESULTS.md` were recorded with
  0.0.5 and have **not** been regenerated for 0.0.6. Because the default
  multiclass coupling changed, treat the classification figures as historical.
- `check_estimator` still fails the input-validation checks: sparse input,
  NaN/inf rejection, `NotFittedError` versus `RuntimeError`, and 1-D/2-D `y`
  handling. These are known gaps rather than silent misbehaviour.

## [0.0.5] — 2026-07-26

First release published to PyPI. Changes prior to 0.0.6 are not itemized here;
this changelog starts with 0.0.6.

[0.0.11]: https://github.com/kazilab/srae/releases/tag/v0.0.11
[0.0.10]: https://github.com/kazilab/srae/releases/tag/v0.0.10
[0.0.9]: https://github.com/kazilab/srae/releases/tag/v0.0.9
[0.0.8]: https://github.com/kazilab/srae/releases/tag/v0.0.8
[0.0.7]: https://github.com/kazilab/srae/releases/tag/v0.0.7
[0.0.6]: https://github.com/kazilab/srae/releases/tag/v0.0.6
[0.0.5]: https://github.com/kazilab/srae/releases/tag/v0.0.5
