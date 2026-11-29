.. _glossary:

========
Glossary
========

.. glossary::
   :sorted:

   evidence
      The log marginal likelihood :math:`\log p(\mathbf{y} \mid
      \lambda, \kappa, \sigma^2)`, obtained by integrating the coefficients
      out of the joint density.  SRAE's estimation objective.  Exact for the
      Gaussian likelihood (:eq:`gaussian_evidence`), a Laplace approximation
      for the logistic one.  Reported as ``evidence_``.

   Occam factor
      The :math:`\tfrac12\sum_i \log a_i - \tfrac12\log\lvert\mathbf{H}\rvert`
      terms of the evidence.  They penalize models whose prior spreads mass
      over regions the posterior does not use, balancing fit against
      complexity without an explicit complexity grid.  Supported directions
      typically settle at a finite optimum; irrelevant ARD / null-space
      directions often optimize at a **boundary** (infinite or clipped
      precision), so a flat evidence trace need not imply fixed
      :math:`\lambda_j, \kappa_j`.

   effective degrees of freedom
   edf
      :math:`\operatorname{edf}_j = \sum_{i \in j}(1 - a_i \Sigma_{ii})`, the
      capacity a fitted model spends on component :math:`j`
      (:eq:`edf`).  Bounded by the block's column count.  ``edf`` near 1 means
      roughly one effective direction remains; what that direction represents
      depends on the block.  For a spline dominated by its penalty null space
      it is a straight line in raw :math:`x`.
      ``edf`` near 0 indicates a component that is effectively switched off.

   penalty eigenbasis
      Rotation of a penalized block into the eigenbasis of its penalty, making
      the prior precision matrix diagonal.  See :ref:`penalty_eigenbasis`.
      This is what gives every hyperparameter a closed-form M-step.  It is
      weaker than the Demmler–Reinsch parametrization, which also diagonalizes
      the design inner product; SRAE does not need that and does not do it.

   roughness penalty
      :math:`\int (f'')^2\,\mathrm{d}x`, evaluated exactly on the B-spline
      basis (:eq:`roughness`).  Replaces the plain coefficient-difference
      penalty as of 0.0.7, which was a roughness measure only on equally
      spaced knots and therefore not one under SRAE's quantile knots.

   null-space direction
      A basis direction with penalty eigenvalue :math:`s_i = 0` — unpenalized
      by the roughness penalty and governed by :math:`\kappa_j` rather than
      :math:`\lambda_j`.  The order-2 roughness penalty has a two-dimensional
      coefficient-space null space, the straight lines in raw :math:`x`.
      Centering removes the constant fitted contribution; the remaining fitted
      contribution is exactly linear in raw :math:`x` on any knot spacing, and
      since 0.0.9 is carried by exactly one column.  A spline block therefore
      has one null-space direction, a tensor block none — its affine null space
      is removed by purification and dropped.

   penalized direction
      A basis direction with :math:`s_i > 0`, whose prior precision is
      :math:`\lambda_j s_i`.  Also called a *wiggly* direction.

   roughness precision
      :math:`\lambda_j`, the per-block precision multiplier on penalized
      directions.  Large values flatten curvature.  Reported in the ``lam``
      column of :meth:`~srae.SRAERegressor.summary`.

   null-space precision
      :math:`\kappa_j`, an ARD-style precision on the unpenalized directions of
      a block.  Large values remove the null-space contribution; the whole
      component is removed only when its penalized directions are also
      suppressed (or when it has no penalized directions).  Reported in the
      ``kappa`` column.

   purification
      Residualizing a tensor-product basis against an intercept and its two
      marginal bases and parent main-effect blocks (:eq:`purification`).
      Retained columns are orthogonal to those representable spans on the
      training data.  This makes the fitted decomposition identifiable within
      the chosen bases, but does not rule out leakage from unrepresented
      main-effect structure or finite-sample dependence.

   screening gain
      The evidence improvement from admitting a purified tensor block, scored
      under the likelihood the model is fitted with: for a Gaussian response
      the block fitted to the residuals against a noise-only baseline
      (:eq:`screen_gain`), for a Bernoulli response the block fitted inside the
      linear predictor at the frozen offset (:eq:`screen_gain_logit`).  Compared
      against ``interaction_gain_threshold``.  Conditional on the fit it was
      scored against — the main effects plus any block already admitted — so not
      an exact Bayes factor for the full model.

   leakage
      The inflation of a candidate pair's screening gain by a genuine surface
      that is still in the residuals, typically a pair sharing one feature with
      it.  Removed at its source by admitting blocks one at a time and
      rescoring the shortlist after each refit (:ref:`screen_leakage`), rather
      than bounded after the fact by ``max_interactions``.

   deflation
      The counterpart of leakage: the *suppression* of every other pair's
      screening gain by a dominant surface still in the residuals, which
      inflates the baseline variance the gain is measured against.  A genuine
      but weaker pair can fall under ``interaction_gain_threshold`` on the first
      pass and clear it by two orders of magnitude on the next.  Why the
      re-screening shortlist retains every pair it scored rather than only those
      that cleared (:ref:`screen_leakage`).

   tensor surrogate
      The cheap interaction-only basis the candidate pre-filter ranks pairs by:
      products of a two-column quadratic (or drop-one indicator) marginal basis
      per side, residualized against the additive span.  Spans degree-two
      products, so unlike a single centered product it sees surfaces that are
      even in one or both arguments.

   working residuals
      The residual vector screening starts from: ordinary residuals for
      regression, gradient-space pseudo-residuals :math:`y_i - \mu_i` for
      classification.  Both are mean-zero at the converged fit; only the
      Gaussian ones are homoscedastic, which is why the Bernoulli path scores
      candidates by refitting rather than by a marginal likelihood for the
      residuals.

   moderated probability
      A binary predicted probability that accounts for posterior uncertainty
      in the linear predictor via the probit approximation
      :math:`\operatorname{sigmoid}\big(\mu / \sqrt{1 + \pi\nu/8}\big)`
      (:eq:`moderated`), rather than plugging in the posterior mean.  The
      multiclass analogue (:eq:`moderated_mc`) shrinks toward :math:`1/K` using
      the mean pairwise logit-contrast variance of the joint posterior.

   Type-II maximum likelihood
   empirical Bayes
      Estimating hyperparameters by maximizing the evidence, then conditioning
      on that point estimate.  SRAE's default path.

   pooled stack
      The anti-overfitting layer of the ``*Pooled`` variants: conservative
      partial pooling, precision floors, soft pruning, a total-edf budget, and
      internal holdout *scale* calibration (not full held-out model
      validation).  See :ref:`axis_regularization`.

   total-edf budget
      A cap on :math:`\sum_j \operatorname{edf}_j`, enforced by bisection on a
      global precision multiplier.  Reported as ``edf_budget_`` against the
      realized ``total_edf_``.

   scale factor
      In the scale-integrated variants, the global multiplier :math:`f` applied to
      all block precisions: :math:`\lambda_j = f_\lambda \lambda_j^{*}`.  The
      quantity actually integrated over.  See :ref:`axis_hyperprior`.

   one-vs-rest
   OvR
      One independent binary SRAE per class.  Since 0.0.10 this is how
      multiclass *structure* is discovered and how ``summary()``,
      ``shape_function()`` and the plotting helpers report per-class surfaces,
      but it is no longer how probabilities are produced.

   joint multinomial refit
      Refitting the one-vs-rest–discovered structure under a single softmax
      likelihood, giving a Laplace posterior whose Hessian carries the
      cross-class blocks that independent binary fits leave at zero.  Exposed
      as ``joint_``; the source of ``predict_proba`` and, for multiclass, of
      ``evidence_``.  See :ref:`multiclass_link`.
