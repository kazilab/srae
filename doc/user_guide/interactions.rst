.. _interactions:

===========================
Interaction discovery
===========================

SRAE does not fit all :math:`\binom{p}{2}` pairwise surfaces.  It ranks
candidate pairs by an evidence gain computed on the residuals of the
main-effects fit and retains only those clearing a fixed threshold.

Purified tensor blocks
======================

A raw tensor-product basis overlaps the main effects: part of what it explains
is already attributable to :math:`f_j` and :math:`f_k`, which makes the
decomposition non-identifiable and the resulting surface impossible to read as
"the interaction" within the chosen basis representation.  SRAE therefore
*purifies* the tensor block.

Marginals :math:`\mathbf{B}_j` and :math:`\mathbf{B}_k` form the row-wise
Khatri–Rao product

.. math::

   \mathbf{T}_{i,\,(u,v)} \;=\; (\mathbf{B}_j)_{iu}\,(\mathbf{B}_k)_{iv},

which is then residualized against an intercept, the block's own marginal
bases, and the two parent main-effect blocks.  Writing
:math:`\mathbf{P} = [\,\mathbf{1} \;\; \mathbf{B}_j \;\; \mathbf{B}_k \;\;
\mathbf{Z}_j \;\; \mathbf{Z}_k\,]`,

.. math::
   :label: purification

   \mathbf{T}^{\text{pure}}
   \;=\; \mathbf{T} - \mathbf{P}\,\mathbf{P}^{+}\mathbf{T},

so every retained interaction column is orthogonal, on the training data, to
the span of its own main effects.  The projection coefficients
:math:`\mathbf{P}^{+}\mathbf{T}` are stored at fit time and reapplied at
predict time, so the same purification is used on new data.

**How each marginal is built depends on the parent block type.** Continuous
(or linear) features use low-resolution quadratic B-spline marginals.
Features fit with :class:`~srae.blocks.FactorBlock` use a *full* indicator
basis over the training levels (every level, not drop-one).  Indicators keep
the interaction surface invariant to how categories are numbered — a spline
over raw codes would not.  When both sides are factors the product is a
dummy–dummy tensor; factor × continuous mixes indicators with a spline
marginal.

Including :math:`\mathbf{B}_j` and :math:`\mathbf{B}_k` — not only the fitted
main-effect blocks :math:`\mathbf{Z}_j, \mathbf{Z}_k` — expands this
sample-level functional-ANOVA-style constraint to the tensor marginals.  The
two spans need not coincide: a
:class:`~srae.blocks.LinearBlock` contributes one column to
:math:`\mathbf{Z}_j` while a continuous tensor marginal is a spline basis,
and a factor main effect uses drop-one dummies while its tensor marginal keeps
all level indicators.  Any direction present in :math:`\mathbf{B}_j` but
absent from :math:`\mathbf{Z}_j` would otherwise let a pure main effect
survive purification and be screened as an interaction.
:math:`\mathbf{P}` is deliberately rank-deficient (spline marginals partition
unity; factor indicators plus an intercept are collinear), and the
pseudo-inverse handles this — the projection itself being unique.

The guarantee is limited to the spans in :math:`\mathbf{P}` and to
orthogonality on the training rows.  A main-effect shape outside the finite
marginal bases, finite-sample dependence, or approximation error in the
main-effects fit can still influence the residual screening score.  On new
data the stored projection is reapplied, but training-sample orthogonality is
not re-established.

The surface is penalized by its integrated squared second derivatives, and the
block is rotated into the eigenbasis of that penalty, leaving one precision
:math:`\lambda_{jk}` per surface.

The roughness penalty
---------------------

.. math::
   :label: tensor_roughness

   \mathcal{P}(\boldsymbol{\beta})
   \;=\; \iint \left[
      \left(\tfrac{\partial^2 f}{\partial x_j^2}\right)^2
      + 2\left(\tfrac{\partial^2 f}{\partial x_j \partial x_k}\right)^2
      + \left(\tfrac{\partial^2 f}{\partial x_k^2}\right)^2
   \right] \mathrm{d}x_j\,\mathrm{d}x_k ,

the thin-plate-style combination of pure and mixed second derivatives.  In
Kronecker form it is
:math:`\boldsymbol{\Omega}_j \otimes \mathbf{G}_k
+ 2\,\boldsymbol{\Omega}^{(1)}_j \otimes \boldsymbol{\Omega}^{(1)}_k
+ \mathbf{G}_j \otimes \boldsymbol{\Omega}_k`,
built from the one-dimensional derivative and Gram matrices of each margin, so
it costs three small products.  Each margin's knots are rescaled to
:math:`[0,1]` first: the three terms carry different powers of the domain
length, so on raw knots their relative weighting would drift as a feature was
re-expressed in different units — the standard non-invariance of an isotropic
thin-plate penalty under differential scaling of covariates.

A single :math:`\lambda_{jk}` is kept rather than one per margin.  The
anisotropic form would double the hyperparameters of every candidate pair
during screening, for a surface that is discarded unless it clears the gain
threshold.

.. _tensor_invariance:

Why the gain no longer depends on the basis
-------------------------------------------

:eq:`tensor_roughness` is a functional of the fitted surface, not of its
coordinates.  Under a change of marginal basis
:math:`\mathbf{B}_j \mapsto \mathbf{B}_j\mathbf{R}`,
:math:`\mathbf{B}_k \mapsto \mathbf{B}_k\mathbf{S}` — spanning exactly the same
surfaces — the purified design and the penalty transform together,

.. math::

   \mathbf{T}^{\text{pure}} \mapsto \mathbf{T}^{\text{pure}}\mathbf{W},
   \qquad
   \boldsymbol{\Omega} \mapsto \mathbf{W}^{\top}\boldsymbol{\Omega}\mathbf{W},
   \qquad
   \mathbf{W} = \mathbf{R} \otimes \mathbf{S},

leaving the induced prior
:math:`\mathbf{T}^{\text{pure}}\boldsymbol{\Omega}^{+}\mathbf{T}^{\text{pure}\top}`
unchanged.  The isotropic ridge used before 0.0.8 had no such transformation
law: :math:`\mathbf{I}` is the identity in whatever coordinates it is written,
so reparametrizing the marginals moved the prior and with it the gain.

Measured on a continuous × continuous pair, holding data and engine fixed:

.. list-table::
   :header-rows: 1
   :widths: 34 33 33

   * - penalty
     - basis dependence of the gain
     - edf
   * - isotropic ridge (to 0.0.7)
     - 1.7 nats
     - 11.6
   * - roughness (0.0.8)
     - :math:`8 \times 10^{-11}` nats
     - 8.3

The roughness penalty is also better supported on that pair (about 12 nats)
while spending less capacity, which is what the lower edf records.

Rank deficiency of the purified block
-------------------------------------

Purification removes
:math:`\operatorname{span}[\mathbf{1}, \mathbf{B}_j, \mathbf{B}_k]`, which —
because both spline marginals partition unity — lies *inside* the tensor's own
column space with dimension :math:`5 + 5 - 1 = 9`.  The raw 25 columns
therefore carry design rank 16.

Three of those nine are the penalty's null space, the affine surfaces
:math:`a + b x_j + c x_k`.  Note the bilinear :math:`x_j x_k` is **not** among
them: it is the simplest genuine interaction, and the mixed-derivative term is
what penalizes it.  The affine directions are dropped outright rather than
handed to :math:`\kappa_{jk}` — purification has already removed the affine
part, so they carry the zero function, and dropping them is what makes the
induced prior exactly
:math:`\mathbf{T}^{\text{pure}}\boldsymbol{\Omega}^{+}\mathbf{T}^{\text{pure}\top}/\lambda_{jk}`.

.. important::

   Selecting on the design's *column norms* instead — which coordinates happen
   to look null — would break the invariance above.  Two bases would disagree
   about whether a direction was dropped or merely unpenalized, and the gain
   would move.  This is why the shipped block selects on penalty eigenvalues.

The block therefore has 22 columns of design rank 16.  The remaining six
directions are penalized but unidentified; they contribute nothing to
:math:`\operatorname{edf}`, which stays bounded by the design rank because
those directions lie in the null space of the design's Gram, and the proper
prior keeps the posterior computable.

These properties — exactness of :eq:`tensor_roughness` against an independent
quadrature, the affine null space, the invariance itself, and the ridge's lack
of it — are pinned by ``TestTensorPenalty`` in ``tests/test_api.py``.

.. note::

   Purification makes :math:`f_{jk}` readable as the interaction remaining
   after projection against the represented marginal and parent-main-effect
   spans.  :func:`~srae.plot_interaction` shows that pairwise surface, which is
   invariant to the values of the other features, but it should not be read as
   proof that every possible main-effect contribution has been removed.  For
   nominal factors, coding-invariance of the interaction requires the
   indicator marginals above; ``feature_types='factor'`` alone used to fix
   only the main effect.

Working residuals
=================

Screening starts from residuals of the main-effects fit.  For regression these
are ordinary residuals, and for classification they are gradient-space
pseudo-residuals:

.. math::

   r_i^{\text{gauss}} = (y_i - \bar{y}) - \mathbf{z}_i^{\top}
                        \hat{\boldsymbol{\beta}},
   \qquad
   r_i^{\text{logit}} = y_i - \operatorname{sigmoid}\!\left(
                        \mathbf{z}_i^{\top}\hat{\boldsymbol{\beta}}\right).

Both are mean-zero by construction — the intercept's score equation forces
:math:`\sum_i r_i \approx 0` at the converged fit — but only
:math:`r^{\text{gauss}}` is homoscedastic.  The Gaussian screen is a marginal
likelihood *for* :math:`r^{\text{gauss}}`; the Bernoulli screen uses
:math:`r^{\text{logit}}` only to rank candidates in the pre-filter, and scores
them by refitting inside the linear predictor (:ref:`logistic_screen`).

The evidence gain
=================

Each candidate is scored under the same likelihood the model is fitted with.
The two paths therefore differ, and the Gaussian one is not reused for
classification.

Gaussian responses
------------------

A Gaussian empirical-Bayes model is fitted to the residuals using only the
purified tensor block, and its evidence is compared against a noise-only
baseline.  With :math:`\hat{v} = \operatorname{Var}(r)`,

.. math::
   :label: screen_gain

   \text{gain}_{jk}
   \;=\;
   \underbrace{\log p\!\left(\mathbf{r} \mid
        \mathbf{T}^{\text{pure}}_{jk}\right)}_{\text{fitted}}
   \;-\;
   \underbrace{\left(-\tfrac{n}{2}
        \left[\log(2\pi\hat{v}) + 1\right]\right)}_{\text{noise only}} .

The baseline is the *fully profiled* Gaussian log-likelihood of the residuals:
because :math:`\hat v` is the centered variance, both the mean and the variance
are profiled out, so :eq:`screen_gain` does not assume mean-zero residuals.

.. _logistic_screen:

Bernoulli responses
-------------------

Scoring :math:`r^{\text{logit}}` with :eq:`screen_gain` would be incoherent in
three separate ways.  The conditional variance of :math:`y_i - \mu_i` is
:math:`\mu_i(1-\mu_i)`, which varies from row to row, so a single Gaussian
:math:`\sigma^2` cannot describe it; the response is Bernoulli rather than
Gaussian; and a free :math:`\sigma^2` rescales the residuals in the fitted
model but not in the baseline, which inflates the gain.  None of that is
visible when the base rate is near :math:`0.5` and the weights are almost
constant — it bites once they are not.

The candidate block is therefore fitted *inside* the linear predictor, at the
frozen main-effect offset :math:`\hat\eta = \mathbf{Z}\hat{\boldsymbol\beta}`,
and scored by Laplace evidence:

.. math::
   :label: screen_gain_logit

   \text{gain}_{jk}
   \;=\;
   \underbrace{\left[
      \ell(\hat{\boldsymbol\gamma})
      - \tfrac{1}{2}\hat{\boldsymbol\gamma}^{\top}\mathbf{A}\hat{\boldsymbol\gamma}
      + \tfrac{1}{2}\log|\mathbf{A}|
      - \tfrac{1}{2}\log\bigl|
          \mathbf{T}^{\top}\mathbf{W}\mathbf{T} + \mathbf{A}\bigr|
   \right]}_{\text{block fitted at the offset}}
   \;-\;
   \underbrace{\ell(\mathbf{0})}_{\text{offset only}},

where :math:`\ell(\boldsymbol\gamma)` is the Bernoulli log-likelihood at
:math:`\hat\eta + \mathbf{T}^{\text{pure}}_{jk}\boldsymbol\gamma`,
:math:`\hat{\boldsymbol\gamma}` its penalized MAP, and
:math:`\mathbf{W} = \operatorname{diag}(\mu(1-\mu))` the observed information
there — the same Newton/IRLS weights the fitted engine uses (:ref:`laplace`).
The offset-only model has no free parameters, so
its evidence is its log-likelihood and the difference is a log Bayes factor for
the block.  The curvature is re-evaluated at :math:`\hat{\boldsymbol\gamma}`
rather than frozen at :math:`\boldsymbol\gamma = \mathbf{0}`, so this is a
Laplace evidence and not a score test.

Both paths
----------

Both screens feed the same greedy admission loop (:ref:`screen_leakage`):
pairs are scored by gain, the best pair that clears
``interaction_gain_threshold`` (default 4.0, on the log-evidence / nats scale)
is admitted, the model is refit, and the shortlist is rescored against the
updated residuals, up to ``max_interactions`` (default 8).  The retained pairs
and the gain from the round that admitted them are exposed in
``interactions_``.  A final joint refit of main effects with the selected
tensor blocks is what the fitted object reports; the screening fits are used
only for ranking and admission.

.. warning::

   Both gains are *conditional* marginal likelihoods, not exact Bayes factors
   for the full model.  Within a round they condition on the fit so far: the
   coefficients and hyperparameters already in the model are held fixed while
   the candidate is scored, and are only allowed to readjust in the joint
   refit after admission.  The threshold is a structural setting, not a
   calibrated false-discovery control.

.. note::

   Conditioning usually costs evidence rather than manufacturing it, so
   :eq:`screen_gain_logit` often runs *below* the evidence change an actual
   joint logistic refit produces.  Measured on a planted pair at
   :math:`n = 150 \ldots 400` with a balanced base rate, the screen recovered
   the joint evidence change to within 9–15 %, from below.  Under a
   10 % base rate — where the weights span more than two orders of magnitude —
   it stayed conservative, while :eq:`screen_gain` applied to the same
   residuals overstated the joint refit by roughly 47 %.  Over-statement is the
   dangerous direction for a fixed threshold, which is why the paths differ.

   That said, the inequality is **not universal**.  Because the screen holds
   main-effect coefficients and hyperparameters fixed, a candidate that mostly
   redistributes signal already captured by the mains can score a small
   positive conditional gain while a joint refit of the same design *lowers*
   the evidence.  Treat the screen as a ranking device under a fixed
   threshold, not as a lower bound on the joint Bayes factor.

What the threshold is and is not calibrated against
---------------------------------------------------

Since 0.0.8 the gain no longer depends on how the marginals are parametrized
(:ref:`tensor_invariance`), so ``interaction_gain_threshold`` is no longer tied
to a coefficient convention.  It does remain tied to the *structural* settings:
the marginal resolution (``n_knots=2`` quadratic splines, indicator marginals
for nominal sides), the purification in :eq:`purification`, and the isotropic
combination in :eq:`tensor_roughness`.

The default of 4.0 was re-measured across the change rather than assumed.  On a
five-feature design with one planted :math:`x_0 x_1` term, averaging four
seeds, comparing the retired ridge against the roughness penalty:

.. list-table::
   :header-rows: 1
   :widths: 14 12 12 20 20

   * - penalty
     - :math:`n`
     - signal
     - gain, planted pair
     - gain, best null pair
   * - ridge
     - 200
     - 0.0
     - −0.43
     - 0.74
   * - roughness
     - 200
     - 0.0
     - −0.56
     - 0.35
   * - ridge
     - 400
     - 2.0
     - 397.6
     - 6.13
   * - roughness
     - 400
     - 2.0
     - 412.4
     - 7.14

The gain scale is preserved, so 4.0 carries over unchanged; under a pure null
the roughness penalty is if anything marginally more conservative.

The default was re-measured again when the Bernoulli screen replaced the
Gaussian one, on the same five-feature design over four seeds:

.. list-table::
   :header-rows: 1
   :widths: 22 10 24 22 22

   * - screen
     - :math:`n`
     - gain, planted pair
     - gain, best null pair
     - planted pair found
   * - Gaussian on residuals
     - 150
     - 8.4
     - 0.77
     - 4/4
   * - Bernoulli Laplace
     - 150
     - 8.2
     - 0.73
     - 4/4
   * - Gaussian on residuals
     - 400
     - 39.8
     - 0.89
     - 4/4
   * - Bernoulli Laplace
     - 400
     - 39.3
     - 0.93
     - 4/4

The scale again carries over, so 4.0 is unchanged.  On a balanced design the
two screens agree closely, which is why the misspecification went unnoticed;
they diverge under imbalance, where the old one overstates
(:ref:`logistic_screen`).  The change is one of coherence and of behaviour in
the tail, not a power increase — see :ref:`screen_power` for what it does not
fix.

.. _screen_leakage:

Leakage, and why admission is greedy
====================================

The "best null pair" column above exceeds 4.0 once a strong real interaction is
present.  This is *leakage*: every candidate is scored against residuals that
still contain the genuine surface, so pairs sharing a feature with it clear the
threshold on borrowed signal.  On one measured design (:math:`n = 400`, a
planted :math:`2.0\,x_0 x_1`) the real pair scored 467 nats and ``x0*x4`` and
``x1*x4`` scored 8.7 and 6.2 — both above 4.0, neither real.

Screening therefore admits **one block at a time**:

.. math::

   \text{repeat:}\quad
   \text{score the shortlist against } \mathbf{r}^{(t)}
   \;\to\;
   \text{admit the best pair if it clears } \tau
   \;\to\;
   \text{refit}
   \;\to\;
   \mathbf{r}^{(t+1)}

Once :math:`x_0 x_1` is in the model its surface is gone from the residuals, and
the companions it was lending signal to no longer clear the threshold.  The
expensive pre-filter pass over all :math:`\binom{p}{2}` candidates still happens
once, since re-screening rounds pass an explicit shortlist; the added cost is one
refit per admitted block plus a rescore of the retained candidates.  On the
design above, admission dropped from 1.4 pairs per fit to 1.0, all of them real.

Deflation, and what the shortlist has to carry
----------------------------------------------

Leakage is not the only thing a dominant surface does to a round.  It also
*deflates* every other pair.  The Gaussian baseline in :eq:`screen_gain` is the
profiled likelihood at :math:`\hat v = \operatorname{Var}(r)`, and an unmodelled
surface is still in :math:`r` — so a genuine companion is scored against
inflated noise and its gain shrinks by orders of magnitude.

On a measured design (:math:`n = 500`, a planted :math:`8.0\,x_0 x_1` alongside a
genuine :math:`1.2\,x_2 x_3`), :math:`x_2 x_3` scored **2.5 nats** against the
main-effect residuals — under the threshold — and **217.6** in the very next
round, once :math:`x_0 x_1` had been admitted.  Scored on its own, with no
dominant surface present, the same pair is worth about 400.

The shortlist therefore carries **every pair scored in the round**, not only the
ones that cleared :math:`\tau`:

.. important::

   A gain is comparable to ``interaction_gain_threshold`` only *within the round
   that produced it*.  Truncating the shortlist at the threshold would discard a
   deflated candidate before the round in which it becomes visible — repeating,
   one stage later, the pre-filter defect of dropping a pair that is then never
   scored again.

The cost of carrying the rest is bounded by ``max_screen_pairs``, the budget
already opted into, and is paid only per admitted block: on a design where
nothing clears, the loop runs one round and the retention costs nothing.
Recall is bought at a small, measured precision cost — on a purely additive
truth at :math:`p = 30` over 24 seeds, spurious admissions rise from 0.46 to
0.54 per fit, against a threshold that was already admitting 0.46 there.  The
old behaviour's slightly lower count came from truncation, not from control.

Three consequences worth stating plainly:

* ``max_interactions`` is a cap, not the mechanism that controls false
  discovery.  Before this change it was doing that job by accident.
* Neither is the shortlist.  What gates admission is the threshold, in the
  round where the candidate is scored against clean residuals.
* ``screen_gain`` in ``interactions_`` is the gain in the round that admitted
  that block, conditional on every block admitted before it — not a gain
  against the main-effect fit alone.

Candidate pre-ranking
=====================

When :math:`\binom{p}{2}` exceeds ``max_screen_pairs`` (default 40), fitting
every candidate is wasteful — purification alone costs about 2.6 ms per pair at
:math:`n = 1200`, roughly eight times the EM fit that follows it.  A cheap
filter first ranks pairs by the score statistic of a small *tensor surrogate*:
the same construction as a purified tensor block, with a two-column marginal
basis in place of the spline.

Each side contributes

.. math::

   M_j \;=\;
   \begin{cases}
     \dfrac{1}{s_j}\left[\,c_j,\; c_j^{2}\,\right], & x_j \text{ continuous},\\[6pt]
     \left[\,\mathbb{1}[x_j = \ell_1],\;\dots,\;
             \mathbb{1}[x_j = \ell_{K-1}]\,\right],
       & x_j \text{ a factor},\ K \le 6,
   \end{cases}

with :math:`c_j = x_j - \bar x_j` the centered column and
:math:`s_j = \mathrm{sd}(c_j)` — i.e. the whole two-column block is divided
by :math:`s_j`, not the columnwise standardization
:math:`[c_j/s_j,\,(c_j/s_j)^2]`.  The score statistic is invariant to any
invertible column scaling of a full-rank surrogate Gram, so the distinction
does not change rankings; the formula here matches the implementation.  The
surrogate is the product of the two marginal bases, residualized against the
additive span they sit in:

.. math::

   U_{jk} \;=\;
   \left(\mathbf{I} - A_{jk} A_{jk}^{+}\right)
   \left(M_j \otimes_{\text{row}} M_k\right),
   \qquad
   A_{jk} = \left[\,\mathbf{1},\; M_j,\; M_k\,\right],

which is the cheap analogue of the purification in :eq:`purification` — without
it, a column such as :math:`z_j^2 z_k^2` would score on main-effect curvature
the main blocks have already absorbed.  Pairs are then ranked by the
multi-degree-of-freedom score statistic in the metric the screen itself uses,

.. math::

   S_{jk} \;=\;
   \left(U_{jk}^{\top} \mathbf{r}\right)^{\top}
   \left(U_{jk}^{\top} \mathbf{W}\, U_{jk}\right)^{+}
   \left(U_{jk}^{\top} \mathbf{r}\right),

with :math:`\mathbf{W} = \mathbf{I}` for a Gaussian response and the observed
information of the main-effect fit for a Bernoulli one.  Ranking by an
unweighted metric would discard candidates the weighted screen would have kept.
Only the top ``max_screen_pairs`` proceed to the full evidence computation.

Why not a single product
------------------------

Ranking by :math:`\lvert \mathrm{corr}(\tilde{x}_j \odot \tilde{x}_k,
\mathbf{r}) \rvert` — one degree of freedom — is blind to any surface that is
*even* in one of its arguments, because the product is odd there and the
statistic is then pure noise.  A discarded pair is never scored at all, and no
threshold or ``max_interactions`` setting can recover it; this is strictly worse
than a pair that is scored and rejected.

Measured on :math:`4\lvert x_0\rvert \lvert x_1\rvert` at :math:`p = 30`
(435 pairs, 40 kept), the product statistic ranked the true pair 73rd and 301st
on two of six seeds, dropping a surface worth about 1450 nats before it could be
scored.  The surrogate ranks it first on all six, and first on
:math:`\lvert x_0 \rvert x_1`, :math:`x_0 x_1`, and :math:`x_0^2 x_1^2` as well
— the four extra columns cost nothing on the plain bilinear case.  Indicator
marginals also make the ranking invariant to how a factor's categories happen
to be numbered, matching the tensor block itself
(:ref:`tensor_invariance`).

.. note::

   Two residual limits.  A factor with more than six levels falls back to a
   quadratic in its numeric codes, to keep the surrogate's width bounded — that
   is the whole point of a pre-filter.  And the surrogate is quadratic, so a
   surface orthogonal to every degree-two product can still be missed.  Raise
   ``max_screen_pairs`` — up to :math:`\binom{p}{2}`, which disables the filter
   entirely — when a false negative is more costly than the extra computation.

.. _screen_power:

Practical calibration
=====================

Screening power depends strongly on the likelihood.  Binary labels carry far
less information per observation than continuous responses, so the same
interaction needs appreciably more data to clear the same threshold.

On a smooth additive design with a planted :math:`x_0 x_1` term of comparable
strength, the pair is recovered at :math:`n = 80` under the Gaussian
likelihood.  Under the Bernoulli likelihood it is not selected at that size:
over four seeds the planted gain averaged 2.1 nats at :math:`n = 80` and
cleared the threshold in one seed of four, reaching 4/4 by :math:`n = 150`.
The test fixtures use :math:`n = 400`, which carries margin across all four
variants.

This deficit is *information-theoretic, not a screening artifact*.  Making the
screen coherent (:ref:`logistic_screen`) left the detection sizes unchanged,
because the same Bernoulli observations simply say less about a smooth
interaction surface than Gaussian ones of comparable signal.  A coherent screen
shrinks the gap to the Gaussian case only insofar as it stops mis-scoring; it
cannot close it.

.. important::

   An empty ``interactions_`` on a small classification problem is evidence
   that screening lacked power, **not** evidence that no interaction exists.
   Before concluding absence, lower ``interaction_gain_threshold``, raise
   ``max_screen_pairs``, or check whether :math:`n` is simply too small.

Controlling the search
======================

.. list-table::
   :header-rows: 1
   :widths: 34 12 54

   * - Parameter
     - Default
     - Effect
   * - ``interactions``
     - ``"auto"``
     - ``False`` skips screening entirely and fits a purely additive model.
   * - ``interaction_gain_threshold``
     - ``4.0``
     - Minimum evidence gain in nats.  Lower admits more surfaces.
   * - ``max_interactions``
     - ``8``
     - Hard cap on admitted surfaces, and so on re-screening rounds.
   * - ``max_screen_pairs``
     - ``40``
     - Candidates scored by full evidence; above this the tensor-surrogate
       pre-filter engages.
