# Formal properties of PCDS

**Setup.** For developer-day *t* and feature *i*: raw value x_{i,t} ≥ 0; baseline median m_{i,t} and scale
s_{i,t} = max(1.4826·MAD, f_i) ≥ f_i > 0 computed from the developer's *past* window (causal);
z_{i,t} = clip((x_{i,t} − m_{i,t}) / s_{i,t}, −c, c); weights w_i ≥ 0; bias b.
g_t = b + Σ_i w_i z_{i,t};  B_t = σ(g_t);  S_t = λB_t + (1−λ)S_{t−1}, S_0 = B_0, λ∈(0,1];
A_t ∈ [0,1] (rescaled, clipped Isolation-Forest score);  R_t = αS_t + (1−α)A_t, α∈[0,1].

---

## Theorem 1 (Boundedness and monotonicity)
(a) 0 < B_t < 1, 0 < S_t < 1, and 0 ≤ R_t ≤ 1 for all t.
(b) With baselines held fixed, B_t and S_t are non-decreasing in every raw feature value x_{i,s}, s ≤ t.

**Proof.** (a) σ maps ℝ into (0,1), so B_t ∈ (0,1). S_0 = B_0 ∈ (0,1); if S_{t−1} ∈ (0,1) then S_t is a convex
combination of two numbers in (0,1), hence in (0,1). A_t ∈ [0,1] by the clipping in its definition, and R_t is a
convex combination of S_t and A_t.
(b) x ↦ (x − m)/s is increasing (s > 0), clip is non-decreasing, w_i ≥ 0, so g_t is non-decreasing in x_{i,t};
σ is increasing, so B_t is. Unrolling the EWMA, S_t = (1−λ)^t B_0 + Σ_{s=1}^{t} λ(1−λ)^{t−s} B_s with all coefficients
≥ 0, hence S_t is non-decreasing in each B_s and therefore in each x_{i,s}. ∎

*Remark.* Monotonicity is claimed for B and S only; R includes the Isolation-Forest term, which is not monotone.

## Theorem 2 (Stability / Lipschitz bound)
Fix baselines. If feature i on day t changes by δ, then
|ΔB_t| ≤ ¼·w_i·|δ| / f_i,   and   |ΔS_{t+k}| ≤ (1−λ)^k · λ · ¼ · w_i·|δ| / f_i  for k ≥ 0.

**Proof.** σ'(u) = σ(u)(1−σ(u)) ≤ ¼. Clip is 1-Lipschitz, and z is affine in x with slope 1/s ≤ 1/f_i, so
|Δz_{i,t}| ≤ |δ|/f_i and |Δg_t| ≤ w_i|δ|/f_i. The mean-value theorem gives |ΔB_t| ≤ ¼|Δg_t|.
The EWMA is linear: a one-day change ΔB_t propagates as ΔS_{t+k} = λ(1−λ)^k ΔB_t. ∎

*Consequences.* (i) One unusual day cannot swing the smoothed score arbitrarily; its influence decays geometrically.
(ii) For the mean-type features (night, low_effort, frustration ∈ [0,1]), adding one commit to a day that already has
n ≥ 1 commits changes the feature by at most 1/(n+1) ≤ ½, so the bound is explicit. session is capped at 16 h.
*Limitation:* baselines themselves drift slowly as history grows; this effect is not covered (it is O(1/W) per step).

## Theorem 3 (Exact explanations)
Let v(S) = b + Σ_{i∈S} w_i z_i + Σ_{i∉S} w_i μ_i, with μ_i = E[z_i] the reference mean. The Shapley value of feature i is
**φ_i = w_i (z_i − μ_i)**, and Σ_i φ_i = g(z) − g(μ) (efficiency).

**Proof.** For any S ∌ i: v(S∪{i}) − v(S) = w_i z_i − w_i μ_i, independent of S. Shapley's value is a weighted average
of marginal contributions with weights summing to 1, so φ_i equals that constant. Summing over i gives g(z) − g(μ). ∎

*Remark.* Exact on the **logit** scale. On the probability scale σ is non-linear, so the dashboard reports logit-scale
contributions. Verified by brute-force subset enumeration in `tests/test_codelens.py::test_t3_shapley_exact`.

## Proposition 4 (Stable habits are not flagged — personalisation)
If a developer's feature i equals a constant c for the whole baseline window, then z_{i,t} = 0 when x_{i,t} = c,
for every c. In particular a habitual night-owl and an early-bird with otherwise identical behaviour receive the
same score once past the cold-start period.

**Proof.** The window median is c and MAD = 0, so z = (c − c)/max(0, f_i) = 0. ∎
(Tested in `test_personal_baseline_helps_owls`. Fixed-threshold methods score the two developers very differently.)

## Proposition 5 (Complexity)
For a developer with n commits over D ≤ n active days, F features, window W, t trees, subsample ψ:
extraction O(n log n) (sorting); z-scores O(D·F·W log W); EWMA O(D); Isolation Forest O(tψ log ψ + D·t log ψ).
With F, W, t, ψ constants, total **O(n log n)**.

---
### What is *not* claimed
No optimality, convergence-rate or generalisation guarantee is claimed. Validity of the score as a burnout indicator is
established **empirically** (survey correlation, ablations), not by theorem.
