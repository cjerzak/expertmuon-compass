# What the proofs establish

The labels below refer to the sources included by `iclr2027_conference.tex`. [Reproduction instructions and the JAX trust boundary](README.md) are separate from these results.

## A wording change worth considering

The five Newton–Schulz steps preserve a paired singular-vector representation and rank in exact arithmetic. **They can increase the gap between singular values.** Take $D=\operatorname{diag}(0.8,0.6)$ and $\xi=10^{-7}$. Its Frobenius norm is one. After normalization and five steps the singular values are approximately $1.119204$ and $0.722876$. [`NS.Example.spread_increases`](Compass/Spread.lean) proves that the gap grows from $0.2$ to more than $0.396$, and the ratio grows as well. The proof uses rational enclosures checked at each composition.

A second unit-norm example explains why the proof tracks a permutation. For $D=\operatorname{diag}(12/13,5/13)$ the order reverses. [`NS.Example.order_reverses`](Compass/Spread.lean) proves that the first diagonal entry after five steps is positive and below $0.72$, while the second exceeds $1.05$. Sorting the output would swap their positions.

This qualifies the informal sentence about bringing singular values closer in `Main_Chapters/03-method.tex`. The formal proposition `prop:cth-polynomial` holds. A precise replacement would be

> In exact arithmetic, the iterations preserve a paired singular-vector decomposition of $D$ and apply $P_5$ to each normalized singular value. The ordering and spacing of the transformed values can change.

The subsequent Compass rescaling has a different property. It multiplies the whole proposed matrix by one positive scalar, preserving its normalized direction and ratios of nonzero singular values. This statement concerns the proposal before applying the signed learning rate and adding decoupled weight decay.

## Family and row factors

For a fixed nonempty family, let $a_e$ be the matrix scores, $\bar a$ their mean, $v_e=\min(1,a_e/\bar a)$, and $\mu$ the mean of $\min(a_e,\bar a)$. The scores include the positive offset $\epsilon$. For $0\le\lambda\le1$, the row weights are $h_r=1-\lambda+\lambda q_r$.

| Manuscript claim | Lean result |
| --- | --- |
| `eq:cth-cancel` and `eq:family-mean-property` | [`gate_avg`, `family_clamps`, `family_pos` and `family_avg`](Compass/Factors.lean) establish $c_e=\min(a_e,\bar a)/\mu>0$ and $\bar c=1$. The paper's count assumption $E\epsilon\le1$ suffices for the literal clamps. |
| `eq:radius-bounds` and `eq:radius-energy-proof` | [`weight_range`](Compass/Factors.lean) and [`radius_energy`, `radius_pos`, `radius_range`, `radius_lower` and `radius_match`](Compass/Rows.lean) prove the squared-energy formula, $0<\alpha\le1$, the zero rule $\alpha(0)=1$, and norm matching with row weighting when $\lVert O\rVert_F\ge\tau$. The lower bound $1-\lambda$ also needs that floor condition for nonzero inputs. |
| `eq:direction-property` | [`geometry`](Compass/Geometry.lean) proves positive scalar rescaling and the SVD statements. Interpret normalized directions and ratios with nonzero denominators. Lean defines division by zero to be zero. |
| `sec:properties`, negative alignment | [`attenuation` and `all_negative`](Compass/Geometry.lean) give a quantitative statement and the all-nonpositive case. |

Two refinements explain the role of the rest of the family.

* For scores in $[\epsilon,1+\epsilon]$, [`gate_mean_range`](Compass/GateMean.lean) proves $\bar v\ge 2(\sqrt{\epsilon(1+\epsilon)}-\epsilon)$. The argument averages the line joining the endpoints of the concave cap and completes a square. For $\epsilon=10^{-6}$ this gives $\bar v\ge0.001998$ and $c_e\le 1/0.001998$. Both clamps are inactive in the nominal real model at every family size.
* If a fraction $q$ of the family scores at least $\epsilon+d$, with $d\ge0$, then $\mu\ge\epsilon+dq^2$. An expert with nonpositive alignment receives $c_e\le\epsilon/(\epsilon+dq^2)$ and a proposal of norm at most $s\,\epsilon\lVert O_e\rVert_F/(\epsilon+dq^2)$. When all alignments are nonpositive every family factor is exactly one.

## The main perturbation theorem

Keep the active family, shape factor $s$, floor $\tau$, and strength $\lambda$ fixed. Use the notation of `thm:cth-stability`. The three deltas are the maximum changes in direction, matrix score and row score. $R$ is the largest second-family direction norm, $A$ the smaller mean capped score, and $B$ the smallest row-score mean across both families. Both denominators are at least $\epsilon$.

[`paper_bound` and `stability`](Compass/Stability.lean) establish

$$
\frac1E\sum_e\lVert V_e-\widetilde V_e\rVert_F
\le s\left(L\delta_O+\frac{2R\delta_a}{A}
+\frac{2\lambda R\delta_b}{B}\right).
$$

| Valid $L$ | Conditions and proof |
| --- | --- |
| $3$ | The statement in `eq:cth-stability`. |
| $2$ | Uniform over all directions, including those below the floor. [`project_towards`](Compass/Radius.lean) bounds the effect of changing the normalized direction by projecting onto the smaller ball. |
| $\sqrt{4/3}\approx1.154701$ | [`stability_above_floor`](Compass/Stability.lean) applies when each nonzero direction in both families has norm at least $\tau$. This includes the unfloored map. |

The supporting lemmas are [`family_error_avg` and `weight_error`](Compass/Factors.lean) for `lem:cth-normalization`, [`phi_bound` and `radius_map_error`](Compass/Radius.lean) for `lem:cth-radial`, and [`cosine_error` and `score_error`](Compass/Scores.lean) for `lem:cth-cosine`. The gradient and direction may be dependent.

**Sharpness has two scopes.** With a positive floor and unit weights, the map on a unit ray takes $t$ to $t^2/\tau$ below $\tau$. The left derivative at the floor is two. [`compass_sharp`](Compass/Sharpness.lean) rules out any smaller uniform coefficient even with actual scores, one expert and two zero gradients, when the directions are free inputs. For the unfloored radius lemma, [`phi_above_floor`](Compass/AboveFloor.lean) uses the two complementary row weights $h_i$ and $\sqrt{1-h_i^2}$ to split the inner product. [`radius_unfloored_optimal`](Compass/AboveFloorSharp.lean) proves optimality over all fixed weight vectors in $[0,1]^m$ using $h=(1,0)$. That lower bound concerns the radius lemma. Actual finite positive scores produce strictly positive row weights.

## Newton–Schulz and gradient sensitivity

[`NS.five`](Compass/NewtonSchulz.lean) proves `prop:cth-polynomial` for rectangular matrices, including zero and rank-deficient inputs. It uses [SciLean's SVD](Compass/Iteration.lean), with zero padding and a multiset comparison for sorted output singular values. Rank is preserved, the operator norm is at most $1.21$, and the Frobenius norm is at most $1.21\sqrt{\operatorname{rank}(D)}$.

Let $F_k$ normalize by $\lVert D\rVert_F+\xi$, $\xi>0$, then apply $k$ quintic steps. [`NS.tight_bound`](Compass/TightBound.lean) gives

$$
\lVert F_k(D)-F_k(D')\rVert_F
\le \frac{3.4445^k\,\lVert D-D'\rVert_F}
{\sqrt{(\lVert D\rVert_F+\xi)(\lVert D'\rVert_F+\xi)}}.
$$

At five steps the numerator constant is about **484.876**. The paper's valid bound uses **2773.158** and the smaller of the two shifted norms. [`NS.optimal`](Compass/Optimal.lean) rules out a smaller uniform prefactor already on $1\times1$ matrices near zero, even with that smaller denominator.

The [normalization identity](Compass/Normalization.lean) gives a nonnegative remainder. [Bernstein certificates](Compass/Polynomial.lean) give $0\le p(x)\le1.208$ on $[0,1.21]$ and the derivative is bounded in magnitude by $4.25$ on the symmetric interval. For an input starting in $[-1,1]$, [`slope_reserve`](Compass/IterateSlope.lean) uses $w(x)=1$ for $|x|\le1.17$ and $1.25$ otherwise. The inequality $|p'(x)|w(p(x))\le3.4445w(x)$ telescopes along an orbit. [Symmetric dilation](Compass/Dilation.lean) transfers the resulting scalar bound to rectangular matrices.

At fixed previous momentum, $D-D'=(1+\beta)(G-G')$. [`Muon.gradient_bound`](Compass/Gradient.lean) composes direction and cosine bounds with factor stability for any supplied clipped gradients. [`Jax.packed_stability`](Compass/Jax/Stability.lean) carries this through the real trace to the additive parameter changes. At fixed parameters the decay terms cancel and the bound gains a factor of the absolute learning rate.

## Numerical guarantees and limits

[`packed_nominal` and `packed_inactive`](Compass/Jax/Packed.lean) identify the exact trace with the Compass proposal, the signed rate, decay and momentum refresh. An inactive expert has zero delta and unchanged momentum. A routed zero gradient can still update momentum and parameters. [`factors_inactive`](Compass/Jax/Factors.lean) gives two unit factors on an inactive expert.

* [`stored_error`](Coefficients.lean) bounds the operator-norm effect of storing the three actual JAX coefficients as binary32 by $4.7\cdot10^{-7}$ per step on the operator ball of radius $1.21$. All subsequent arithmetic in this comparison is exact.
* [`NS.inexact`](Compass/Inexact.lean) permits a computed normalized matrix of operator norm at most $1.21$ and per-step operator residuals at most $0.002$. The computed iterates then remain in the ball. If $D_0$ bounds the initial Frobenius error and $r_i$ bounds step $i$'s Frobenius residual, a valid recurrence is $E_0=D_0$ and $E_{i+1}=r_i+4.25E_i$. [`packed_residual`](Compass/Jax/Residual.lean) combines this with input, factor and final arithmetic errors under explicit hypotheses.
* [NumLean arithmetic bounds](NumLeanBridge.lean) cover momentum and Nesterov calculations, scaling and decay, and dot products and weighted energies reduced along arbitrary binary trees subject to finiteness and depth conditions. [IEEE.lean](IEEE.lean) specializes the rounding model to binary32 and binary64 and proves local results for division, caps, square roots, radius and a fused momentum operation. Hardware evaluation order, fusion and underflow behavior matter.

[The CPU observations](Observations.lean) compare decoded words with checked real enclosures. Each word must also have a finite exponent field.

| Case | Certified statement |
| --- | --- |
| [Scalar packed step](Compass/Jax/Enclosures.lean) | The returned delta is within $10^{-7}$ of the real result near $-0.01866091156$. The returned momentum is one. |
| [Wide and tall packed steps](Compass/Jax/Rectangular.lean) | For each of $2\times4$ and $4\times2$, the whole delta and the whole next momentum each differ from the real trace by at most $2\cdot10^{-7}$ in Frobenius norm. The expert is active with zero gradient, nonzero momentum and nonzero weight decay. |
| [Two active experts and one inactive](Compass/Jax/GateSamples.lean) | The mean of the two decoded family factors differs from one by a **nonzero** amount below $10^{-7}$. The inactive factors equal one. |
| [Below the norm floor](Compass/Jax/GateSamples.lean) | With $O=2^{-55}$ and zero gradient the observed radius is within $10^{-8}$ of the real value near $0.0277555756$. |
| [Energy underflow](Underflow.lean) | $2^{-80}$ is representable and its binary32 square is zero. The CPU radius is one. The real radius is $10^{15}/2^{80}\approx8.27\cdot10^{-10}$. The resulting absolute error in the radius-scaled entry is below $10^{-24}$. |

These finite examples explain why exact identities such as mean one, and even close agreement of the radius itself, require care in a floating-point claim. The conclusions concern one update. No convergence or model-quality result is inferred.
