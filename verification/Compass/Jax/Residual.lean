module

public import Compass.Inexact
public import Compass.Jax.Packed

/-! Compare a computed additive update with the nominal real JAX trace.
The supplied residuals may be bounded by arithmetic theorems or measured
independently. None of the hypotheses assumes an XLA evaluation order. -/

@[expose] public section
noncomputable section
namespace Compass.Jax
open NS
open scoped Matrix.Norms.Frobenius

variable {m n : ℕ}

/-- A radius error is charged in proportion to the size of the computed
matrix. A branch change at nearly zero energy need not cause a large update. -/
theorem scaled_change (X Y : Mat m n) (s c r c' r' : ℝ) {d : ℝ} (hd : ‖Y - X‖ ≤ d) :
    ‖((s * c) * r) • X - ((s * c') * r') • Y‖ ≤
      |s| * (|c * r| * d + (|c| * |r - r'| + |r'| * |c - c'|) * ‖Y‖) := by
  have hf : |c * r - c' * r'| ≤ |c| * |r - r'| + |r'| * |c - c'| := by
    rw [← abs_mul, ← abs_mul]
    convert abs_add_le (c * (r - r')) (r' * (c - c')) using 2
    ring
  rw [mul_assoc, mul_assoc, mul_smul, mul_smul s, ← smul_sub, norm_smul, Real.norm_eq_abs]
  apply mul_le_mul_of_nonneg_left _ (abs_nonneg _)
  have he : (c * r) • X - (c' * r') • Y =
      (c * r) • (X - Y) + (c * r - c' * r') • Y := by
    rw [smul_sub, sub_smul]
    abel
  rw [he]
  refine (norm_add_le _ _).trans ?_
  rw [norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs, norm_sub_rev]
  exact add_le_add (mul_le_mul_of_nonneg_left hd (abs_nonneg _))
    (mul_le_mul_of_nonneg_right hf (norm_nonneg _))

/-- A posteriori error at an active expert. A' is the computed Nesterov
input. Z records the normalized and five subsequent matrices, in the original
orientation. c' and r' are the decoded family and radius factors. The final
residual ρ covers scaling, decay and the signed learning rate, including
differences between stored and nominal constants. -/
theorem packed_residual {E : Type*} [Fintype E] (G M P : E → Mat m n)
    (active : E → Bool) (e : Active active) (lr l : ℝ)
    (A' : Mat m n) (Z : ℕ → Mat m n) (c' r' : ℝ) (out : Mat m n)
    (D : ℝ) (err : ℕ → ℝ) (ρ : ℝ) :
    let k := nominal m n
    let A := inputs k active G M
    let O := orth k A
    let f := factors k O (masked active G) active l
    let c := f.1 e.val
    let r := f.2 e.val
    let d := accumulated D err 5 +
      3.4445 ^ 5 * ‖A' - A e.val‖ / denom k.nsEps ‖A'‖ ‖A e.val‖
    ‖Z 0 - normalize k.nsEps A'‖ ≤ D → D ≤ 0.21 →
    (∀ i < 5, ‖Z (i+1) - step (Z i)‖ ≤ err i) →
    (∀ i < 5, err i ≤ 0.002) →
    ‖(-lr) • (((k.shapeScale * c') * r') • Z 5 + k.decay • P e.val) - out‖ ≤ ρ →
    ‖(packed k G M P active lr l).1 e.val - out‖ ≤
      |lr| * (|k.shapeScale| *
        (|c * r| * d + (|c| * |r - r'| + |r'| * |c - c'|) * ‖Z 5‖)) + ρ := by
  intro k A O f c r d h0 hD hr hp hρ
  have hd : ‖Z 5 - O e.val‖ ≤ d := by
    unfold O
    rw [orth_eq (nominal_quintic m n)]
    exact inexact_input 5 (by norm_num [k, nominal]) _ A' Z err h0 hD hr hp
  rw [packed_entry k G M P active lr l e]
  refine (norm_sub_le_norm_sub_add_norm_sub _ _ _).trans (add_le_add ?_ hρ)
  rw [← smul_sub, add_sub_add_right_eq_sub, norm_smul, Real.norm_eq_abs, abs_neg]
  exact mul_le_mul_of_nonneg_left
    (scaled_change (O e.val) (Z 5) k.shapeScale c r c' r' hd) (abs_nonneg _)

end Compass.Jax
