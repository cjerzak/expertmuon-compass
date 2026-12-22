module

public import IEEE
public import Compass.Inexact

/-! Separate storage error in the JAX loop constants from arithmetic error.
All three binary32 words come from the traced scan. -/

@[expose] public section
noncomputable section
namespace Compass.Jax
open NumLean NS Matrix
open scoped Matrix.Norms.L2Operator

variable {m n : ℕ}

def stored (m n : ℕ) : Constants :=
  { nominal m n with
    linear := toReal (Float32.ofBits linearWord)
    cubic := toReal (Float32.ofBits cubicWord)
    quintic := toReal (Float32.ofBits quinticWord) }

theorem coefficient_error (k : Constants) {X : Mat m n} (hx : op X ≤ 1.21) :
    op (iteration k X - step X) ≤ |k.linear - 3.4445| * 1.21 +
      (|k.cubic - -4.7750| * 1.21 ^ 2 + |k.quintic - 2.0315| * (1.21 ^ 2 * 1.21 ^ 2)) * 1.21 := by
  let G := X * Xᵀ
  have hg : op G ≤ 1.21 ^ 2 := by
    have h := op_gram Xᵀ
    rw [op_transpose, transpose_transpose] at h
    exact h.trans_le (pow_le_pow_left₀ (op_nonneg X) hx 2)
  have hgg : op (G * G) ≤ 1.21 ^ 2 * 1.21 ^ 2 :=
    (l2_opNorm_mul G G).trans (mul_self_le_mul_self (op_nonneg _) hg)
  have h : iteration k X - step X =
      (k.linear - 3.4445) • X +
        ((k.cubic - -4.7750) • G + (k.quintic - 2.0315) • (G * G)) * X := by
    simp only [iteration, step, G, sub_smul, Matrix.add_mul, Matrix.sub_mul]
    abel
  rw [h]
  refine (norm_add_le _ _).trans (add_le_add ?_ ?_)
  · rw [norm_smul, Real.norm_eq_abs]
    exact mul_le_mul_of_nonneg_left hx (abs_nonneg _)
  · refine (l2_opNorm_mul _ _).trans (mul_le_mul ?_ hx (norm_nonneg _) (by positivity))
    refine (norm_add_le _ _).trans ?_
    rw [norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs]
    exact add_le_add (mul_le_mul_of_nonneg_left hg (abs_nonneg _))
      (mul_le_mul_of_nonneg_left hgg (abs_nonneg _))

/-- Uniform over rectangular matrices of arbitrary size. Only the coefficients
are rounded in this comparison, and all arithmetic after storage is real. -/
theorem stored_error {X : Mat m n} (hx : op X ≤ 1.21) :
    op (iteration (stored m n) X - step X) ≤ 0.00000047 := by
  refine (coefficient_error (stored m n) hx).trans ?_
  norm_num [stored, linearWord, cubicWord, quinticWord,
    NumLean.Float32.Lemmas.toReal_ofBits, bitsValue32, UInt32.toNat_ofNat]

theorem stored_margin {X : Mat m n} (hx : op X ≤ 1.21) :
    op (iteration (stored m n) X) ≤ 1.20800047 :=
  (op_triangle _ _).trans
    ((add_le_add (step_margin hx) (stored_error hx)).trans (by norm_num))

end Compass.Jax
