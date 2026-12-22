module

public import Compass.Dilation
public import Compass.Normalization

/-! The paper's five-step proposition and the stronger perturbation estimate
for an arbitrary number of steps. -/

@[expose] public section
noncomputable section
namespace Compass.NS
open Matrix
open scoped Matrix.Norms.Frobenius

variable {m n : ℕ}

theorem run_bound (k : ℕ) {ε : ℝ} (he : 0 < ε) (A B : Mat m n) :
    ‖run k ε A - run k ε B‖ ≤ 4.25 ^ k * ‖A - B‖ / denom ε ‖A‖ ‖B‖ := by
  induction k with
  | zero =>
    rw [run_zero, run_zero, pow_zero, one_mul]
    exact normalize_bound he A B
  | succ k ih =>
    rw [run_succ, run_succ]
    refine (step_bound (op_run k he A) (op_run k he B)).trans ?_
    refine (mul_le_mul_of_nonneg_left ih (by norm_num : (0 : ℝ) ≤ 4.25)).trans_eq ?_
    rw [pow_succ', ← mul_div_assoc, ← mul_assoc]

theorem run_bound_min (k : ℕ) {ε : ℝ} (he : 0 < ε) (A B : Mat m n) :
    ‖run k ε A - run k ε B‖ ≤ 4.25 ^ k * ‖A - B‖ / (min ‖A‖ ‖B‖ + ε) :=
  (run_bound k he A B).trans (div_le_div_of_nonneg_left (by positivity)
    (add_pos_of_nonneg_of_pos (le_min (norm_nonneg _) (norm_nonneg _)) he)
    (min_le_denom (norm_nonneg _) (norm_nonneg _) he))

/-- Five Newton–Schulz iterations. 'singular' includes zero padding to n
entries. 'transformed' means five applications of p after normalization. -/
theorem five {ε : ℝ} (he : 0 < ε) (A B : Mat m n) :
    (∀ x ∈ Set.Icc (0 : ℝ) 1.21, p^[5] x ∈ Set.Icc (0 : ℝ) 1.21) ∧
    (∀ x : ℝ, 0 < x → 0 < p^[5] x) ∧
    (∀ U σ V, SciLean.LinearAlgebra.IsSVD A U σ V →
      run 5 ε A = U * diagonal (transformed 5 ε A σ) * Vᵀ) ∧
    Finset.univ.val.map (singular (run 5 ε A)) =
      Finset.univ.val.map (transformed 5 ε A (singular A)) ∧
    (run 5 ε A).rank = A.rank ∧
    op (run 5 ε A) ≤ 1.21 ∧
    ‖run 5 ε A‖ ≤ 1.21 * Real.sqrt A.rank ∧
    ‖run 5 ε A - run 5 ε B‖ ≤ 2 * 4.25 ^ 5 * ‖A - B‖ / (min ‖A‖ ‖B‖ + ε) := by
  refine ⟨fun _ => iterate_range 5, fun _ => iterate_pos 5,
    fun _ _ _ h => spectral h 5 he, singular_run 5 he A, rank_run 5 he A,
    op_run 5 he A, frob_run 5 he A, (run_bound_min 5 he A B).trans ?_⟩
  apply div_le_div_of_nonneg_right _ (add_nonneg (le_min (norm_nonneg _) (norm_nonneg _)) he.le)
  exact mul_le_mul_of_nonneg_right (by norm_num) (norm_nonneg _)

end Compass.NS
