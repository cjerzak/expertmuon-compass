module

public import Compass.TightBound

/-! Error propagation for a sequence of computed iterates. The local error can
include coefficient conversion, accumulation order, storage and fused kernels.
The theorem needs bounds on the actual residuals, not a particular compiler. -/

@[expose] public section
noncomputable section
namespace Compass.NS
open Matrix

variable {m n : ℕ}

theorem Frame.le_op {A U : Mat m n} {σ : Fin n → ℝ} {V : Mat n n}
    (h : Frame A U σ V) (i : Fin n) : σ i ≤ op A := by
  have he : ‖fun j => σ j ^ 2‖ ≤ op A ^ 2 := by
    rw [← op_gram, h.gram, op_conjugate h.orthogonal, op_diagonal]
  have hi := (pi_norm_le_iff_of_nonneg (sq_nonneg _)).mp he i
  rw [Real.norm_of_nonneg (sq_nonneg _)] at hi
  exact (sq_le_sq₀ (h.nonneg i) (op_nonneg A)).mp hi

theorem step_margin {X : Mat m n} (hx : op X ≤ 1.21) : op (step X) ≤ 1.208 := by
  obtain ⟨U, V, h⟩ := exists_frame X
  exact h.step_frame.op_le (by norm_num) fun i => p_margin ⟨h.nonneg i, (h.le_op i).trans hx⟩

section
open scoped Matrix.Norms.L2Operator

theorem op_triangle (X Y : Mat m n) : op X ≤ op Y + op (X - Y) := by
  unfold op
  calc
    ‖X‖ = ‖Y + (X - Y)‖ := by rw [add_comm, sub_add_cancel]
    _ ≤ _ := norm_add_le _ _
end

open scoped Matrix.Norms.Frobenius

theorem op_residual (X Y : Mat m n) : op X ≤ op Y + ‖X - Y‖ :=
  (op_triangle X Y).trans (add_le_add_right (l2_opNorm_le_frobenius_norm _) _)

/-- Error recurrence. D bounds normalization error and r i bounds the
Frobenius residual of the step from i to i + 1. -/
def accumulated (D : ℝ) (r : ℕ → ℝ) : ℕ → ℝ
  | 0 => D
  | k + 1 => r k + 4.25 * accumulated D r k

/-- A small absolute operator residual is sufficient to keep every computed
iterate inside the certified interval. This can be smaller than the Frobenius
residual. The bound applies even if intermediate singular vectors change. -/
theorem inexact (k : ℕ) {ε D : ℝ} (he : 0 < ε) (A : Mat m n)
    (Z : ℕ → Mat m n) (r : ℕ → ℝ) (h0 : ‖Z 0 - normalize ε A‖ ≤ D)
    (hz : op (Z 0) ≤ 1.21)
    (hr : ∀ i < k, ‖Z (i+1) - step (Z i)‖ ≤ r i)
    (hp : ∀ i < k, op (Z (i+1) - step (Z i)) ≤ 0.002) :
    op (Z k) ≤ 1.21 ∧ ‖Z k - run k ε A‖ ≤ accumulated D r k := by
  induction k with
  | zero => exact ⟨hz, h0⟩
  | succ k ih =>
    obtain ⟨hs, hd⟩ := ih (fun i hi => hr i (Nat.lt_succ_of_lt hi))
      (fun i hi => hp i (Nat.lt_succ_of_lt hi))
    constructor
    · exact (op_triangle _ _).trans
        ((add_le_add (step_margin hs) (hp k k.lt_succ_self)).trans (by norm_num))
    · rw [run_succ, accumulated]
      exact (norm_sub_le_norm_sub_add_norm_sub _ (step (Z k)) _).trans
        (add_le_add (hr k k.lt_succ_self) ((step_bound hs (op_run k he A)).trans
          (mul_le_mul_of_nonneg_left hd (by norm_num))))

/-- Version using only Frobenius residuals. The input A' may itself be
an approximate Nesterov matrix. -/
theorem inexact_input (k : ℕ) {ε D : ℝ} (he : 0 < ε) (A A' : Mat m n)
    (Z : ℕ → Mat m n) (r : ℕ → ℝ) (h0 : ‖Z 0 - normalize ε A'‖ ≤ D)
    (hD : D ≤ 0.21) (hr : ∀ i < k, ‖Z (i+1) - step (Z i)‖ ≤ r i)
    (hp : ∀ i < k, r i ≤ 0.002) :
    ‖Z k - run k ε A‖ ≤ accumulated D r k + 3.4445 ^ k * ‖A' - A‖ / denom ε ‖A'‖ ‖A‖ := by
  have hz : op (Z 0) ≤ 1.21 := (op_residual _ _).trans
    ((add_le_add (op_normalize he A') (h0.trans hD)).trans (by norm_num))
  have hb := inexact k he A' Z r h0 hz hr (fun i hi =>
    (l2_opNorm_le_frobenius_norm _).trans ((hr i hi).trans (hp i hi)))
  exact (norm_sub_le_norm_sub_add_norm_sub _ (run k ε A') _).trans
    (add_le_add hb.2 (tight_bound k he A' A))

end Compass.NS
