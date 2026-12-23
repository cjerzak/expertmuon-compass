module

public import Compass.NewtonSchulz
public import Compass.IterateSlope

/-! Apply the scalar estimate to the composition in a fixed spectral basis
for each input. No intermediate matrix needs operator norm at most one. -/

@[expose] public section
noncomputable section
namespace Compass.NS
open Matrix
open scoped Matrix.Norms.Frobenius

section Symmetric
variable {I : Type*} [Fintype I] [DecidableEq I]

theorem rotated_iterate {Q : Matrix I I ℝ} (hq : Q ∈ orthogonalGroup I ℝ)
    (k : ℕ) (d : I → ℝ) :
    step^[k] (rotated Q d) = rotated Q (fun i => p^[k] (d i)) := by
  induction k with
  | zero => rfl
  | succ k ih =>
    rw [Function.iterate_succ_apply', ih, rotated_step hq]
    simp only [Function.iterate_succ_apply']

theorem symmetric_iterate_bound {X Y : Matrix I I ℝ} (k : ℕ)
    (hx : X.IsHermitian) (hy : Y.IsHermitian)
    (ha : ∀ i, |hx.eigenvalues i| ≤ 1) (hb : ∀ i, |hy.eigenvalues i| ≤ 1) :
    ‖step^[k] X - step^[k] Y‖ ≤ 3.4445 ^ k * ‖X - Y‖ := by
  rw [diagonalize hx, diagonalize hy, rotated_iterate hx.eigenvectorUnitary.property,
    rotated_iterate hy.eigenvectorUnitary.property]
  exact rotated_bound hx.eigenvectorUnitary.property hy.eigenvectorUnitary.property
    (by positivity) (fun i j => iterate_lipschitz k (ha i) (hb j))

end Symmetric

section Rectangular
variable {R C : Type*} [Fintype R] [Fintype C]

theorem dilation_iterate (k : ℕ) (X : Matrix R C ℝ) :
    step^[k] (dilation X) = dilation (step^[k] X) := by
  induction k with
  | zero => rfl
  | succ k ih =>
    rw [Function.iterate_succ_apply', Function.iterate_succ_apply' step k X, ih, dilation_step]

theorem iterate_bound [DecidableEq R] [DecidableEq C] {X Y : Matrix R C ℝ} (k : ℕ)
    (hx : op X ≤ 1) (hy : op Y ≤ 1) :
    ‖step^[k] X - step^[k] Y‖ ≤ 3.4445 ^ k * ‖X - Y‖ := by
  have h := symmetric_iterate_bound k (symmetric_dilation X) (symmetric_dilation Y)
    (fun i => (dilation_eigenvalue X i).trans hx) (fun i => (dilation_eigenvalue Y i).trans hy)
  rw [dilation_iterate, dilation_iterate, dilation_sub, dilation_sub] at h
  have h2 := pow_le_pow_left₀ (norm_nonneg _) h 2
  rw [dilation_sq, mul_pow, dilation_sq, ← mul_assoc, mul_comm _ (2 : ℝ), mul_assoc,
    ← mul_pow] at h2
  exact (sq_le_sq₀ (norm_nonneg _) (by positivity)).mp
    (le_of_mul_le_mul_left h2 (by norm_num))

end Rectangular

variable {m n : ℕ}

theorem op_normalize {ε : ℝ} (he : 0 < ε) (X : Mat m n) : op (normalize ε X) ≤ 1 := by
  obtain ⟨U, V, h⟩ := exists_frame X
  exact (h.normalize_frame he).op_le zero_le_one fun i => (h.normalized_range he i).2.le

theorem tight_bound (k : ℕ) {ε : ℝ} (he : 0 < ε) (X Y : Mat m n) :
    ‖run k ε X - run k ε Y‖ ≤ 3.4445 ^ k * ‖X - Y‖ / denom ε ‖X‖ ‖Y‖ := by
  rw [mul_div_assoc]
  exact (iterate_bound k (op_normalize he X) (op_normalize he Y)).trans
    (mul_le_mul_of_nonneg_left (normalize_bound he X Y) (by positivity))

theorem tight_bound_min (k : ℕ) {ε : ℝ} (he : 0 < ε) (X Y : Mat m n) :
    ‖run k ε X - run k ε Y‖ ≤ 3.4445 ^ k * ‖X - Y‖ / (min ‖X‖ ‖Y‖ + ε) :=
  (tight_bound k he X Y).trans (div_le_div_of_nonneg_left (by positivity)
    (add_pos_of_nonneg_of_pos (le_min (norm_nonneg _) (norm_nonneg _)) he)
    (min_le_denom (norm_nonneg _) (norm_nonneg _) he))

end Compass.NS
