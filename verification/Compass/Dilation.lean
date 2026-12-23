module

public import Compass.Symmetric
public import Compass.Spectrum

/-! Symmetric dilation transfers the one-step Lipschitz estimate to rectangular
matrices. The eigenvalue bound follows by splitting a unit eigenvector in two. -/

@[expose] public section
noncomputable section
namespace Compass.NS
open Matrix
open scoped Matrix.Norms.Frobenius

variable {R C : Type*} [Fintype R] [Fintype C]

def dilation (X : Matrix R C ℝ) : Matrix (R ⊕ C) (R ⊕ C) ℝ := fromBlocks 0 X Xᵀ 0

omit [Fintype R] [Fintype C] in
theorem symmetric_dilation (X : Matrix R C ℝ) : (dilation X).IsHermitian := by
  simp [IsHermitian, dilation, fromBlocks_transpose, conjTranspose_eq_transpose_of_trivial]

omit [Fintype R] [Fintype C] in
theorem dilation_sub (X Y : Matrix R C ℝ) : dilation X - dilation Y = dilation (X - Y) := by
  simp [dilation, sub_eq_add_neg, fromBlocks_neg, fromBlocks_add]

theorem dilation_step (X : Matrix R C ℝ) : step (dilation X) = dilation (step X) := by
  have ht : (dilation X)ᵀ = dilation X := by
    rw [← conjTranspose_eq_transpose_of_trivial]
    exact symmetric_dilation X
  unfold step
  rw [ht]
  simp only [dilation, fromBlocks_multiply, fromBlocks_smul, fromBlocks_add, Matrix.zero_mul,
    Matrix.mul_zero, zero_add, add_zero, smul_zero, transpose_add, transpose_smul,
    transpose_mul, transpose_transpose, Matrix.add_mul, Matrix.smul_mul,
    Matrix.mul_assoc]

theorem dilation_sq (X : Matrix R C ℝ) : ‖dilation X‖ ^ 2 = 2 * ‖X‖ ^ 2 := by
  have h : ‖dilation X‖ ^ 2 = ‖X‖ ^ 2 + ‖Xᵀ‖ ^ 2 := by
    simp [frob_sq, dilation, Fintype.sum_sum_type]
    exact Finset.sum_comm
  rw [h, frobenius_norm_transpose, two_mul]

def partL (v : EuclideanSpace ℝ (R ⊕ C)) : EuclideanSpace ℝ R :=
  WithLp.toLp 2 fun i => v (Sum.inl i)
def partR (v : EuclideanSpace ℝ (R ⊕ C)) : EuclideanSpace ℝ C :=
  WithLp.toLp 2 fun j => v (Sum.inr j)

theorem split_sq (v : EuclideanSpace ℝ (R ⊕ C)) :
    ‖v‖ ^ 2 = ‖partL v‖ ^ 2 + ‖partR v‖ ^ 2 := by
  simp [EuclideanSpace.real_norm_sq_eq, partL, partR, Fintype.sum_sum_type]

variable [DecidableEq R] [DecidableEq C]

theorem dilation_action (X : Matrix R C ℝ) (v : EuclideanSpace ℝ (R ⊕ C)) :
    ‖toEuclideanLin (dilation X) v‖ ^ 2 =
      ‖toEuclideanLin X (partR v)‖ ^ 2 + ‖toEuclideanLin Xᵀ (partL v)‖ ^ 2 := by
  rw [split_sq]
  have hd : toEuclideanLin (dilation X) v =
      WithLp.toLp 2 (dilation X *ᵥ v) := rfl
  rw [hd, dilation, fromBlocks_mulVec, zero_mulVec, zero_mulVec, zero_add, add_zero]
  rfl

theorem dilation_eigenvalue (X : Matrix R C ℝ) (i : R ⊕ C) :
    |(symmetric_dilation X).eigenvalues i| ≤ op X := by
  let h := symmetric_dilation X
  let v := h.eigenvectorBasis i
  have hn : ‖v‖ = 1 := h.eigenvectorBasis.norm_eq_one i
  have hv : toEuclideanLin (dilation X) v = h.eigenvalues i • v := by
    change WithLp.toLp 2 (dilation X *ᵥ v) = _
    rw [show dilation X *ᵥ v = h.eigenvalues i • v.ofLp from h.mulVec_eigenvectorBasis i]
    rfl
  have h1 := pow_le_pow_left₀ (norm_nonneg _) (op_mulVec X (partR v)) 2
  have h2 := pow_le_pow_left₀ (norm_nonneg _) (op_mulVec Xᵀ (partL v)) 2
  rw [op_transpose] at h2
  have hb := add_le_add h1 h2
  rw [← dilation_action, hv, norm_smul, Real.norm_eq_abs, hn, mul_one, mul_pow, mul_pow,
    ← mul_add, add_comm (‖partR v‖ ^ 2), ← split_sq, hn, one_pow, mul_one] at hb
  exact (sq_le_sq₀ (abs_nonneg _) (op_nonneg _)).mp hb

/-- One step is 4.25-Lipschitz in Frobenius norm on the operator norm ball. -/
theorem step_bound {X Y : Matrix R C ℝ} (hx : op X ≤ 1.21) (hy : op Y ≤ 1.21) :
    ‖step X - step Y‖ ≤ 4.25 * ‖X - Y‖ := by
  have h := symmetric_step_bound (symmetric_dilation X) (symmetric_dilation Y)
    (fun i => (dilation_eigenvalue X i).trans hx) (fun i => (dilation_eigenvalue Y i).trans hy)
  rw [dilation_step, dilation_step, dilation_sub, dilation_sub] at h
  have h2 := pow_le_pow_left₀ (norm_nonneg _) h 2
  rw [dilation_sq, mul_pow, dilation_sq, ← mul_assoc, mul_comm _ (2 : ℝ), mul_assoc,
    ← mul_pow] at h2
  exact (sq_le_sq₀ (norm_nonneg _) (by positivity)).mp
    (le_of_mul_le_mul_left h2 (by norm_num))

end Compass.NS
