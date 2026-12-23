module

public import Compass.Rows
public import Mathlib.Analysis.CStarAlgebra.Matrix

/-! Only the explicitly named norm 'op' is the operator norm.
The unqualified norm on matrices in the Newton–Schulz proofs is Frobenius. -/

@[expose] public section
noncomputable section
namespace Compass
open Matrix

variable {R C : Type*} [Fintype R] [Fintype C]

section Operator
open scoped Matrix.Norms.L2Operator
variable [DecidableEq C]

def op (A : Matrix R C ℝ) : ℝ := ‖A‖

theorem op_nonneg (A : Matrix R C ℝ) : 0 ≤ op A := norm_nonneg _

theorem op_transpose [DecidableEq R] (A : Matrix R C ℝ) : op Aᵀ = op A := by
  rw [op, op, ← conjTranspose_eq_transpose_of_trivial, l2_opNorm_conjTranspose]

theorem op_gram (A : Matrix R C ℝ) : op (Aᵀ * A) = op A ^ 2 := by
  rw [op, op, ← conjTranspose_eq_transpose_of_trivial, l2_opNorm_conjTranspose_mul_self, sq]

theorem op_mulVec (A : Matrix R C ℝ) (x : EuclideanSpace ℝ C) :
    ‖toEuclideanLin A x‖ ≤ op A * ‖x‖ := A.l2_opNorm_mulVec x

theorem op_conjugate {Q : Matrix C C ℝ} (hQ : Q ∈ orthogonalGroup C ℝ)
    (B : Matrix C C ℝ) : op (Q * B * Qᵀ) = op B := by
  have ht : Qᵀ ∈ orthogonalGroup C ℝ := by
    rw [mem_orthogonalGroup_iff, transpose_transpose]
    exact (mem_orthogonalGroup_iff' _ _).mp hQ
  unfold op
  rw [CStarRing.norm_mul_mem_unitary _ ht, CStarRing.norm_mem_unitary_mul _ hQ]

theorem op_diagonal (d : C → ℝ) : op (diagonal d) = ‖d‖ :=
  l2_opNorm_diagonal d

end Operator

open scoped Matrix.Norms.Frobenius

/-- A reshape that retains every entry and the Frobenius norm. -/
def block (X : Matrix R C ℝ) : Block R C := WithLp.toLp 2 fun p => X p.1 p.2

omit [Fintype R] [Fintype C] in
@[simp] theorem block_apply (X : Matrix R C ℝ) (i : R) (j : C) :
    block X (i, j) = X i j := rfl

omit [Fintype R] [Fintype C] in
@[simp] theorem block_sub (X Y : Matrix R C ℝ) : block (X - Y) = block X - block Y := rfl

omit [Fintype R] [Fintype C] in
@[simp] theorem block_add (X Y : Matrix R C ℝ) : block (X + Y) = block X + block Y := rfl

omit [Fintype R] [Fintype C] in
@[simp] theorem block_smul (a : ℝ) (X : Matrix R C ℝ) : block (a • X) = a • block X := rfl

theorem frob_sq (X : Matrix R C ℝ) : ‖X‖ ^ 2 = ∑ i, ∑ j, (X i j) ^ 2 := by
  rw [frobenius_norm_def, ← Real.sqrt_eq_rpow, Real.sq_sqrt]
  · simp [Real.norm_eq_abs]
  · exact Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => by positivity

@[simp] theorem norm_block (X : Matrix R C ℝ) : ‖block X‖ = ‖X‖ := by
  rw [← sq_eq_sq₀ (norm_nonneg _) (norm_nonneg _), frob_sq, energy]
  simp [EuclideanSpace.real_norm_sq_eq]

theorem trace_frob (X : Matrix R C ℝ) : ‖X‖ ^ 2 = (Xᵀ * X).trace := by
  rw [trace_mul_comm, ← conjTranspose_eq_transpose_of_trivial]
  exact frobenius_norm_sq_eq_trace X

theorem frob_left [DecidableEq R] {Q : Matrix R R ℝ} (hQ : Qᵀ * Q = 1)
    (X : Matrix R C ℝ) : ‖Q * X‖ = ‖X‖ := by
  rw [← sq_eq_sq₀ (norm_nonneg _) (norm_nonneg _), trace_frob, trace_frob, transpose_mul,
    Matrix.mul_assoc, ← Matrix.mul_assoc Qᵀ Q, hQ, Matrix.one_mul]

theorem frob_right [DecidableEq C] {Q : Matrix C C ℝ} (hQ : Q * Qᵀ = 1)
    (X : Matrix R C ℝ) : ‖X * Q‖ = ‖X‖ := by
  have h : Qᵀᵀ * Qᵀ = 1 := by rw [transpose_transpose, hQ]
  rw [← frobenius_norm_transpose, transpose_mul, frob_left h, frobenius_norm_transpose]

theorem frob_bound {X Y : Matrix R C ℝ} {L : ℝ} (hL : 0 ≤ L)
    (h : ∀ i j, |X i j| ≤ L * |Y i j|) : ‖X‖ ≤ L * ‖Y‖ := by
  rw [← sq_le_sq₀ (norm_nonneg _) (mul_nonneg hL (norm_nonneg _)), mul_pow,
    frob_sq, frob_sq, Finset.mul_sum]
  apply Finset.sum_le_sum
  intro i _
  rw [Finset.mul_sum]
  apply Finset.sum_le_sum
  intro j _
  rw [← mul_pow, sq_le_sq, abs_mul, abs_of_nonneg hL]
  exact h i j

end Compass
