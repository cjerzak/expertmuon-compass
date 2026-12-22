module

public import Compass.Iteration
public import Compass.Norms
public import Mathlib.Analysis.Matrix.Spectrum

/-! Transfer a scalar estimate to real symmetric matrices in Frobenius norm.
Using two different bases on the left and right avoids differentiating
eigenvectors, including at repeated eigenvalues. -/

@[expose] public section
noncomputable section
namespace Compass.NS
open Matrix
open scoped Matrix.Norms.Frobenius
variable {I : Type*} [Fintype I] [DecidableEq I]

def rotated (Q : Matrix I I ℝ) (d : I → ℝ) := Q * diagonal d * Qᵀ

theorem rotated_mul {Q : Matrix I I ℝ} (hq : Q ∈ orthogonalGroup I ℝ) (a b : I → ℝ) :
    rotated Q a * rotated Q b = rotated Q (fun i => a i * b i) := by
  have ht := (mem_orthogonalGroup_iff' _ _).mp hq
  unfold rotated
  rw [← Matrix.mul_assoc, ← Matrix.mul_assoc, Matrix.mul_assoc _ Qᵀ Q, ht,
    Matrix.mul_one, Matrix.mul_assoc Q, diagonal_mul_diagonal]

theorem rotated_add (Q : Matrix I I ℝ) (a b : I → ℝ) :
    rotated Q a + rotated Q b = rotated Q (fun i => a i + b i) := by
  rw [rotated, rotated, ← Matrix.add_mul, ← Matrix.mul_add, diagonal_add, rotated]

theorem rotated_smul (Q : Matrix I I ℝ) (r : ℝ) (a : I → ℝ) :
    r • rotated Q a = rotated Q (fun i => r * a i) := by
  rw [rotated, ← Matrix.smul_mul, ← Matrix.mul_smul, ← diagonal_smul]
  rfl

theorem rotated_step {Q : Matrix I I ℝ} (hq : Q ∈ orthogonalGroup I ℝ) (d : I → ℝ) :
    step (rotated Q d) = rotated Q (fun i => p (d i)) := by
  have ht : (rotated Q d)ᵀ = rotated Q d := by
    simp only [rotated, transpose_mul, transpose_transpose, diagonal_transpose, Matrix.mul_assoc]
  simp only [step, ht, rotated_mul hq, rotated_smul, rotated_add]
  congr 1
  funext i
  unfold p
  ring

theorem rotated_difference {Q P : Matrix I I ℝ}
    (hq : Q ∈ orthogonalGroup I ℝ) (hp : P ∈ orthogonalGroup I ℝ)
    (a b : I → ℝ) (i j : I) :
    (Qᵀ * (rotated Q a - rotated P b) * P) i j = (a i - b j) * (Qᵀ * P) i j := by
  have ht := (mem_orthogonalGroup_iff' _ _).mp hq
  have hu := (mem_orthogonalGroup_iff' _ _).mp hp
  unfold rotated
  rw [Matrix.mul_sub, Matrix.sub_mul, ← Matrix.mul_assoc Qᵀ, ← Matrix.mul_assoc Qᵀ Q,
    ht, Matrix.one_mul, Matrix.mul_assoc (diagonal a), Matrix.mul_assoc Qᵀ,
    Matrix.mul_assoc _ Pᵀ P, hu, Matrix.mul_one, ← Matrix.mul_assoc Qᵀ P,
    Matrix.sub_apply, diagonal_mul, mul_diagonal]
  ring

/-- Any scalar Lipschitz inequality on the two finite spectra suffices. -/
theorem rotated_bound {Q P : Matrix I I ℝ}
    (hq : Q ∈ orthogonalGroup I ℝ) (hp : P ∈ orthogonalGroup I ℝ)
    {a b a' b' : I → ℝ} {L : ℝ} (hL : 0 ≤ L)
    (h : ∀ i j, |a' i - b' j| ≤ L * |a i - b j|) :
    ‖rotated Q a' - rotated P b'‖ ≤ L * ‖rotated Q a - rotated P b‖ := by
  have ht : Qᵀᵀ * Qᵀ = 1 := by
    rw [transpose_transpose]
    exact (mem_orthogonalGroup_iff _ _).mp hq
  have hu := (mem_orthogonalGroup_iff _ _).mp hp
  have he (X : Matrix I I ℝ) : ‖X‖ = ‖Qᵀ * X * P‖ := by rw [frob_right hu, frob_left ht]
  rw [he, he (rotated Q a - rotated P b)]
  apply frob_bound hL
  intro i j
  rw [rotated_difference hq hp, rotated_difference hq hp, abs_mul, abs_mul, ← mul_assoc]
  exact mul_le_mul_of_nonneg_right (h i j) (abs_nonneg _)

theorem diagonalize {X : Matrix I I ℝ} (h : X.IsHermitian) :
    X = rotated h.eigenvectorUnitary h.eigenvalues := by
  simpa only [Unitary.conjStarAlgAut_apply, Matrix.star_eq_conjTranspose,
    conjTranspose_eq_transpose_of_trivial, Function.comp_def, RCLike.ofReal_real_eq_id, id_eq, rotated]
    using h.spectral_theorem

theorem symmetric_step_bound {X Y : Matrix I I ℝ}
    (hx : X.IsHermitian) (hy : Y.IsHermitian)
    (ha : ∀ i, |hx.eigenvalues i| ≤ 1.21) (hb : ∀ i, |hy.eigenvalues i| ≤ 1.21) :
    ‖step X - step Y‖ ≤ 4.25 * ‖X - Y‖ := by
  rw [diagonalize hx, diagonalize hy, rotated_step hx.eigenvectorUnitary.property,
    rotated_step hy.eigenvectorUnitary.property]
  exact rotated_bound hx.eigenvectorUnitary.property hy.eigenvectorUnitary.property
    (by norm_num) (fun i j => p_lipschitz (ha i) (hb j))

end Compass.NS
