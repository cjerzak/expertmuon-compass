module

public import Compass.Polynomial
public import SciLean.LinearAlgebra.Internal.Theory.SVD
public import Mathlib.Analysis.Matrix.Normed

/-! Rectangular Newton–Schulz. We use SciLean's supported-column SVD, and
deliberately drop the ordering requirement after the first step. The quintic
does not preserve the order of singular values. -/

@[expose] public section
noncomputable section
namespace Compass.NS
open Matrix
open scoped Matrix.Norms.Frobenius

section
variable {R C : Type*} [Fintype R] [Fintype C]

/-- One step in the order used by the JAX kernel, in real arithmetic. -/
def step (X : Matrix R C ℝ) : Matrix R C ℝ :=
  let G := X * Xᵀ
  (3.4445 : ℝ) • X +
    ((-4.7750 : ℝ) • G + (2.0315 : ℝ) • (G * G)) * X

theorem step_right (X : Matrix R C ℝ) :
    step X = (3.4445 : ℝ) • X + ((-4.7750 : ℝ) • (X * (Xᵀ * X)) +
      (2.0315 : ℝ) • (X * (Xᵀ * X) * (Xᵀ * X))) := by
  simp only [step, Matrix.add_mul, Matrix.smul_mul, Matrix.mul_assoc]

theorem step_transpose (X : Matrix R C ℝ) : step Xᵀ = (step X)ᵀ := by
  simp only [step, Matrix.add_mul, Matrix.smul_mul, transpose_add, transpose_smul,
    transpose_mul, transpose_transpose, Matrix.mul_assoc]

def normalize (ε : ℝ) (D : Matrix R C ℝ) := (‖D‖ + ε)⁻¹ • D

def run (k : ℕ) (ε : ℝ) (D : Matrix R C ℝ) := step^[k] (normalize ε D)

@[simp] theorem run_zero (ε : ℝ) (D : Matrix R C ℝ) : run 0 ε D = normalize ε D := rfl

theorem run_succ (k : ℕ) (ε : ℝ) (D : Matrix R C ℝ) :
    run (k + 1) ε D = step (run k ε D) :=
  Function.iterate_succ_apply' step k _

theorem run_transpose (k : ℕ) (ε : ℝ) (D : Matrix R C ℝ) :
    run k ε Dᵀ = (run k ε D)ᵀ := by
  induction k with
  | zero => simp only [run_zero, normalize, frobenius_norm_transpose, transpose_smul]
  | succ k ih => rw [run_succ, run_succ, ih, step_transpose]

end

abbrev Mat (m n : ℕ) := Matrix (Fin m) (Fin n) ℝ

variable {m n : ℕ}

/-- A factorization whose columns are paired with nonnegative values, in
any order, with zero padding allowed. -/
structure Frame (A U : Mat m n) (σ : Fin n → ℝ) (V : Mat n n) : Prop where
  eq : A = U * diagonal σ * Vᵀ
  orthogonal : V ∈ orthogonalGroup (Fin n) ℝ
  nonneg : ∀ i, 0 ≤ σ i
  orthonormal : ∀ i j, 0 < σ i → 0 < σ j → (Uᵀ * U) i j = (1 : Mat n n) i j

def singular (D : Mat m n) (i : Fin n) := (toEuclideanLin D).singularValues i

theorem exists_frame (D : Mat m n) : ∃ U V, Frame D U (singular D) V := by
  obtain ⟨U, V, h⟩ := SciLean.Theory.LinearAlgebra.SVD.exists_isSVD D
  exact ⟨U, V, h.eq, h.orthogonal, h.nonneg, h.orthonormal⟩

variable {A U : Mat m n} {σ : Fin n → ℝ} {V : Mat n n}

theorem Frame.gram (h : Frame A U σ V) :
    Aᵀ * A = V * diagonal (fun i => σ i ^ 2) * Vᵀ := by
  rw [h.eq]
  exact SciLean.Theory.LinearAlgebra.SVD.transpose_mul_self_of_orthonormal V h.nonneg h.orthonormal

theorem Frame.mul_gram (h : Frame A U σ V) (d : Fin n → ℝ) :
    U * diagonal d * Vᵀ * (Aᵀ * A) = U * diagonal (fun i => d i * σ i ^ 2) * Vᵀ := by
  have hv := (mem_orthogonalGroup_iff' _ _).mp h.orthogonal
  rw [h.gram, ← Matrix.mul_assoc, ← Matrix.mul_assoc, Matrix.mul_assoc _ Vᵀ V, hv,
    Matrix.mul_one, Matrix.mul_assoc U, diagonal_mul_diagonal]

theorem Frame.step_eq (h : Frame A U σ V) :
    step A = U * diagonal (fun i => p (σ i)) * Vᵀ := by
  have h1 : A * (Aᵀ * A) = U * diagonal (fun i => σ i * σ i ^ 2) * Vᵀ := by
    nth_rw 1 [h.eq]
    exact h.mul_gram σ
  rw [step_right, h1, h.mul_gram, h.eq]
  have scale (a : ℝ) (d : Fin n → ℝ) :
      a • (U * diagonal d * Vᵀ) = U * diagonal (a • d) * Vᵀ := by
    rw [diagonal_smul, Matrix.mul_smul, Matrix.smul_mul]
  simp only [scale, ← Matrix.add_mul, ← Matrix.mul_add, diagonal_add]
  congr 3
  funext i
  simp only [Pi.smul_apply, smul_eq_mul, p]
  ring

theorem Frame.step_frame (h : Frame A U σ V) : Frame (step A) U (fun i => p (σ i)) V := by
  have hs (i) (hi : 0 < p (σ i)) : 0 < σ i := by
    rcases (h.nonneg i).eq_or_lt with he | he
    · rw [← he, p_zero] at hi
      exact (lt_irrefl _ hi).elim
    exact he
  exact ⟨h.step_eq, h.orthogonal, fun i => p_nonneg (h.nonneg i),
    fun i j hi hj => h.orthonormal i j (hs i hi) (hs j hj)⟩

theorem Frame.normalize_frame (h : Frame A U σ V) {ε : ℝ} (he : 0 < ε) :
    Frame (normalize ε A) U (fun i => σ i / (‖A‖ + ε)) V := by
  have hd : 0 < ‖A‖ + ε := by positivity
  refine ⟨?_, h.orthogonal, fun i => div_nonneg (h.nonneg i) hd.le,
    fun i j hi hj => h.orthonormal i j ((div_pos_iff_of_pos_right hd).mp hi)
      ((div_pos_iff_of_pos_right hd).mp hj)⟩
  rw [normalize, h.eq, ← Matrix.smul_mul, ← Matrix.mul_smul, ← diagonal_smul]
  congr 3
  funext i
  exact inv_mul_eq_div _ _

def transformed (k : ℕ) (ε : ℝ) (D : Mat m n) (d : Fin n → ℝ) (i : Fin n) : ℝ :=
  p^[k] (d i / (‖D‖ + ε))

theorem Frame.run_frame (h : Frame A U σ V) (k : ℕ) {ε : ℝ} (he : 0 < ε) :
    Frame (run k ε A) U (transformed k ε A σ) V := by
  induction k with
  | zero => exact h.normalize_frame he
  | succ k ih =>
    rw [run_succ]
    unfold transformed
    simpa only [transformed, Function.iterate_succ_apply'] using ih.step_frame

/-- The spectral identity holds for any SciLean SVD, with no assumptions
on rank, distinct singular values or aspect ratio. -/
theorem spectral (h : SciLean.LinearAlgebra.IsSVD A U σ V) (k : ℕ) {ε : ℝ} (he : 0 < ε) :
    run k ε A = U * diagonal (transformed k ε A σ) * Vᵀ :=
  (Frame.run_frame ⟨h.eq, h.orthogonal, h.nonneg, h.orthonormal⟩ k he).eq

end Compass.NS
