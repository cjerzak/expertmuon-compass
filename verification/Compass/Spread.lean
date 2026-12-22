module

public import Compass.Spectrum
public import Compass.Enclosure
public import Mathlib.Tactic.FinCases

/-! Two counterexamples about singular-value spacing and order. Each
input has Frobenius norm one. All constants are exact and the enclosures
use the proved derivative bound. -/

@[expose] public section
noncomputable section
namespace Compass.NS.Example
open Matrix
open scoped Matrix.Norms.Frobenius

def a : Fin 2 → ℝ := ![0.8, 0.6]

def input : Mat 2 2 := diagonal a

theorem norm_input : ‖input‖ = 1 := by
  rw [← sq_eq_sq₀ (norm_nonneg _) zero_le_one, frob_sq]
  norm_num [input, a, Fin.sum_univ_two, diagonal_apply]

def b : Fin 2 → ℝ := transformed 5 0.0000001 input a

private theorem first : |b 0 - 1.11920380123| ≤ 0.000001 := by
  have h0 : Near (0.8 / (1 + 0.0000001)) 0.79999992000 0.00000000001 := by
    norm_num [Near, abs_le]
  have h1 := advance h0 0.97648204504 0.0000000001 (by norm_num) (by norm_num [p, abs_le])
  have h2 := advance h1 0.72111746963 0.000000001 (by norm_num) (by norm_num [p, abs_le])
  have h3 := advance h2 1.08945698954 0.00000001 (by norm_num) (by norm_num [p, abs_le])
  have h4 := advance h3 0.69604486413 0.0000001 (by norm_num) (by norm_num [p, abs_le])
  have h5 := advance h4 1.11920380123 0.000001 (by norm_num) (by norm_num [p, abs_le])
  rw [b, transformed, norm_input]
  exact h5.2

private theorem second : |b 1 - 0.72287597367| ≤ 0.000001 := by
  have h0 : Near (0.6 / (1 + 0.0000001)) 0.59999994000 0.00000000001 := by
    norm_num [Near, abs_le]
  have h1 := advance h0 1.19326946377 0.0000000001 (by norm_num) (by norm_num [p, abs_le])
  have h2 := advance h1 0.91191779315 0.000000001 (by norm_num) (by norm_num [p, abs_le])
  have h3 := advance h2 0.80113756929 0.00000001 (by norm_num) (by norm_num [p, abs_le])
  have h4 := advance h3 0.97470255493 0.0000001 (by norm_num) (by norm_num [p, abs_le])
  have h5 := advance h4 0.72287597367 0.000001 (by norm_num) (by norm_num [p, abs_le])
  rw [b, transformed, norm_input]
  exact h5.2

private theorem ordered {d : Fin 2 → ℝ} (h : d 1 ≤ d 0) : Antitone d := by
  intro i j hij
  fin_cases i <;> fin_cases j
  · exact le_rfl
  · exact h
  · exact (by decide : ¬ (1 : Fin 2) ≤ 0) hij |>.elim
  · exact le_rfl

private theorem input_svd : SciLean.LinearAlgebra.IsSVD input 1 a 1 := by
  constructor
  · simp [input]
  · exact Submonoid.one_mem _
  · intro i
    fin_cases i <;> norm_num [a]
  · apply ordered
    norm_num [a]
  · intros
    simp

private theorem output_svd : SciLean.LinearAlgebra.IsSVD (run 5 0.0000001 input) 1 b 1 := by
  have h : Frame input 1 a 1 :=
    ⟨input_svd.eq, input_svd.orthogonal, input_svd.nonneg, input_svd.orthonormal⟩
  have ho := h.run_frame 5 (by norm_num : (0 : ℝ) < 0.0000001)
  refine ⟨ho.eq, ho.orthogonal, ho.nonneg, ordered ?_, ho.orthonormal⟩
  have h0 := abs_le.mp first
  have h1 := abs_le.mp second
  norm_num at h0 h1
  linarith

/-- Both the absolute gap and the ratio of the largest to smallest
singular value increase for the exact 2×2 example. -/
theorem spread_increases :
    let x := singular input
    let y := singular (run 5 0.0000001 input)
    ‖input‖ = 1 ∧ x 0 - x 1 = 0.2 ∧ 0.396 < y 0 - y 1 ∧
    0 < y 1 ∧ x 0 / x 1 < y 0 / y 1 := by
  have hx : singular input = a := funext fun i =>
    (SciLean.Theory.LinearAlgebra.SVD.sigma_eq_singularValues input_svd i).symm
  have hy : singular (run 5 0.0000001 input) = b := funext fun i =>
    (SciLean.Theory.LinearAlgebra.SVD.sigma_eq_singularValues output_svd i).symm
  dsimp only
  rw [hx, hy]
  have h0 := abs_le.mp first
  have h1 := abs_le.mp second
  norm_num at h0 h1
  have hp : 0 < b 1 := by linarith
  refine ⟨norm_input, by norm_num [a], ?_, hp, ?_⟩
  · norm_num
    linarith
  · rw [lt_div_iff₀ hp]
    norm_num [a]
    linarith

/-- The association of each output to an input singular vector matters.
The smaller value of a unit-norm 5–12–13 pair becomes the larger one. -/
theorem order_reverses :
    let d : Fin 2 → ℝ := ![12/13, 5/13]
    let X := diagonal d
    ‖X‖ = 1 ∧ d 1 < d 0 ∧ ∃ z : Fin 2 → ℝ,
      run 5 0.0000001 X = diagonal z ∧ 0 < z 0 ∧ z 0 < 0.72 ∧ 1.05 < z 1 := by
  intro d X
  have hn : ‖X‖ = 1 := by
    rw [← sq_eq_sq₀ (norm_nonneg _) zero_le_one, frob_sq]
    norm_num [X, d, Fin.sum_univ_two, diagonal_apply]
  have hs : SciLean.LinearAlgebra.IsSVD X 1 d 1 := by
    constructor
    · simp [X]
    · exact Submonoid.one_mem _
    · intro i
      fin_cases i <;> norm_num [d]
    · apply ordered
      norm_num [d]
    · intros
      simp
  let z := transformed 5 0.0000001 X d
  have hx : |z 0 - 0.71978868048| ≤ 0.000001 := by
    have h0 : Near (12 / 13 / (1 + 0.0000001)) 0.92307683077 0.00000000001 := by
      norm_num [Near, abs_le]
    have h1 := advance h0 0.78533618875 0.0000000001 (by norm_num) (by norm_num [p, abs_le])
    have h2 := advance h1 0.99914806213 0.000000001 (by norm_num) (by norm_num [p, abs_le])
    have h3 := advance h2 0.70162028901 0.00000001 (by norm_num) (by norm_num [p, abs_le])
    have h4 := advance h3 1.11291065320 0.0000001 (by norm_num) (by norm_num [p, abs_le])
    have h5 := advance h4 0.71978868048 0.000001 (by norm_num) (by norm_num [p, abs_le])
    unfold z
    rw [transformed, hn]
    exact h5.2
  have hy : |z 1 - 1.05584682845| ≤ 0.000001 := by
    have h0 : Near (5 / 13 / (1 + 0.0000001)) 0.38461534615 0.00000000001 := by
      norm_num [Near, abs_le]
    have h1 := advance h0 1.07022853353 0.0000000001 (by norm_num) (by norm_num [p, abs_le])
    have h2 := advance h1 0.68540088020 0.000000001 (by norm_num) (by norm_num [p, abs_le])
    have h3 := advance h2 1.13067497613 0.00000001 (by norm_num) (by norm_num [p, abs_le])
    have h4 := advance h3 0.74652208623 0.0000001 (by norm_num) (by norm_num [p, abs_le])
    have h5 := advance h4 1.05584682845 0.000001 (by norm_num) (by norm_num [p, abs_le])
    unfold z
    rw [transformed, hn]
    exact h5.2
  refine ⟨hn, by norm_num [d], z, ?_, ?_⟩
  · simpa only [transpose_one, Matrix.one_mul, Matrix.mul_one] using
      spectral hs 5 (by norm_num : (0 : ℝ) < 0.0000001)
  · norm_num [abs_le] at hx hy ⊢
    exact ⟨by linarith, by linarith, by linarith⟩

end Compass.NS.Example
