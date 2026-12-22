module

public import Compass.Jax.Samples
public import Mathlib.Tactic.NormNum.RealSqrt

/-! Real enclosures of the public factor graph on the finite CPU test cases.
The targets here are generated from the input arrays, not measured outputs. -/

@[expose] public section
noncomputable section
namespace Compass.Jax.Samples

theorem near_sqrt {x c d : ℝ} (h : 0 ≤ c - d) (hp : 0 ≤ c + d)
    (ha : (c - d) ^ 2 ≤ x) (hb : x ≤ (c + d) ^ 2) :
    |Real.sqrt x - c| ≤ d := by
  have hlo := (sq_le_sq₀ h (Real.sqrt_nonneg x)).mp (ha.trans_eq
    (Real.sq_sqrt ((sq_nonneg _).trans ha)).symm)
  have hhi := (Real.sqrt_le_iff).mpr ⟨hp, hb⟩
  exact abs_le.mpr ⟨by linarith, by linarith⟩

theorem near_sqrt_div {x r c d : ℝ} (hr : 0 < r) (hx : 0 ≤ x)
    (h : 0 ≤ c - d) (hp : 0 ≤ c + d)
    (ha : (c - d) ^ 2 ≤ x / r ^ 2) (hb : x / r ^ 2 ≤ (c + d) ^ 2) :
    |Real.sqrt x / r - c| ≤ d := by
  rw [← Real.sqrt_sq hr.le, ← Real.sqrt_div hx]
  exact near_sqrt h hp ha hb

private theorem count :
    (Finset.univ.filter fun i : Fin 3 => ![true, true, false] i = true).card = 2 := by
  decide

set_option maxHeartbeats 800000 in
theorem gates_0 : |gates.1 0 - 0.000003999984| ≤ 0.0000000000001 := by
  norm_num [gates, factors, nominal, Fin.sum_univ_succ, abs_le, count]

set_option maxHeartbeats 800000 in
theorem gates_1 : |gates.1 1 - 1.999996| ≤ 0.000000001 := by
  norm_num [gates, factors, nominal, Fin.sum_univ_succ, abs_le, count]

theorem gates_2 : |gates.1 2 - 1| ≤ 0 := by
  norm_num [gates, factors]

set_option maxHeartbeats 800000 in
theorem gates_3 : |gates.2 0 - 0.6| ≤ 0.000000001 := by
  simp only [gates, factors, Matrix.of_apply]
  norm_num [nominal, Fin.sum_univ_succ]
  apply near_sqrt_div <;> norm_num

set_option maxHeartbeats 800000 in
theorem gates_4 : |gates.2 1 - 1| ≤ 0.000000001 := by
  simp only [gates, factors, Matrix.of_apply]
  norm_num [nominal, Fin.sum_univ_succ]
  apply near_sqrt_div <;> norm_num

theorem gates_5 : |gates.2 2 - 1| ≤ 0 := by
  norm_num [gates, factors]

theorem floor_0 : |floor.1 0 - 1| ≤ 0 := by
  norm_num [floor, factors, nominal, Fin.sum_univ_succ]

theorem floor_1 : |floor.2 0 - 0.0277555756| ≤ 0.0000000001 := by
  simp only [floor, factors, Matrix.of_apply]
  norm_num [nominal, Fin.sum_univ_succ]

theorem tiny_0 : |tiny.1 0 - 1| ≤ 0 := by
  norm_num [tiny, factors, nominal, Fin.sum_univ_succ]

theorem tiny_radius : tiny.2 0 = 1000000000000000 / (2 : ℝ) ^ 80 := by
  norm_num [tiny, factors, nominal, Fin.sum_univ_succ]

end Compass.Jax.Samples
