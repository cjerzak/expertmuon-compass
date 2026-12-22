module

public import Compass.Polynomial
public import Mathlib.Analysis.Calculus.Deriv.Comp

/-! A sharper bound for the composition. The derivative of a single step
can exceed p'(0). Such an input can occur in an orbit from [-1,1] only
immediately after a step with small derivative. A two-valued weight pays
for the next step, so the estimate telescopes for any number of iterations. -/

@[expose] public section
noncomputable section
namespace Compass.NS
open Filter Topology

set_option maxHeartbeats 800000 in
theorem outer_left {x : ℝ} (ha : 0 ≤ x) (hb : x ≤ 0.4) : p x ≤ 1.17 := by
  let t := x / 0.4
  have ht : 0 ≤ t := by unfold t; positivity
  have hu : 0 ≤ 1 - t := sub_nonneg.mpr ((div_le_one (by norm_num : (0 : ℝ) < 0.4)).mpr hb)
  have h : 1.17 - p x =
      1.17 * (1 - t) ^ 5 + 4.4722 * t * (1 - t) ^ 4 + 6.1888 * t ^ 2 * (1 - t) ^ 3 +
      3.7388 * t ^ 3 * (1 - t) ^ 2 + 0.95 * t ^ 4 * (1 - t) + 0.07699744 * t ^ 5 := by
    unfold p t
    norm_num
    ring
  apply sub_nonneg.mp
  rw [h]
  positivity

set_option maxHeartbeats 800000 in
theorem outer_right {x : ℝ} (ha : 0.75 ≤ x) (hb : x ≤ 1.21) : p x ≤ 1.17 := by
  let t := (x - 0.75) / 0.46
  have ht : 0 ≤ t := div_nonneg (sub_nonneg.mpr ha) (by norm_num)
  have hu : 0 ≤ 1 - t := by
    apply sub_nonneg.mpr
    apply (div_le_one (by norm_num : (0 : ℝ) < 0.46)).mpr
    norm_num at hb ⊢
    linarith
  have h : 1.17 - p x =
      0.11899365234375 * (1 - t) ^ 5 + 1.23869962890625 * t * (1 - t) ^ 4 +
      4.2247448359375 * t ^ 2 * (1 - t) ^ 3 + 5.7844759353125 * t ^ 3 * (1 - t) ^ 2 +
      2.91344942181875 * t ^ 4 * (1 - t) + 0.19217096730685 * t ^ 5 := by
    unfold p t
    norm_num
    ring
  apply sub_nonneg.mp
  rw [h]
  positivity

theorem p_abs_eq (x : ℝ) : |p x| = p |x| := by
  rcases le_total 0 x with h | h
  · rw [abs_of_nonneg h, abs_of_nonneg (p_nonneg h)]
  · rw [abs_of_nonpos h, ← abs_neg, ← p_neg, abs_of_nonneg (p_nonneg (neg_nonneg.mpr h))]

theorem inner_slope {x : ℝ} (h : |x| ≤ 1.17) : |slope x| ≤ 3.4445 := by
  have hy := sq_le_sq.mpr (h.trans (le_abs_self _))
  have hz := mul_nonneg (sq_nonneg x) (sub_nonneg.mpr hy)
  unfold slope
  norm_num at hy hz ⊢
  apply abs_le.mpr
  constructor
  · nlinarith [sq_nonneg (4063 * x ^ 2 - 2865)]
  · nlinarith

theorem preimage_slope {x : ℝ} (h : |x| ≤ 1.21) (hp : 1.17 < |p x|) :
    |slope x| ≤ 2 := by
  rw [p_abs_eq] at hp
  have ha : 0.4 ≤ |x| := le_of_not_ge fun h' => hp.not_ge (outer_left (abs_nonneg _) h')
  have hb : |x| ≤ 0.75 := le_of_not_ge fun h' => hp.not_ge (outer_right h' h)
  have hy := sq_le_sq.mpr (hb.trans (le_abs_self _))
  have hx := pow_le_pow_left₀ (by norm_num) ha 2
  rw [sq_abs] at hx
  have hz := mul_nonneg (sub_nonneg.mpr hx) (sub_nonneg.mpr hy)
  unfold slope
  norm_num at hy hx hz ⊢
  apply abs_le.mpr
  constructor
  · nlinarith [sq_nonneg (4063 * x ^ 2 - 2865)]
  · nlinarith

def reserve (x : ℝ) : ℝ := if |x| ≤ 1.17 then 1 else 1.25

theorem reserve_ge (x : ℝ) : 1 ≤ reserve x := by unfold reserve; split <;> norm_num

theorem slope_reserve {x : ℝ} (hx : |x| ≤ 1.21) :
    |slope x| * reserve (p x) ≤ 3.4445 * reserve x := by
  rcases le_or_gt |p x| 1.17 with hp | hp
  · rw [show reserve (p x) = 1 from ite_eq_left hp, mul_one]
    rcases le_or_gt |x| 1.17 with hx' | hx'
    · rw [show reserve x = 1 from ite_eq_left hx', mul_one]
      exact inner_slope hx'
    · rw [show reserve x = 1.25 from ite_eq_right hx'.not_ge]
      exact (slope_bound hx).trans (by norm_num)
  · rw [show reserve (p x) = 1.25 from ite_eq_right hp.not_ge]
    exact (mul_le_mul_of_nonneg_right (preimage_slope hx hp) (by norm_num : (0 : ℝ) ≤ 1.25)).trans
      ((show (2 : ℝ) * 1.25 ≤ 3.4445 * 1 by norm_num).trans
        (mul_le_mul_of_nonneg_left (reserve_ge x) (by norm_num)))

def tangent : ℕ → ℝ → ℝ
  | 0, _ => 1
  | k + 1, x => tangent k (p x) * slope x

theorem tangent_deriv (k : ℕ) (x : ℝ) : HasDerivAt p^[k] (tangent k x) x := by
  induction k generalizing x with
  | zero => exact hasDerivAt_id' x
  | succ k ih => exact (ih (p x)).comp x (hasDeriv_p x)

theorem tangent_zero (k : ℕ) : tangent k 0 = 3.4445 ^ k := by
  induction k with
  | zero => simp [tangent]
  | succ k ih => simp [tangent, ih, slope, pow_succ]

theorem tangent_bound (k : ℕ) {x : ℝ} (hx : |x| ≤ 1.21) :
    |tangent k x| ≤ 3.4445 ^ k * reserve x := by
  induction k generalizing x with
  | zero => simpa [tangent] using reserve_ge x
  | succ k ih =>
    rw [tangent, abs_mul, pow_succ, mul_assoc]
    refine (mul_le_mul_of_nonneg_right (ih (p_abs hx)) (abs_nonneg _)).trans ?_
    rw [mul_assoc, mul_comm (reserve _)]
    exact mul_le_mul_of_nonneg_left (slope_reserve hx) (by positivity)

/-- The optimal Lipschitz constant on the initial interval. -/
theorem iterate_lipschitz (k : ℕ) {x y : ℝ} (hx : |x| ≤ 1) (hy : |y| ≤ 1) :
    |p^[k] x - p^[k] y| ≤ 3.4445 ^ k * |x - y| := by
  have h (t : ℝ) (ht : t ∈ Set.Icc (-1 : ℝ) 1) : ‖tangent k t‖ ≤ 3.4445 ^ k := by
    have hu := abs_le.mpr ht
    have hh := tangent_bound k (hu.trans (by norm_num))
    rw [reserve, ite_eq_left (hu.trans (by norm_num)), mul_one] at hh
    rwa [Real.norm_eq_abs]
  rw [← Real.norm_eq_abs, ← Real.norm_eq_abs]
  exact Convex.norm_image_sub_le_of_norm_hasDerivWithin_le
    (fun t _ => (tangent_deriv k t).hasDerivWithinAt)
    h (convex_Icc _ _) (abs_le.mp hy) (abs_le.mp hx)

/-- A smaller bound fails even when one of the arguments is fixed at zero. -/
theorem iterate_optimal (k : ℕ) {L : ℝ} (hL : 0 ≤ L)
    (h : ∀ x : ℝ, |x| ≤ 1 → |p^[k] x| ≤ L * |x|) : 3.4445 ^ k ≤ L := by
  have ht : ∀ᶠ x : ℝ in 𝓝 0, ‖p^[k] x - p^[k] 0‖ ≤ L * ‖x - 0‖ := by
    filter_upwards [Icc_mem_nhds (by norm_num : (-1 : ℝ) < 0) zero_lt_one] with x hx
    simpa only [iterate_zero, sub_zero, Real.norm_eq_abs] using h x (abs_le.mpr hx)
  have hd := norm_deriv_le_of_lip' hL ht
  rwa [(tangent_deriv k 0).deriv, tangent_zero, Real.norm_of_nonneg (by positivity)] at hd

end Compass.NS
