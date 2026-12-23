module

public import Compass.Factors
public import Mathlib.Analysis.Calculus.Deriv.Pow
public import Mathlib.Analysis.Calculus.MeanValue

/-! Exact scalar certificates for the quintic in the Newton–Schulz loop.
All terminating decimals below denote rationals in ℝ. -/

@[expose] public section
noncomputable section
namespace Compass.NS

def p (x : ℝ) : ℝ := 3.4445 * x - 4.7750 * x ^ 3 + 2.0315 * x ^ 5

def slope (x : ℝ) : ℝ := 10.1575 * (x ^ 2) ^ 2 - 14.325 * x ^ 2 + 3.4445

@[simp] theorem p_zero : p 0 = 0 := by simp [p]

theorem p_neg (x : ℝ) : p (-x) = -p x := by unfold p; ring

theorem p_pos {x : ℝ} (hx : 0 < x) : 0 < p x := by
  have h : 0 < 2.0315 * (x ^ 2) ^ 2 - 4.775 * x ^ 2 + 3.4445 := by
    norm_num
    nlinarith [sq_nonneg (4063 * x ^ 2 - 4775)]
  apply (mul_pos hx h).trans_eq
  unfold p
  norm_num
  ring

theorem p_nonneg {x : ℝ} (hx : 0 ≤ x) : 0 ≤ p x := by
  rcases hx.eq_or_lt with h | h
  · rw [← h, p_zero]
  exact (p_pos h).le

set_option maxHeartbeats 800000 in
/-- Two Bernstein expansions of the slack. The coefficients include the
binomial factors. Ring normalization checks the identities independently. -/
theorem p_margin {x : ℝ} (hx : x ∈ Set.Icc (0 : ℝ) 1.21) : p x ≤ 1.208 := by
  apply sub_nonneg.mp
  rcases hx with ⟨ha, hb⟩
  rcases le_total x 0.55 with h | h
  · let t := x / 0.55
    have ht : 0 ≤ t := by unfold t; positivity
    have hu : 0 ≤ 1 - t := sub_nonneg.mpr ((div_le_one (by norm_num : (0 : ℝ) < 0.55)).mpr h)
    have he : 1.208 - p x =
        1.208 * (1 - t) ^ 5 + 4.145525 * t * (1 - t) ^ 4 +
        4.5021 * t ^ 2 * (1 - t) ^ 3 + 1.507590625 * t ^ 3 * (1 - t) ^ 2 +
        0.05098125 * t ^ 4 * (1 - t) + 0.00572340421875 * t ^ 5 := by
      unfold t p
      norm_num
      ring
    rw [he]
    positivity
  · let t := (x - 0.55) / 0.66
    have ht : 0 ≤ t := div_nonneg (sub_nonneg.mpr h) (by norm_num)
    have hu : 0 ≤ 1 - t := by
      apply sub_nonneg.mpr
      apply (div_le_one (by norm_num : (0 : ℝ) < 0.66)).mpr
      norm_num at hb ⊢
      linarith
    have he : 1.208 - p x =
        0.00572340421875 * (1 - t) ^ 5 + 0.00177994640625 * t * (1 - t) ^ 4 +
        1.9095812641875 * t ^ 2 * (1 - t) ^ 3 + 5.3813459812125 * t ^ 3 * (1 - t) ^ 2 +
        3.95240358933375 * t ^ 4 * (1 - t) + 0.23017096730685 * t ^ 5 := by
      unfold t p
      norm_num
      ring
    rw [he]
    positivity

theorem p_le {x : ℝ} (hx : x ∈ Set.Icc (0 : ℝ) 1.21) : p x ≤ 1.21 :=
  (p_margin hx).trans (by norm_num)

theorem p_range {x : ℝ} (hx : x ∈ Set.Icc (0 : ℝ) 1.21) :
    p x ∈ Set.Icc (0 : ℝ) 1.21 := ⟨p_nonneg hx.1, p_le hx⟩

theorem p_abs {x : ℝ} (hx : |x| ≤ 1.21) : |p x| ≤ 1.21 := by
  rcases le_total 0 x with h | h
  · rw [abs_of_nonneg (p_nonneg h)]
    exact p_le ⟨h, (le_abs_self _).trans hx⟩
  · have hn := neg_nonneg.mpr h
    rw [← abs_neg, ← p_neg, abs_of_nonneg (p_nonneg hn)]
    exact p_le ⟨hn, (neg_le_abs _).trans hx⟩

theorem hasDeriv_p (x : ℝ) : HasDerivAt p (slope x) x := by
  have hd := hasDerivAt_id' x
  convert ((hd.const_mul (3.4445 : ℝ)).sub
    ((hd.pow 3).const_mul (4.7750 : ℝ))).add ((hd.pow 5).const_mul (2.0315 : ℝ)) using 1
  · rfl
  unfold slope
  norm_num
  ring

theorem slope_bound {x : ℝ} (hx : |x| ≤ 1.21) : |slope x| ≤ 4.25 := by
  have hy := sq_le_sq.mpr (hx.trans (le_abs_self _))
  have hz := mul_nonneg (sq_nonneg x) (sub_nonneg.mpr hy)
  unfold slope
  norm_num at hy hz ⊢
  apply abs_le.mpr
  constructor
  · nlinarith [sq_nonneg (4063 * x ^ 2 - 2865)]
  · nlinarith

theorem p_lipschitz {x y : ℝ} (hx : |x| ≤ 1.21) (hy : |y| ≤ 1.21) :
    |p x - p y| ≤ 4.25 * |x - y| := by
  rw [← Real.norm_eq_abs, ← Real.norm_eq_abs]
  exact Convex.norm_image_sub_le_of_norm_hasDerivWithin_le
    (fun t _ => (hasDeriv_p t).hasDerivWithinAt)
    (fun t ht => by rw [Real.norm_eq_abs]; exact slope_bound (abs_le.mpr ht))
    (convex_Icc _ _) (abs_le.mp hy) (abs_le.mp hx)

theorem iterate_range (k : ℕ) {x : ℝ} (hx : x ∈ Set.Icc (0 : ℝ) 1.21) :
    p^[k] x ∈ Set.Icc (0 : ℝ) 1.21 := by
  induction k with
  | zero => exact hx
  | succ k ih => rw [Function.iterate_succ_apply']; exact p_range ih

theorem iterate_pos (k : ℕ) {x : ℝ} (hx : 0 < x) : 0 < p^[k] x := by
  induction k with
  | zero => exact hx
  | succ k ih => rw [Function.iterate_succ_apply']; exact p_pos ih

@[simp] theorem iterate_zero (k : ℕ) : p^[k] 0 = 0 := Function.iterate_fixed p_zero k

end Compass.NS
