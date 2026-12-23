module

public import Compass.Factors

/-! Regularized alignment, shared by the vector and matrix scores. -/

@[expose] public section
noncomputable section
open scoped RealInnerProductSpace
namespace Compass

variable {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]

def cosine (ζ : ℝ) (x y : H) : ℝ := ⟪x, y⟫ / (‖x‖ * ‖y‖ + ζ)

def score (ζ ε : ℝ) (x y : H) : ℝ := max 0 (cosine ζ x y) + ε

theorem cosine_abs_lt_one {ζ : ℝ} (hζ : 0 < ζ) (x y : H) :
    |cosine ζ x y| < 1 := by
  have hp : 0 < ‖x‖ * ‖y‖ + ζ := by positivity
  rw [cosine, abs_div, abs_of_pos hp, div_lt_one hp]
  exact (abs_real_inner_le_norm x y).trans_lt (lt_add_of_pos_right _ hζ)

theorem score_ge (ζ ε : ℝ) (x y : H) : ε ≤ score ζ ε x y :=
  le_add_of_nonneg_left (le_max_left _ _)

theorem score_lt {ζ : ℝ} (hζ : 0 < ζ) (ε : ℝ) (x y : H) :
    score ζ ε x y < 1 + ε := by
  unfold score
  exact add_lt_add_left (max_lt zero_lt_one
    ((le_abs_self _).trans_lt (cosine_abs_lt_one hζ x y))) _

theorem nonpositive_score {ζ : ℝ} (hζ : 0 < ζ) (ε : ℝ) {x y : H} (h : ⟪x, y⟫ ≤ 0) :
    score ζ ε x y = ε := by
  have hc : cosine ζ x y ≤ 0 := div_nonpos_of_nonpos_of_nonneg h (by positivity)
  rw [score, max_eq_left hc, zero_add]

/-- The numerator and the denominator have the same absolute error bound. -/
def crossError (x y x' y' : H) : ℝ := ‖y‖ * ‖x - x'‖ + ‖x'‖ * ‖y - y'‖

theorem inner_error (x y x' y' : H) :
    |⟪x, y⟫ - ⟪x', y'⟫| ≤ crossError x y x' y' := by
  rw [show ⟪x, y⟫ - ⟪x', y'⟫ = ⟪x - x', y⟫ + ⟪x', y - y'⟫ by
    rw [inner_sub_left, inner_sub_right]; ring]
  exact (abs_add_le _ _).trans (add_le_add
    ((abs_real_inner_le_norm (x - x') y).trans_eq (mul_comm _ _))
    (abs_real_inner_le_norm x' (y - y')))

omit [InnerProductSpace ℝ H] in
theorem norm_product_error (x y x' y' : H) :
    |‖x‖ * ‖y‖ - ‖x'‖ * ‖y'‖| ≤ crossError x y x' y' := by
  rw [show ‖x‖ * ‖y‖ - ‖x'‖ * ‖y'‖ =
      ‖y‖ * (‖x‖ - ‖x'‖) + ‖x'‖ * (‖y‖ - ‖y'‖) by ring]
  refine (abs_add_le _ _).trans ?_
  rw [abs_mul, abs_mul, abs_norm, abs_norm]
  exact add_le_add
    (mul_le_mul_of_nonneg_left (abs_norm_sub_norm_le x x') (norm_nonneg _))
    (mul_le_mul_of_nonneg_left (abs_norm_sub_norm_le y y') (norm_nonneg _))

theorem cosine_error {ζ : ℝ} (hζ : 0 < ζ) (x y x' y' : H) :
    |cosine ζ x y - cosine ζ x' y'| ≤ 2 * crossError x y x' y' / (‖x‖ * ‖y‖ + ζ) := by
  have hp : 0 < ‖x‖ * ‖y‖ + ζ := by positivity
  have hq : 0 < ‖x'‖ * ‖y'‖ + ζ := by positivity
  have hd : |(‖x‖ * ‖y‖ + ζ) - (‖x'‖ * ‖y'‖ + ζ)| ≤ crossError x y x' y' := by
    rw [add_sub_add_right_eq_sub]
    exact norm_product_error x y x' y'
  have hg := ratio_error hp le_rfl hq (inner_error x y x' y') hd
  refine hg.trans ?_
  have hn : 0 ≤ crossError x y x' y' / (‖x‖ * ‖y‖ + ζ) := by
    unfold crossError; positivity
  refine (mul_le_mul_of_nonneg_left
    (add_le_add (le_refl (1 : ℝ)) (cosine_abs_lt_one hζ x' y').le) hn).trans_eq ?_
  ring

theorem score_error {ζ : ℝ} (hζ : 0 < ζ) (ε : ℝ) (x y x' y' : H) :
    |score ζ ε x y - score ζ ε x' y'| ≤
      2 * (‖y‖ * ‖x - x'‖ + ‖x'‖ * ‖y - y'‖) / (‖x‖ * ‖y‖ + ζ) := by
  rw [score, score, add_sub_add_right_eq_sub]
  exact (max_error (by simp) (le_refl |cosine ζ x y - cosine ζ x' y'|)).trans
    (cosine_error hζ x y x' y')

end Compass
