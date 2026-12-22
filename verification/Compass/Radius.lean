module

public import Compass.Rows

/-! Stability of the scalar-radius map, including zero and the denominator floor.
The constant 2 comes from projecting onto the smaller of the two balls. -/

@[expose] public section
noncomputable section
namespace Compass
open scoped RealInnerProductSpace

section Projection
variable {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]

/-- Radial normalization with the norm floored at τ. At the origin this is zero
also for τ = 0, by the field convention for inverse of zero. -/
def unitAt (τ : ℝ) (x : H) : H := (max ‖x‖ τ)⁻¹ • x

theorem recover (τ : ℝ) (x : H) : max ‖x‖ τ • unitAt τ x = x := by
  by_cases hx : x = 0
  · simp [hx, unitAt]
  have hp := (norm_pos_iff.mpr hx).trans_le (le_max_left ‖x‖ τ)
  rw [unitAt, smul_smul, mul_inv_cancel₀ hp.ne', one_smul]

theorem unitAt_bound (τ : ℝ) (x : H) : ‖unitAt τ x‖ ≤ 1 := by
  have hp : 0 ≤ max ‖x‖ τ := le_max_of_le_left (norm_nonneg _)
  rw [unitAt, norm_smul, Real.norm_eq_abs, abs_of_nonneg (inv_nonneg.mpr hp), inv_mul_eq_div]
  exact div_le_one_of_le₀ (le_max_left _ _) hp

/-- Project x to the ball of radius max ‖y‖ τ. The distance to y cannot increase.
A direct inner product argument avoids assumptions about differentiability at zero. -/
theorem project_towards {τ : ℝ} {x y : H} (h : max ‖y‖ τ ≤ max ‖x‖ τ) :
    max ‖y‖ τ * ‖unitAt τ x - unitAt τ y‖ ≤ ‖x - y‖ := by
  have hy : 0 ≤ max ‖y‖ τ := le_max_of_le_left (norm_nonneg _)
  rw [← Real.norm_of_nonneg hy, ← norm_smul, smul_sub, recover]
  rcases h.eq_or_lt with he | hlt
  · rw [he, recover]
  have hτ : τ < ‖x‖ := by
    have hmax := (le_max_right ‖y‖ τ).trans_lt hlt
    exact lt_of_not_ge fun hle => by rw [max_eq_right hle] at hmax; exact lt_irrefl _ hmax
  have hd := max_eq_left hτ.le
  rw [hd] at hlt
  have hu : ‖unitAt τ x‖ = 1 := by
    have hx := hy.trans_lt hlt
    rw [unitAt, hd, norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hx),
      inv_mul_cancel₀ hx.ne']
  have hr : ‖x‖ • unitAt τ x = x := by simpa only [hd] using recover τ x
  have hi := real_inner_le_norm (unitAt τ x) y
  rw [hu, one_mul] at hi
  have hi' := hi.trans (le_max_left ‖y‖ τ)
  have hp : 0 ≤ (‖x‖ - max ‖y‖ τ) * (‖x‖ + max ‖y‖ τ - 2 * ⟪unitAt τ x, y⟫) :=
    mul_nonneg (by linarith) (by linarith)
  calc
    _ ≤ ‖‖x‖ • unitAt τ x - y‖ := by
      rw [← sq_le_sq₀ (norm_nonneg _) (norm_nonneg _),
        norm_sub_sq_real, norm_sub_sq_real, real_inner_smul_left, real_inner_smul_left,
        norm_smul, norm_smul, Real.norm_of_nonneg hy, Real.norm_of_nonneg (norm_nonneg x), hu]
      nlinarith
    _ = _ := by rw [hr]

/-- General radius lemma for a nonnegative, 1-Lipschitz size bounded by the norm. -/
theorem radial_lipschitz (τ : ℝ) (u : H → ℝ) (hu : ∀ x, 0 ≤ u x)
    (hub : ∀ x, u x ≤ ‖x‖) (hL : ∀ x y, |u x - u y| ≤ ‖x - y‖) (x y : H) :
    ‖u x • unitAt τ x - u y • unitAt τ y‖ ≤ 2 * ‖x - y‖ := by
  have ordered : ∀ a b : H, max ‖b‖ τ ≤ max ‖a‖ τ →
      ‖u a • unitAt τ a - u b • unitAt τ b‖ ≤ 2 * ‖a - b‖ := by
    intro a b hab
    have he : u a • unitAt τ a - u b • unitAt τ b =
        (u a - u b) • unitAt τ a + u b • (unitAt τ a - unitAt τ b) := by
      rw [sub_smul, smul_sub]
      abel
    rw [he, two_mul]
    refine (norm_add_le _ _).trans (add_le_add ?_ ?_)
    · rw [norm_smul, Real.norm_eq_abs]
      exact (mul_le_of_le_one_right (abs_nonneg _) (unitAt_bound τ a)).trans (hL a b)
    · rw [norm_smul, Real.norm_of_nonneg (hu b)]
      exact (mul_le_mul_of_nonneg_right ((hub b).trans (le_max_left _ τ))
        (norm_nonneg _)).trans (project_towards hab)
  rcases le_total (max ‖y‖ τ) (max ‖x‖ τ) with h | h
  · exact ordered x y h
  · rw [norm_sub_rev, norm_sub_rev x y]
    exact ordered y x h

end Projection

variable {R C : Type*} [Fintype R] [Fintype C]

def phi (τ : ℝ) (h : R → ℝ) (X : Block R C) : Block R C :=
  ‖rows h X‖ • unitAt τ X

theorem phi_eq (τ : ℝ) (h : R → ℝ) (X : Block R C) : phi τ h X = radius τ h X • X := by
  by_cases hx : X = 0
  · simp [hx, phi, unitAt]
  rw [phi, unitAt, radius, ite_eq_right (norm_ne_zero_iff.mpr hx), smul_smul, div_eq_mul_inv]

theorem phi_bound (τ : ℝ) {h : R → ℝ} (hh : ∀ i, h i ∈ Set.Icc (0 : ℝ) 1)
    (X : Block R C) : ‖phi τ h X‖ ≤ ‖X‖ := by
  rw [phi, norm_smul, Real.norm_of_nonneg (norm_nonneg _)]
  exact (mul_le_of_le_one_right (norm_nonneg _) (unitAt_bound _ _)).trans (rows_contract hh X)

theorem phi_lipschitz (τ : ℝ) {h : R → ℝ} (hh : ∀ i, h i ∈ Set.Icc (0 : ℝ) 1)
    (X Y : Block R C) : ‖phi τ h X - phi τ h Y‖ ≤ 2 * ‖X - Y‖ := by
  refine radial_lipschitz τ (fun Z => ‖rows h Z‖) (fun _ => norm_nonneg _)
    (rows_contract hh) ?_ X Y
  intro A B
  refine (abs_norm_sub_norm_le (rows h A) (rows h B)).trans ?_
  rw [rows_sub]
  exact rows_contract hh _

theorem phi_weight_error (τ : ℝ) {h k : R → ℝ} {b : ℝ} (hb : 0 ≤ b)
    (hh : ∀ i, |h i - k i| ≤ b) (Y : Block R C) :
    ‖phi τ h Y - phi τ k Y‖ ≤ b * ‖Y‖ := by
  rw [phi, phi, ← sub_smul, norm_smul, Real.norm_eq_abs]
  refine (mul_le_of_le_one_right (abs_nonneg _) (unitAt_bound τ Y)).trans ?_
  refine (abs_norm_sub_norm_le _ _).trans ?_
  rw [sub_rows]
  exact rows_le hb hh Y

theorem radius_map_error (τ : ℝ) {h k : R → ℝ} {b : ℝ}
    (hh : ∀ i, h i ∈ Set.Icc (0 : ℝ) 1) (hb : 0 ≤ b)
    (hd : ∀ i, |h i - k i| ≤ b) (X Y : Block R C) :
    ‖phi τ h X - phi τ k Y‖ ≤ 2 * ‖X - Y‖ + b * ‖Y‖ :=
  (norm_sub_le_norm_sub_add_norm_sub _ (phi τ h Y) _).trans
    (add_le_add (phi_lipschitz τ hh X Y) (phi_weight_error τ hb hd Y))

end Compass
