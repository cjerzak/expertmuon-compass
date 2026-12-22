module

public import Compass.Radius

/-! A sharper radius inequality when both inputs meet the norm floor.
It applies everywhere when τ = 0, including a zero input. -/

@[expose] public section
noncomputable section
namespace Compass
open scoped RealInnerProductSpace
open Finset

/-- Apply Cauchy–Schwarz separately to the retained and complementary
row energies. The correlation is bounded by the dot product of two unit
vectors in the first quadrant. This scalar inequality gives the constant. -/
theorem radius_quadratic {a b t : ℝ} (ha : a ∈ Set.Icc (0 : ℝ) 1)
    (hb : b ∈ Set.Icc (0 : ℝ) 1) (ht : a * b ≤ t)
    (hs : (t - a * b) ^ 2 = (1 - a ^ 2) * (1 - b ^ 2)) (x y : ℝ) :
    2 * (4 - 3 * a * b) * (t * (x * y)) ≤
      (4 - 3 * a ^ 2) * x ^ 2 + (4 - 3 * b ^ 2) * y ^ 2 := by
  have hab := mul_nonneg ha.1 hb.1
  have hle : a * b ≤ 1 := (mul_le_of_le_one_right ha.1 hb.2).trans ha.2
  have h1 : t ≤ 1 := by
    have h : (t - a * b) ^ 2 ≤ (1 - a * b) ^ 2 := by
      nlinarith only [hs, sq_nonneg (a - b)]
    linarith only [(sq_le_sq₀ (sub_nonneg.mpr ht) (sub_nonneg.mpr hle)).mp h]
  have ht2 : 0 ≤ 1 - t ^ 2 := by nlinarith only [mul_self_le_mul_self (hab.trans ht) h1]
  have hdet : ((4 - 3 * a * b) * t) ^ 2 ≤ (4 - 3 * a ^ 2) * (4 - 3 * b ^ 2) := by
    -- The determinant is (2 − 3ab)² (1 − t²) + 12ab (1 − t)².
    linarith only [hs, mul_nonneg (sq_nonneg (2 - 3 * a * b)) ht2,
      mul_nonneg hab (sq_nonneg (1 - t))]
  have hp : 0 < 4 - 3 * a ^ 2 := by nlinarith only [mul_self_le_mul_self ha.1 ha.2]
  apply le_of_mul_le_mul_left _ hp
  linarith only [mul_le_mul_of_nonneg_right hdet (sq_nonneg y),
    sq_nonneg ((4 - 3 * a ^ 2) * x - ((4 - 3 * a * b) * t) * y)]

variable {R C : Type*} [Fintype R] [Fintype C]
variable {h : R → ℝ} (hh : ∀ i, h i ∈ Set.Icc (0 : ℝ) 1)

def complement (h : R → ℝ) (i : R) : ℝ := Real.sqrt (1 - h i ^ 2)

include hh

theorem split_inner (X Y : Block R C) :
    ⟪X, Y⟫ = ⟪rows h X, rows h Y⟫ + ⟪rows (complement h) X, rows (complement h) Y⟫ := by
  simp only [PiLp.inner_apply, ← Finset.sum_add_distrib]
  apply sum_congr rfl
  intro p _
  have he : 0 ≤ 1 - h p.1 ^ 2 := by
    nlinarith only [mul_self_le_mul_self (hh p.1).1 (hh p.1).2]
  have hs : complement h p.1 ^ 2 = 1 - h p.1 ^ 2 := Real.sq_sqrt he
  simp [rows]
  linarith only [congrArg (fun t => t * X p * Y p) hs]

theorem split_norm {τ : ℝ} {X : Block R C} (hx : τ ≤ ‖X‖) :
    let a := radius τ h X
    ‖rows h X‖ = a * ‖X‖ ∧ ‖rows (complement h) X‖ = Real.sqrt (1 - a ^ 2) * ‖X‖ := by
  intro a
  have ha := radius_range τ hh X
  have hu := radius_match hx h
  rw [norm_smul, Real.norm_of_nonneg ha.1] at hu
  refine ⟨hu.symm, ?_⟩
  have hi := split_inner hh X X
  simp only [real_inner_self_eq_norm_sq, ← hu] at hi
  have he : 0 ≤ 1 - a ^ 2 := by nlinarith only [mul_self_le_mul_self ha.1 ha.2]
  rw [← sq_eq_sq₀ (norm_nonneg _) (by positivity), mul_pow, Real.sq_sqrt he]
  dsimp only [a]
  linarith only [hi]

/-- The two inputs can lie anywhere outside the floor ball. The segment
joining them may cross the ball. -/
theorem phi_above_floor {τ : ℝ} {X Y : Block R C} (hx : τ ≤ ‖X‖) (hy : τ ≤ ‖Y‖) :
    ‖phi τ h X - phi τ h Y‖ ≤ Real.sqrt (4 / 3) * ‖X - Y‖ := by
  let a := radius τ h X
  let b := radius τ h Y
  let t := a * b + Real.sqrt (1 - a ^ 2) * Real.sqrt (1 - b ^ 2)
  have ha := radius_range τ hh X
  have hb := radius_range τ hh Y
  have ht : a * b ≤ t := le_add_of_nonneg_right (by positivity)
  have hs : (t - a * b) ^ 2 = (1 - a ^ 2) * (1 - b ^ 2) := by
    have ea : 0 ≤ 1 - a ^ 2 := by nlinarith only [mul_self_le_mul_self ha.1 ha.2]
    have eb : 0 ≤ 1 - b ^ 2 := by nlinarith only [mul_self_le_mul_self hb.1 hb.2]
    rw [show t - a * b = _ from add_sub_cancel_left _ _, mul_pow,
      Real.sq_sqrt ea, Real.sq_sqrt eb]
  have hxy : ⟪X, Y⟫ ≤ t * (‖X‖ * ‖Y‖) := by
    rw [split_inner hh X Y]
    refine (add_le_add (real_inner_le_norm _ _) (real_inner_le_norm _ _)).trans_eq ?_
    rw [(split_norm hh hx).1, (split_norm hh hy).1, (split_norm hh hx).2, (split_norm hh hy).2]
    unfold t a b
    ring
  have hp : 0 ≤ 2 * (4 - 3 * a * b) := by
    linarith only [show a * b ≤ 1 from (mul_le_of_le_one_right ha.1 hb.2).trans ha.2]
  have he := (mul_le_mul_of_nonneg_left hxy hp).trans (radius_quadratic ha hb ht hs ‖X‖ ‖Y‖)
  rw [phi_eq, phi_eq, ← sq_le_sq₀ (norm_nonneg _) (by positivity),
    mul_pow, Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 4 / 3), norm_sub_sq_real, norm_sub_sq_real,
    norm_smul, norm_smul, Real.norm_of_nonneg ha.1, Real.norm_of_nonneg hb.1,
    real_inner_smul_left, real_inner_smul_right]
  dsimp only [a, b] at he
  linarith only [he]

/-- At a zero endpoint the norm bound suffices even when τ is positive. -/
theorem phi_untruncated {τ : ℝ} {X Y : Block R C}
    (hx : X = 0 ∨ τ ≤ ‖X‖) (hy : Y = 0 ∨ τ ≤ ‖Y‖) :
    ‖phi τ h X - phi τ h Y‖ ≤ Real.sqrt (4 / 3) * ‖X - Y‖ := by
  have ht : (1 : ℝ) ≤ Real.sqrt (4 / 3) := by
    rw [Real.le_sqrt (by norm_num) (by norm_num)]
    norm_num
  have bound (Z : Block R C) : ‖phi τ h Z‖ ≤ Real.sqrt (4 / 3) * ‖Z‖ :=
    (phi_bound τ hh _).trans (le_mul_of_one_le_left (norm_nonneg _) ht)
  have hz : phi τ h (0 : Block R C) = 0 := by rw [phi_eq, smul_zero]
  rcases hx with rfl | hx
  · simpa only [hz, zero_sub, norm_neg] using bound Y
  rcases hy with rfl | hy
  · simpa only [hz, sub_zero] using bound X
  exact phi_above_floor hh hx hy

end Compass
