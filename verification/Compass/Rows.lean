module

public import Compass.Scores

/-! Frobenius geometry. Use Euclidean coordinates indexed by row-column pairs.
This gives a real inner product, including on rectangular and rank-deficient inputs. -/

@[expose] public section
noncomputable section
namespace Compass
open Finset

abbrev Block (R C : Type*) := EuclideanSpace ℝ (R × C)

variable {R C : Type*} [Fintype R] [Fintype C]

def row (X : Block R C) (i : R) : EuclideanSpace ℝ C :=
  WithLp.toLp 2 (fun j => X (i, j))

def rows (h : R → ℝ) (X : Block R C) : Block R C :=
  WithLp.toLp 2 (fun p => h p.1 * X p)

omit [Fintype R] [Fintype C] in
@[simp] theorem row_apply (X : Block R C) (i : R) (j : C) : row X i j = X (i, j) := rfl

omit [Fintype R] [Fintype C] in
@[simp] theorem row_sub (X Y : Block R C) (i : R) :
    row (X - Y) i = row X i - row Y i := rfl

omit [Fintype R] [Fintype C] in
theorem rows_sub (h : R → ℝ) (X Y : Block R C) :
    rows h X - rows h Y = rows h (X - Y) := by
  ext p
  change h p.1 * X p - h p.1 * Y p = h p.1 * (X p - Y p)
  ring

omit [Fintype R] [Fintype C] in
theorem sub_rows (h k : R → ℝ) (X : Block R C) :
    rows h X - rows k X = rows (fun i => h i - k i) X := by
  ext p
  change h p.1 * X p - k p.1 * X p = (h p.1 - k p.1) * X p
  ring

theorem energy (X : Block R C) : ‖X‖ ^ 2 = ∑ i, ‖row X i‖ ^ 2 := by
  simp only [EuclideanSpace.real_norm_sq_eq, Fintype.sum_prod_type, row_apply]

theorem weighted_energy (h : R → ℝ) (X : Block R C) :
    ‖rows h X‖ ^ 2 = ∑ i, h i ^ 2 * ‖row X i‖ ^ 2 := by
  rw [energy]
  apply sum_congr rfl
  intro i _
  have hrow : row (rows h X) i = h i • row X i := rfl
  rw [hrow, norm_smul, Real.norm_eq_abs, mul_pow, sq_abs]

theorem row_le (X : Block R C) (i : R) : ‖row X i‖ ≤ ‖X‖ := by
  rw [← sq_le_sq₀ (norm_nonneg _) (norm_nonneg _), energy]
  exact single_le_sum (f := fun j => ‖row X j‖ ^ 2) (fun _ _ => sq_nonneg _) (mem_univ i)

theorem rows_le {h : R → ℝ} {b : ℝ} (hb : 0 ≤ b) (hh : ∀ i, |h i| ≤ b)
    (X : Block R C) : ‖rows h X‖ ≤ b * ‖X‖ := by
  rw [← sq_le_sq₀ (norm_nonneg _) (by positivity), weighted_energy, mul_pow, energy X,
    mul_sum]
  exact sum_le_sum fun i _ => mul_le_mul_of_nonneg_right
    (by simpa only [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) (hh i) 2) (sq_nonneg _)

theorem rows_lower {h : R → ℝ} {b : ℝ} (hb : 0 ≤ b) (hh : ∀ i, b ≤ h i)
    (X : Block R C) : b * ‖X‖ ≤ ‖rows h X‖ := by
  rw [← sq_le_sq₀ (by positivity) (norm_nonneg _), weighted_energy, mul_pow, energy X,
    mul_sum]
  exact sum_le_sum fun i _ => mul_le_mul_of_nonneg_right (pow_le_pow_left₀ hb (hh i) 2)
    (sq_nonneg _)

theorem rows_contract {h : R → ℝ} (hh : ∀ i, h i ∈ Set.Icc (0 : ℝ) 1)
    (X : Block R C) : ‖rows h X‖ ≤ ‖X‖ := by
  refine (rows_le (h := h) zero_le_one (fun i => ?_) X).trans_eq (one_mul _)
  rw [abs_of_nonneg (hh i).1]
  exact (hh i).2

omit [Fintype R] [Fintype C] in
theorem rows_nonzero {h : R → ℝ} (hh : ∀ i, 0 < h i) {X : Block R C}
    (hX : X ≠ 0) : rows h X ≠ 0 := by
  intro he
  apply hX
  ext p
  have hz : h p.1 * X p = 0 := congrArg (fun w : Block R C => w p) he
  exact (mul_eq_zero.mp hz).resolve_left (hh p.1).ne'

/-- Radius as a ratio of norms with the paper's explicit convention at zero. -/
def radius (τ : ℝ) (h : R → ℝ) (X : Block R C) : ℝ :=
  if ‖X‖ = 0 then 1 else ‖rows h X‖ / max ‖X‖ τ

/-- Literal order of the squared-energy definition, with all operations over ℝ. -/
def energyRadius (τ : ℝ) (h : R → ℝ) (X : Block R C) : ℝ :=
  if 0 < ‖X‖ ^ 2 then
    Real.sqrt ((∑ i, h i ^ 2 * ‖row X i‖ ^ 2) / max (‖X‖ ^ 2) (τ ^ 2))
  else 1

theorem radius_energy {τ : ℝ} (ht : 0 ≤ τ) (h : R → ℝ) (X : Block R C) :
    energyRadius τ h X = radius τ h X := by
  by_cases hx : ‖X‖ = 0
  · simp [radius, energyRadius, hx]
  have hp := lt_of_le_of_ne (norm_nonneg X) (Ne.symm hx)
  have hmax : max (‖X‖ ^ 2) (τ ^ 2) = max ‖X‖ τ ^ 2 := by
    rcases le_total ‖X‖ τ with h1 | h1
    · rw [max_eq_right h1, max_eq_right (pow_le_pow_left₀ hp.le h1 2)]
    · rw [max_eq_left h1, max_eq_left (pow_le_pow_left₀ ht h1 2)]
  rw [energyRadius, ite_eq_left (pow_pos hp 2), ← weighted_energy, hmax,
    Real.sqrt_div (sq_nonneg _), Real.sqrt_sq (norm_nonneg _),
    Real.sqrt_sq (le_max_of_le_left hp.le), radius, ite_eq_right hx]

theorem radius_pos (τ : ℝ) {h : R → ℝ} (hh : ∀ i, 0 < h i) (X : Block R C) :
    0 < radius τ h X := by
  unfold radius
  split
  · exact zero_lt_one
  · next hx =>
      have hX := (norm_ne_zero_iff.mp hx)
      exact div_pos (norm_pos_iff.mpr (rows_nonzero hh hX))
        ((norm_pos_iff.mpr hX).trans_le (le_max_left _ _))

theorem radius_range (τ : ℝ) {h : R → ℝ} (hh : ∀ i, h i ∈ Set.Icc (0 : ℝ) 1)
    (X : Block R C) : radius τ h X ∈ Set.Icc (0 : ℝ) 1 := by
  unfold radius
  split
  · exact ⟨zero_le_one, le_rfl⟩
  · have hd : 0 ≤ max ‖X‖ τ := le_max_of_le_left (norm_nonneg _)
    exact ⟨div_nonneg (norm_nonneg _) hd,
      div_le_one_of_le₀ ((rows_contract hh X).trans (le_max_left _ _)) hd⟩

/-- The floor condition is essential for exact norm matching on a nonzero input. -/
theorem radius_match {τ : ℝ} {X : Block R C} (hfloor : τ ≤ ‖X‖) (h : R → ℝ) :
    ‖radius τ h X • X‖ = ‖rows h X‖ := by
  by_cases hx : X = 0
  · subst X
    have hz : rows h (0 : Block R C) = 0 := by ext p; simp [rows]
    simp [hz]
  have hp := norm_pos_iff.mpr hx
  rw [radius, ite_eq_right hp.ne', max_eq_left hfloor, norm_smul, Real.norm_eq_abs,
    abs_of_nonneg (div_nonneg (norm_nonneg _) hp.le), div_mul_cancel₀ _ hp.ne']

theorem radius_lower {τ l : ℝ} {X : Block R C} (hfloor : τ ≤ ‖X‖)
    (hl : l ∈ Set.Icc (0 : ℝ) 1) {h : R → ℝ} (hh : ∀ i, 1 - l ≤ h i) :
    1 - l ≤ radius τ h X := by
  unfold radius
  split
  · linarith [hl.1]
  · next hx =>
      rw [max_eq_left hfloor, le_div_iff₀ (lt_of_le_of_ne (norm_nonneg _) (Ne.symm hx))]
      exact rows_lower (sub_nonneg.mpr hl.2) hh X

/-- Positive scalar multiplication preserves the unit direction. -/
theorem direction_preserved {H : Type*} [NormedAddCommGroup H] [NormedSpace ℝ H]
    {k : ℝ} (hk : 0 < k) (X : H) :
    ‖k • X‖⁻¹ • (k • X) = ‖X‖⁻¹ • X := by
  rw [norm_smul, Real.norm_eq_abs, abs_of_pos hk, smul_smul, mul_inv_rev,
    mul_assoc, inv_mul_cancel₀ hk.ne', mul_one]

end Compass
