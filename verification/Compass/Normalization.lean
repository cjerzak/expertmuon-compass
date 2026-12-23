module

public import Compass.Norms
public import Compass.Iteration

/-! A tighter normalization inequality. Squared distances give a nonnegative
remainder, improving the triangle-inequality factor 2 to 1 and allowing
the geometric mean of the denominators in place of their minimum. -/

@[expose] public section
noncomputable section
namespace Compass.NS
open scoped RealInnerProductSpace Matrix.Norms.Frobenius

def denom (ε r t : ℝ) : ℝ := Real.sqrt ((r + ε) * (t + ε))

theorem min_le_denom {r t ε : ℝ} (hr : 0 ≤ r) (ht : 0 ≤ t) (he : 0 < ε) :
    min r t + ε ≤ denom ε r t := by
  have hm : 0 ≤ min r t + ε := add_nonneg (le_min hr ht) he.le
  rw [denom, ← sq_le_sq₀ hm (Real.sqrt_nonneg _), Real.sq_sqrt (by positivity), sq]
  exact mul_le_mul (add_le_add_left (min_le_left _ _) _)
    (add_le_add_left (min_le_right _ _) _) hm (by positivity)

theorem denom_pos {r t ε : ℝ} (hr : 0 ≤ r) (ht : 0 ≤ t) (he : 0 < ε) :
    0 < denom ε r t := Real.sqrt_pos.mpr (by positivity)

section
variable {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]

theorem normalization_identity {ε : ℝ} (he : 0 < ε) (x y : H) :
    ‖x - y‖ ^ 2 - (‖x‖ + ε) * (‖y‖ + ε) *
        ‖(‖x‖ + ε)⁻¹ • x - (‖y‖ + ε)⁻¹ • y‖ ^ 2 =
    (‖x‖ - ‖y‖) ^ 2 * (‖x‖ * ‖y‖ + ε * (‖x‖ + ‖y‖)) /
      ((‖x‖ + ε) * (‖y‖ + ε)) := by
  have hx : 0 < ‖x‖ + ε := by positivity
  have hy : 0 < ‖y‖ + ε := by positivity
  rw [norm_sub_sq_real, norm_sub_sq_real, norm_smul, norm_smul, real_inner_smul_left,
    real_inner_smul_right, Real.norm_of_nonneg (inv_nonneg.mpr hx.le),
    Real.norm_of_nonneg (inv_nonneg.mpr hy.le)]
  field_simp
  ring

theorem normalization_error {ε : ℝ} (he : 0 < ε) (x y : H) :
    ‖(‖x‖ + ε)⁻¹ • x - (‖y‖ + ε)⁻¹ • y‖ ≤ ‖x - y‖ / denom ε ‖x‖ ‖y‖ := by
  have hd := denom_pos (norm_nonneg x) (norm_nonneg y) he
  rw [le_div_iff₀ hd, ← sq_le_sq₀ (mul_nonneg (norm_nonneg _) hd.le) (norm_nonneg _),
    mul_pow, mul_comm, denom, Real.sq_sqrt (by positivity), ← sub_nonneg,
    normalization_identity he]
  positivity

end

variable {R C : Type*} [Fintype R] [Fintype C]

theorem normalize_bound {ε : ℝ} (he : 0 < ε) (X Y : Matrix R C ℝ) :
    ‖normalize ε X - normalize ε Y‖ ≤ ‖X - Y‖ / denom ε ‖X‖ ‖Y‖ := by
  rw [← norm_block, ← norm_block (X - Y)]
  simp only [normalize, block_sub, block_smul]
  simpa only [norm_block] using normalization_error he (block X) (block Y)

end Compass.NS
