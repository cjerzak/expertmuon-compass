module

public import Compass.Polynomial

/-! Propagate a rational enclosure through one iteration without expanding
the composition to a degree-3125 polynomial. -/

@[expose] public section
noncomputable section
namespace Compass.NS

def Near (x c r : ℝ) := |x| ≤ 1.21 ∧ |x - c| ≤ r

theorem advance {x c r : ℝ} (h : Near x c r) (d s : ℝ)
    (hc : |c| ≤ 1.21) (hd : 4.25 * r + |p c - d| ≤ s) : Near (p x) d s := by
  refine ⟨p_abs h.1, (abs_sub_le _ (p c) _).trans ?_⟩
  exact (add_le_add_left ((p_lipschitz h.1 hc).trans
    (mul_le_mul_of_nonneg_left h.2 (by norm_num))) _).trans hd

end Compass.NS
