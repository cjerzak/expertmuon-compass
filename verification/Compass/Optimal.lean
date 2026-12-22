module

public import Compass.TightBound

/-! Optimality of the uniform prefactor for the normalized matrix map.
The obstruction is already present at zero in dimension one. -/

@[expose] public section
noncomputable section
namespace Compass.NS
open Matrix Filter Topology
open scoped Matrix.Norms.Frobenius

def scalar (x : ℝ) : Mat 1 1 := of fun _ _ => x

@[simp] theorem scalar_norm (x : ℝ) : ‖scalar x‖ = |x| := by
  rw [← sq_eq_sq₀ (norm_nonneg _) (abs_nonneg _), frob_sq, sq_abs]
  simp [scalar]

@[simp] theorem scalar_zero : scalar 0 = 0 := rfl

theorem scalar_step (x : ℝ) : step (scalar x) = scalar (p x) := by
  ext i j
  simp [step, scalar, Matrix.mul_apply, p]
  ring

theorem scalar_run (k : ℕ) (ε x : ℝ) :
    run k ε (scalar x) = scalar (p^[k] (x / (|x| + ε))) := by
  induction k with
  | zero =>
    rw [run_zero, normalize, scalar_norm]
    ext i j
    exact inv_mul_eq_div _ _
  | succ k ih => rw [run_succ, ih, scalar_step, Function.iterate_succ_apply']

/-- Any global coefficient for 1×1 matrices at zero is at least p'(0)^k. -/
theorem optimal_at_zero (k : ℕ) {ε L : ℝ} (he : 0 < ε) (hL : 0 ≤ L)
    (h : ∀ X : Mat 1 1, ‖run k ε X‖ ≤ L * ‖X‖ / ε) : 3.4445 ^ k ≤ L := by
  by_contra! hlt
  obtain ⟨C, hLC, hC⟩ := exists_between hlt
  have hc := hL.trans_lt hLC
  have hd : 0 < 1 - L / C := sub_pos.mpr ((div_lt_one hc).mpr hLC)
  have ht : ∀ᶠ x : ℝ in 𝓝 0, ‖p^[k] x - p^[k] 0‖ ≤ C * ‖x - 0‖ := by
    filter_upwards [Ioo_mem_nhds (neg_lt_zero.mpr hd) hd] with x hx
    have hx' : |x| < 1 - L / C := abs_lt.mpr hx
    have hb : L / C < 1 - |x| := by linarith
    have hp : 0 < 1 - |x| := (div_nonneg hL hc.le).trans_lt hb
    let t := x * ε / (1 - |x|)
    have hn : |t| = |x| * ε / (1 - |x|) := by
      unfold t
      rw [abs_div, abs_mul, abs_of_pos he, abs_of_pos hp]
    have hi : t / (|t| + ε) = x := by
      rw [hn]
      apply (div_eq_iff (by positivity)).mpr
      unfold t
      field_simp
      ring
    have hs := h (scalar t)
    rw [scalar_run, scalar_norm, scalar_norm, hi, hn] at hs
    rw [iterate_zero, sub_zero, sub_zero, Real.norm_eq_abs, Real.norm_eq_abs]
    refine hs.trans ?_
    calc
      _ = L / (1 - |x|) * |x| := by field_simp
      _ ≤ C * |x| := mul_le_mul_of_nonneg_right
        ((div_le_iff₀ hp).mpr (by rw [mul_comm]; exact ((div_lt_iff₀ hc).mp hb).le))
        (abs_nonneg _)
  have hu := norm_deriv_le_of_lip' hc.le ht
  rw [(tangent_deriv k 0).deriv, tangent_zero, Real.norm_of_nonneg (by positivity)] at hu
  exact hC.not_ge hu

/-- The min-denominator form is already optimal. The geometric-mean
form has a larger denominator and hence cannot have a smaller constant. -/
theorem optimal (k : ℕ) {ε L : ℝ} (he : 0 < ε) (hL : 0 ≤ L)
    (h : ∀ X Y : Mat 1 1,
      ‖run k ε X - run k ε Y‖ ≤ L * ‖X - Y‖ / (min ‖X‖ ‖Y‖ + ε)) : 3.4445 ^ k ≤ L := by
  apply optimal_at_zero k he hL
  intro X
  have hz : run k ε (0 : Mat 1 1) = 0 := by
    simpa using scalar_run k ε 0
  simpa only [hz, sub_zero, norm_zero, min_eq_right (norm_nonneg _), zero_add] using h X 0

end Compass.NS
