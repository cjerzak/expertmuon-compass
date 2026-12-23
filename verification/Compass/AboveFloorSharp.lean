module

public import Compass.AboveFloor
public import Mathlib.Analysis.Calculus.Deriv.Inv
public import Mathlib.Analysis.Calculus.Deriv.Pow
public import Mathlib.Analysis.Calculus.MeanValue
public import Mathlib.Analysis.SpecialFunctions.Sqrt

/-! Sharpness of the unfloored radius lemma over h in [0,1].
A two-row, one-column direction and one fixed weight vector suffice. -/

@[expose] public section
noncomputable section
namespace Compass
namespace Ray
open Filter Topology

abbrev Pair := Block (Fin 2) (Fin 1)
def line (t : ℝ) : Pair :=
  WithLp.toLp 2 fun p => if p.1 = 0 then Real.sqrt 2 * (1 + 2 * t) else 1 - t

def keep (i : Fin 2) := if i = 0 then (1 : ℝ) else 0

def coord (t : ℝ) :=
  2 * (1 + 2 * t) ^ 2 / Real.sqrt (2 * (1 + 2 * t) ^ 2 + (1 - t) ^ 2)

theorem line_norm (t : ℝ) :
    ‖line t‖ = Real.sqrt (2 * (1 + 2 * t) ^ 2 + (1 - t) ^ 2) := by
  rw [← Real.sqrt_sq (norm_nonneg _), EuclideanSpace.real_norm_sq_eq, Fintype.sum_prod_type]
  simp [line, Fin.sum_univ_two, mul_pow]

theorem line_distance (t : ℝ) : ‖line t - line 0‖ = 3 * ‖t‖ := by
  rw [← sq_eq_sq₀ (norm_nonneg _) (by positivity), EuclideanSpace.real_norm_sq_eq,
    Fintype.sum_prod_type, mul_pow, Real.norm_eq_abs, sq_abs]
  simp [line, Fin.sum_univ_two]
  nlinarith only [congrArg (fun x : ℝ => x * t ^ 2) (Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 2))]

theorem coord_eq {t : ℝ} (ht : -0.5 < t) :
    (phi 0 keep (line t)) (0, 0) = coord t := by
  have h : 0 < 1 + 2 * t := by linarith
  have he : ‖rows keep (line t)‖ = Real.sqrt 2 * (1 + 2 * t) := by
    rw [← sq_eq_sq₀ (norm_nonneg _) (by positivity), EuclideanSpace.real_norm_sq_eq,
      Fintype.sum_prod_type]
    simp [rows, keep, line, Fin.sum_univ_two]
  rw [phi, unitAt, max_eq_left (norm_nonneg _), he, line_norm, coord]
  change Real.sqrt 2 * (1 + 2 * t) *
    ((Real.sqrt _)⁻¹ * (Real.sqrt 2 * (1 + 2 * t))) = _
  rw [mul_left_comm, ← sq, mul_pow, Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 2), inv_mul_eq_div]

theorem slope : HasDerivAt coord (2 * Real.sqrt 3) 0 := by
  have id0 := hasDerivAt_id' (0 : ℝ)
  have a := (((id0.const_mul (2 : ℝ)).const_add 1).pow 2).const_mul 2
  have b := (id0.const_sub (1 : ℝ)).pow 2
  have d := (a.add b).sqrt (by norm_num)
  have q := a.div d (by norm_num)
  change HasDerivAt coord _ 0 at q
  convert q using 1
  norm_num
  field_simp
  nlinarith [Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 3)]

end Ray
open Ray Filter Topology

/-- A bound for all weights in the unit interval must in particular hold
for the projection onto the first row. The first output coordinate already
attains the limiting norm ratio. -/
theorem radius_unfloored_optimal {L : ℝ} (hL : 0 ≤ L)
    (h : ∀ h : Fin 2 → ℝ, (∀ i, h i ∈ Set.Icc (0 : ℝ) 1) →
      ∀ X Y : Pair, ‖phi 0 h X - phi 0 h Y‖ ≤ L * ‖X - Y‖) :
    Real.sqrt (4 / 3) ≤ L := by
  have hk (i : Fin 2) : keep i ∈ Set.Icc (0 : ℝ) 1 := by
    unfold keep
    split <;> simp
  have hf : ∀ᶠ t : ℝ in 𝓝 0, ‖coord t - coord 0‖ ≤ (3 * L) * ‖t - 0‖ := by
    filter_upwards [lt_mem_nhds (by norm_num : (-0.5 : ℝ) < 0)] with t ht
    rw [← coord_eq ht, ← coord_eq (by norm_num : (-0.5 : ℝ) < 0), sub_zero]
    refine (PiLp.norm_apply_le (phi 0 keep (line t) - phi 0 keep (line 0)) (0, 0)).trans ?_
    refine (h keep hk (line t) (line 0)).trans_eq ?_
    rw [line_distance]
    ring
  have hu := norm_deriv_le_of_lip' (by positivity : 0 ≤ 3 * L) hf
  rw [Ray.slope.deriv, Real.norm_of_nonneg (by positivity)] at hu
  rw [Real.sqrt_div (by norm_num), div_le_iff₀ (by positivity)]
  rw [show Real.sqrt 4 = 2 from (Real.sqrt_eq_iff_mul_self_eq
    (by norm_num) (by norm_num)).mpr (by norm_num)]
  have he := mul_le_mul_of_nonneg_right hu (Real.sqrt_nonneg 3)
  nlinarith only [he, Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 3)]

end Compass
