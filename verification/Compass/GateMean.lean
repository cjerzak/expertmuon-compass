module

public import Compass.Scores

/-! A size-independent lower bound on the mean of the capped gates.
The original cardinality argument still applies to unbounded scores. Here
we use the score range supplied by the regularized cosine. -/

@[expose] public section
noncomputable section
namespace Compass
variable {ι : Type*} [Fintype ι] [Nonempty ι] {x : ι → ℝ} {ε : ℝ}

/-- The line joining the two endpoints of min(t, avg x) on [ε, 1+ε]
lies below the graph. Average that line, then complete a square. -/
theorem gate_mean_lower (he : 0 < ε) (hx : ∀ i, ε ≤ x i) (hu : ∀ i, x i ≤ 1 + ε)
    {d : ℝ} (hd : d ^ 2 ≤ ε * (1 + ε)) :
    2 * (d - ε) ≤ avg (gate x) := by
  let a := avg x
  have hl : ε ≤ a := le_avg hx
  have ha : a ≤ 1 + ε := avg_le hu
  have h (i) : ε * (1 + ε - a) + (a - ε) * x i ≤ capped x i := by
    apply le_min
    · nlinarith only [mul_nonneg (sub_nonneg.mpr ha) (sub_nonneg.mpr (hx i))]
    · change _ ≤ a
      nlinarith only [mul_nonneg (sub_nonneg.mpr hl) (sub_nonneg.mpr (hu i))]
  have hm := avg_mono h
  rw [avg_add, avg_const, avg_mul] at hm
  rw [gate_avg (he.trans_le hl), le_div_iff₀ (he.trans_le hl)]
  refine le_trans ?_ hm
  change 2 * (d - ε) * a ≤ ε * (1 + ε - a) + (a - ε) * a
  nlinarith only [sq_nonneg (a - d), hd]

theorem gate_mean_range (he : 0 < ε) (hx : ∀ i, ε ≤ x i) (hu : ∀ i, x i ≤ 1 + ε) :
    2 * (Real.sqrt (ε * (1 + ε)) - ε) ≤ avg (gate x) :=
  gate_mean_lower he hx hu (Real.sq_sqrt (by positivity)).le

theorem gate_mean_floor (he : 0 < ε) (hx : ∀ i, ε ≤ x i) (hu : ∀ i, x i ≤ 1 + ε)
    (hs : ε ≤ 0.8) : ε ≤ avg (gate x) := by
  have hd : (1.5 * ε) ^ 2 ≤ ε * (1 + ε) := by
    nlinarith only [mul_le_mul_of_nonneg_right hs he.le]
  exact le_trans (by linarith : ε ≤ 2 * (1.5 * ε - ε)) (gate_mean_lower he hx hu hd)

/-- A nominal family factor is at most 1/0.001998, even for a large active set. -/
theorem family_uniform {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]
    {ζ : ℝ} (hζ : 0 < ζ) (O G : ι → H) :
    let a := fun i => score ζ 0.000001 (O i) (G i)
    0.001998 ≤ avg (gate a) ∧ ∀ i, family a i ≤ 1 / 0.001998 := by
  intro a
  have he : (0 : ℝ) < 0.000001 := by norm_num
  have hx (i) : 0.000001 ≤ a i := score_ge _ _ _ _
  have hu (i) : a i ≤ 1 + 0.000001 := (score_lt hζ _ _ _).le
  have h : 0.001998 ≤ avg (gate a) := by
    convert gate_mean_lower (d := 0.001) he hx hu (by norm_num) using 1
    norm_num
  refine ⟨h, fun i => ?_⟩
  have ha := he.trans_le (le_avg hx)
  have hp : (0 : ℝ) < 0.001998 := by norm_num
  have hf : family a i = gate a i / avg (gate a) := by
    rw [gate_eq ha, gate_avg ha, family, div_div_div_cancel_right₀ ha.ne']
  rw [hf]
  exact (div_le_div_of_nonneg_right (gate_le a i) (hp.le.trans h)).trans
    (div_le_div_of_nonneg_left zero_le_one hp h)

end Compass
