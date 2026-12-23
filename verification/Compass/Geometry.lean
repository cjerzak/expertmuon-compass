module

public import Compass.Stability
public import Compass.Spectrum

/-! Consequences of using just one radius per expert. These statements
concern the proposed direction, before the decay term and descent sign. -/

@[expose] public section
noncomputable section
namespace Compass
open Matrix NS
open scoped RealInnerProductSpace Matrix.Norms.Frobenius

variable {E : Type*} [Fintype E] [Nonempty E] {m n : ℕ}

/-- Negative alignment gives an exact factor, small only relative to the
mean capped score. In particular a family of all such scores has factor one. -/
theorem negative_alignment {G O : E → Block (Fin m) (Fin n)} {ζ : ℝ}
    (hζ : 0 < ζ) (ε : ℝ) (e : E) (h : ⟪O e, G e⟫ ≤ 0) :
    family (matrixScores ζ ε O G) e = ε / mass (matrixScores ζ ε O G) := by
  have he : matrixScores ζ ε O G e = ε := nonpositive_score hζ ε h
  have hm : ε ≤ avg (matrixScores ζ ε O G) := le_avg fun _ => score_ge _ _ _ _
  rw [family, capped, he, min_eq_left hm]

theorem all_negative {G O : E → Block (Fin m) (Fin n)} {ζ ε : ℝ}
    (hζ : 0 < ζ) (he : 0 < ε) (h : ∀ e, ⟪O e, G e⟫ ≤ 0) (e : E) :
    family (matrixScores ζ ε O G) e = 1 := by
  have hall : matrixScores ζ ε O G = fun _ => ε := funext fun i => nonpositive_score hζ ε (h i)
  rw [hall]
  unfold family mass capped
  simp [he.ne']

def fraction (S : Finset E) : ℝ := S.card / (Fintype.card E : ℝ)

/-- If a fraction q of the scores are at least ε + d, their contribution
survives both averaging and capping. The factor q appears twice. -/
theorem mass_of_subset {x : E → ℝ} {ε d : ℝ} (hx : ∀ i, ε ≤ x i) (hd : 0 ≤ d)
    (S : Finset E) (hS : ∀ i ∈ S, ε + d ≤ x i) :
    ε + d * fraction S ^ 2 ≤ mass x := by
  classical
  let w := fun i => if i ∈ S then (1 : ℝ) else 0
  have hw : avg w = fraction S := by simp [avg, w, fraction]
  have hq : fraction S ∈ Set.Icc (0 : ℝ) 1 := by
    rw [← hw]
    exact ⟨avg_nonneg fun i => by simp [w]; split <;> simp,
      avg_le fun i => by simp [w]; split <;> simp⟩
  have h (i) : ε + d * w i ≤ x i := by
    by_cases hi : i ∈ S
    · simpa [w, hi] using hS i hi
    · simpa [w, hi] using hx i
  have hm := avg_mono h
  rw [avg_add, avg_const, avg_mul, hw] at hm
  have hc (i) : ε + (d * fraction S) * w i ≤ capped x i := by
    by_cases hi : i ∈ S
    · simp only [w, hi, ↓reduceIte, mul_one]
      exact le_min ((add_le_add_right (mul_le_of_le_one_right hd hq.2) ε).trans (hS i hi)) hm
    · simp only [w, hi, ↓reduceIte, mul_zero, add_zero]
      exact capped_ge hx i
  have hu := avg_mono hc
  rw [avg_add, avg_const, avg_mul, hw, mul_assoc, ← sq] at hu
  exact hu

/-- Quantitative attenuation for nonpositive alignment. This concerns the
proposed direction before decoupled decay. S can be any subset of peers. -/
theorem attenuation [NeZero m] {G O : E → Block (Fin m) (Fin n)} {s τ l ζ ε d : ℝ}
    (hs : 0 ≤ s) (hl : l ∈ Set.Icc (0 : ℝ) 1) (hζ : 0 < ζ) (he : 0 < ε) (hd : 0 ≤ d)
    (e : E) (h : ⟪O e, G e⟫ ≤ 0) (S : Finset E)
    (hS : ∀ i ∈ S, ε + d ≤ matrixScores ζ ε O G i) :
    let u := ε / (ε + d * fraction S ^ 2)
    family (matrixScores ζ ε O G) e ≤ u ∧
      ‖compass s τ l ζ ε O G e‖ ≤ (s * u) * ‖O e‖ := by
  intro u
  have hx (i) : ε ≤ matrixScores ζ ε O G i := score_ge _ _ _ _
  have hc : family (matrixScores ζ ε O G) e ≤ u := by
    rw [negative_alignment hζ ε e h]
    exact div_le_div_of_nonneg_left he.le (by positivity) (mass_of_subset hx hd S hS)
  refine ⟨hc, ?_⟩
  rw [compass, update, norm_smul, Real.norm_of_nonneg (mul_nonneg hs (family_pos he hx e).le)]
  exact mul_le_mul (mul_le_mul_of_nonneg_left hc hs)
    (phi_bound τ (weight_in_unit he (fun i => score_ge _ _ _ _) hl) (O e))
    (norm_nonneg _) (mul_nonneg hs ((family_pos he hx e).le.trans hc))

theorem scale_svd {X U : Mat m n} {d : Fin n → ℝ} {V : Mat n n}
    (h : SciLean.LinearAlgebra.IsSVD X U d V) {c : ℝ} (hc : 0 < c) :
    SciLean.LinearAlgebra.IsSVD (c • X) U (fun i => c * d i) V := by
  refine ⟨?_, h.orthogonal, fun i => mul_nonneg hc.le (h.nonneg i),
    fun _ _ hij => mul_le_mul_of_nonneg_left (h.antitone hij) hc.le, ?_⟩
  · rw [h.eq, ← Matrix.smul_mul, ← Matrix.mul_smul, ← diagonal_smul]
    rfl
  · exact fun i j hi hj => h.orthonormal i j (pos_of_mul_pos_right hi hc.le)
      (pos_of_mul_pos_right hj hc.le)

theorem scale_singular {c : ℝ} (hc : 0 < c) (X : Mat m n) (i : Fin n) :
    singular (c • X) i = c * singular X i := by
  obtain ⟨_, _, h⟩ := SciLean.Theory.LinearAlgebra.SVD.exists_isSVD X
  exact (SciLean.Theory.LinearAlgebra.SVD.sigma_eq_singularValues (scale_svd h hc) i).symm

theorem singular_ratio {c : ℝ} (hc : 0 < c) (X : Mat m n) (i j : Fin n) :
    singular (c • X) i / singular (c • X) j = singular X i / singular X j := by
  rw [scale_singular hc, scale_singular hc, mul_div_mul_left _ _ hc.ne']

/-- Every actual expert direction is a positive rescaling of the proposed
matrix. This includes the zero matrix and directions below the floor. -/
theorem geometry [NeZero m] {s τ l ζ ε : ℝ} (hs : 0 < s) (he : 0 < ε)
    (hl : l ∈ Set.Icc (0 : ℝ) 1) (O : E → Mat m n) (G : E → Block (Fin m) (Fin n)) (e : E) :
    let X := fun i => block (O i)
    let Y := compass s τ l ζ ε X G e
    ∃ c : ℝ, 0 < c ∧ Y = block (c • O e) ∧
      ‖Y‖⁻¹ • Y = ‖X e‖⁻¹ • X e ∧
      (∀ i j, singular (c • O e) i / singular (c • O e) j =
        singular (O e) i / singular (O e) j) ∧
      (∀ U d V, SciLean.LinearAlgebra.IsSVD (O e) U d V →
        SciLean.LinearAlgebra.IsSVD (c • O e) U (fun i => c * d i) V) := by
  intro X Y
  let a := matrixScores ζ ε X G
  let b := rowScores ζ ε X G e
  let c := s * family a e * radius τ (weight l b) (X e)
  have ha (i) : ε ≤ a i := score_ge _ _ _ _
  have hb (i) : ε ≤ b i := score_ge _ _ _ _
  have hc : 0 < c := mul_pos (mul_pos hs (family_pos he ha e))
    (radius_pos τ (fun i => (weight_range he hb hl i).1) _)
  have hY : Y = c • X e := by
    unfold Y compass update
    rw [phi_eq, smul_smul]
  exact ⟨c, hc, hY, by rw [hY]; exact direction_preserved hc _,
    singular_ratio hc (O e), fun _ _ _ h => scale_svd h hc⟩

end Compass
