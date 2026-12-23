module

public import Compass.Jax.Generated
public import Compass.Jax.Mask

/-! Correctness of the lifted public compass_factors graph. Inputs may be
zero, and inactive entries are independent of every factor returned. -/

@[expose] public section
noncomputable section
namespace Compass.Jax
open NS

variable {E : Type*} [Fintype E] {m n : ℕ}

def routed (active : E → Bool) (X : E → Mat m n) (e : Active active) := block (X e.val)

theorem score_matrix_eq (ζ ε : ℝ) (X Y : Mat m n) :
    max 0 ((∑ i, ∑ j, X i j * Y i j) /
      (Real.sqrt (∑ i, ∑ j, X i j * X i j) *
        Real.sqrt (∑ i, ∑ j, Y i j * Y i j) + ζ)) + ε =
      score ζ ε (block X) (block Y) := by
  rw [energy_eq, energy_eq, dot_eq, Real.sqrt_sq (norm_nonneg _), Real.sqrt_sq (norm_nonneg _)]
  rfl

/-- Two sufficient conditions for the second family clamp to be inactive.
The first is the paper's count condition. For the nominal optimizer the
score range alone suffices, regardless of the number of active experts. -/
def ClampCondition (active : E → Bool) (k : Constants) :=
  (Fintype.card (Active active) : ℝ) * k.scoreEps ≤ 1 ∨ (k.scoreEps ≤ 0.8 ∧ 0 < k.cosEps)

theorem nominal_clamp (active : E → Bool) (m n : ℕ) :
    ClampCondition active (nominal m n) := Or.inr (by norm_num [nominal])

theorem factors_family {k : Constants} (he : 0 < k.scoreEps)
    (O G : E → Mat m n) (active : E → Bool)
    (hc : ClampCondition active k)
    (l : ℝ) (e : Active active) :
    (factors k O G active l).1 e.val =
      family (matrixScores k.cosEps k.scoreEps (routed active O) (routed active G)) e := by
  simp only [factors, e.property, ↓reduceIte, score_matrix_eq]
  exact masked_family (x := fun i => score k.cosEps k.scoreEps (block (O i)) (block (G i)))
    he (fun _ => score_ge _ _ _ _) (hc.imp_right fun h =>
      ⟨h.1, fun _ => (score_lt h.2 _ _ _).le⟩) e

theorem factors_radius {k : Constants} {τ : ℝ} (ht : 0 ≤ τ) (hf : k.floorSq = τ ^ 2)
    (O G : E → Mat m n) (active : E → Bool) (l : ℝ) (e : Active active) :
    (factors k O G active l).2 e.val =
      radius τ (weight (clip l)
        (rowScores k.cosEps k.scoreEps (routed active O) (routed active G) e))
        (routed active O e) := by
  rw [← radius_energy ht]
  simp only [factors, e.property, true_and, energy_row, ← energy,
    dot_row, Real.sqrt_sq (norm_nonneg _), hf]
  rw [max_comm (τ ^ 2)]
  simp only [energyRadius, weight, gate, avg, Fintype.card_fin, rowScores, score,
    cosine, routed, clip, ← sq]

/-- No active experts are required for this branch. -/
theorem factors_inactive (k : Constants) (O G : E → Mat m n)
    (active : E → Bool) (l : ℝ) (e : E) (h : active e = false) :
    (factors k O G active l).1 e = 1 ∧ (factors k O G active l).2 e = 1 := by
  simp only [factors, h, Bool.false_eq_true, false_and, ↓reduceIte, and_self]

theorem factors_zero (k : Constants) (O G : E → Mat m n)
    (active : E → Bool) (l : ℝ) (e : E) (h : O e = 0) :
    (factors k O G active l).2 e = 1 := by
  simp [factors, h]

/-- The mean is over active entries. Including inactive unit factors in
a sum would conceal the distinction between routing and a zero gradient. -/
theorem factors_mean {k : Constants} (he : 0 < k.scoreEps)
    (O G : E → Mat m n) (active : E → Bool) [Nonempty (Active active)]
    (hc : ClampCondition active k) (l : ℝ) :
    avg (fun e : Active active => (factors k O G active l).1 e.val) = 1 := by
  simp only [factors_family he O G active hc]
  exact family_avg he (fun _ => score_ge _ _ _ _)

theorem nominal_floor (m n : ℕ) : (nominal m n).floorSq = (0.000000000000001 : ℝ) ^ 2 := by
  norm_num [nominal]

end Compass.Jax
