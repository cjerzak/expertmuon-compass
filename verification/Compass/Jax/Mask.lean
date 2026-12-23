module

public import Compass.Stability
public import Compass.GateMean
public import Compass.Norms

/-! Mean over exactly the routed experts. A routed zero gradient counts.
An empty mask is handled separately by the output selection. -/

@[expose] public section
noncomputable section
namespace Compass.Jax
open scoped RealInnerProductSpace

variable {E : Type*}

abbrev Active (active : E → Bool) := {e : E // active e = true}

def select {H : Type*} (active : E → Bool) (x : E → H) (e : Active active) : H := x e.val

variable [Fintype E]

def maskedMean (active : E → Bool) (x : E → ℝ) : ℝ :=
  (∑ e, if active e then x e else 0) / max 1 (∑ e, if active e then (1 : ℝ) else 0)

theorem sum_mask (active : E → Bool) (x : E → ℝ) :
    (∑ e, if active e then x e else 0) = ∑ e : Active active, x e.val := by
  rw [← Finset.sum_filter]
  exact Finset.sum_subtype _ (fun _ => by simp) x

theorem count_mask (active : E → Bool) :
    (∑ e, if active e then (1 : ℝ) else 0) = (Fintype.card (Active active) : ℝ) := by
  rw [sum_mask active (fun _ => 1)]
  simp

theorem maskedMean_eq (active : E → Bool) [Nonempty (Active active)] (x : E → ℝ) :
    maskedMean active x = avg (select active x) := by
  have h : (1 : ℝ) ≤ Fintype.card (Active active) := by
    exact_mod_cast (Nat.succ_le_of_lt (Fintype.card_pos (α := Active active)))
  rw [maskedMean, sum_mask, count_mask, max_eq_right h]
  rfl

theorem masked_family {active : E → Bool} {x : E → ℝ} {ε : ℝ}
    (he : 0 < ε) (hx : ∀ i, ε ≤ x i)
    (hc : (Fintype.card (Active active) : ℝ) * ε ≤ 1 ∨ (ε ≤ 0.8 ∧ ∀ i, x i ≤ 1 + ε))
    (e : Active active) :
    let v := fun j => min 1 (x j / max ε (maskedMean active x))
    v e.val / max ε (maskedMean active v) = family (select active x) e := by
  let _ : Nonempty (Active active) := ⟨e⟩
  have hh : ∀ i, ε ≤ select active x i := fun i => hx i.val
  dsimp only
  rw [maskedMean_eq, maskedMean_eq]
  apply family_clamps he hh _ e
  rcases hc with count | ⟨hs, hu⟩
  · exact gate_avg_floor he hh count
  · exact gate_mean_floor he hh (fun i => hu i.val) hs

def clip (l : ℝ) := min 1 (max 0 l)

theorem clip_range (l : ℝ) : clip l ∈ Set.Icc (0 : ℝ) 1 :=
  ⟨le_min zero_le_one (le_max_left _ _), min_le_left _ _⟩

theorem clip_eq {l : ℝ} (h : l ∈ Set.Icc (0 : ℝ) 1) : clip l = l := by
  rw [clip, max_eq_right h.1, min_eq_right h.2]

variable {m n : ℕ}

theorem dot_eq (X Y : Matrix (Fin m) (Fin n) ℝ) :
    (∑ i, ∑ j, X i j * Y i j) = ⟪block X, block Y⟫ := by
  simp [PiLp.inner_apply, Fintype.sum_prod_type, mul_comm]

theorem dot_row (X Y : Matrix (Fin m) (Fin n) ℝ) (i : Fin m) :
    (∑ j, X i j * Y i j) = ⟪row (block X) i, row (block Y) i⟫ := by
  simp [PiLp.inner_apply, mul_comm]

theorem energy_row (X : Matrix (Fin m) (Fin n) ℝ) (i : Fin m) :
    (∑ j, X i j * X i j) = ‖row (block X) i‖ ^ 2 := by
  rw [dot_row, real_inner_self_eq_norm_sq]

theorem energy_eq (X : Matrix (Fin m) (Fin n) ℝ) :
    (∑ i, ∑ j, X i j * X i j) = ‖block X‖ ^ 2 := by
  rw [dot_eq, real_inner_self_eq_norm_sq]

end Compass.Jax
