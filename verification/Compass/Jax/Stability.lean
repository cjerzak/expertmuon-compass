module

public import Compass.Jax.Packed

/-! The final perturbation estimate for the additive parameters returned
by the lifted JAX trace. Same mask, momentum, parameters and step schedule.
The weight decay contribution cancels exactly. -/

@[expose] public section
noncomputable section
namespace Compass.Jax
open NS
open scoped Matrix.Norms.Frobenius

variable {E : Type*} [Fintype E] {m n : ℕ} [NeZero m]

theorem packed_stability (G G' M P : E → Mat m n) (active : E → Bool)
    [Nonempty (Active active)] (hc : Fintype.card (Active active) ≤ 1000000) (lr l : ℝ) :
    let k := nominal m n
    let Δ := (packed k G M P active lr l).1
    let Δ' := (packed k G' M P active lr l).1
    avg (fun e : Active active => ‖Δ e.val - Δ' e.val‖) ≤
      |lr| * Muon.budget 5 k.shapeScale (clip l) k.nsEps k.beta k.cosEps k.scoreEps
        (select active G) (select active G') (select active M) := by
  intro k Δ Δ'
  let V := proposal k 0.000000000000001 active l G M
  let V' := proposal k 0.000000000000001 active l G' M
  have hδ (e : Active active) : ‖Δ e.val - Δ' e.val‖ = |lr| * ‖V e - V' e‖ := by
    rw [← norm_block, block_sub]
    unfold Δ Δ' k
    rw [(packed_nominal G M P active hc lr l e).1, (packed_nominal G' M P active hc lr l e).1,
      ← smul_sub, add_sub_add_right_eq_sub, norm_smul, Real.norm_eq_abs, abs_neg]
  simp_rw [hδ]
  rw [avg_mul]
  apply mul_le_mul_of_nonneg_left _ (abs_nonneg _)
  exact Muon.gradient_bound 5 (τ := 0.000000000000001) (s := k.shapeScale) (ξ := k.nsEps)
    (β := k.beta) (ζ := k.cosEps) (ε := k.scoreEps)
    (by unfold k nominal; positivity) (clip_range l) (by norm_num [k, nominal])
    (by norm_num [k, nominal]) (by norm_num [k, nominal]) (by norm_num [k, nominal])
    (select active G) (select active G') (select active M)

end Compass.Jax
