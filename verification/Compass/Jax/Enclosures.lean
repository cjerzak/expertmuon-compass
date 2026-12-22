module

public import Compass.Enclosure
public import Compass.Optimal
public import Compass.Sharpness
public import Compass.Jax.Packed
public import Compass.Jax.GateSamples

/-! An active 1×1 matrix, gradient 1, previous buffer 0, parameter 1,
learning rate 1/8 and peak 1/4. The numerical bounds below concern the
real trace at the exact input values. IEEE.lean handles observed words. -/

@[expose] public section
noncomputable section
namespace Compass.Jax.Samples
open NS
open scoped Matrix.Norms.Frobenius

def y : ℝ := p^[5] (1.95 / (1.95 + 0.0000001))

theorem y_interval : |y - 0.69643646223229| ≤ 0.000000001 := by
  have h0 : Near (1.95 / (1.95 + 0.0000001)) 0.99999994871795 0.00000000000001 := by
    norm_num [Near, abs_le]
  have h1 := advance h0 0.70100003707694 0.0000000000001 (by norm_num) (by norm_num [p, abs_le])
  have h2 := advance h1 1.11362017413820 0.000000000001 (by norm_num) (by norm_num [p, abs_le])
  have h3 := advance h2 0.72070589483579 0.00000000001 (by norm_num) (by norm_num [p, abs_le])
  have h4 := advance h3 1.08997427070097 0.0000000001 (by norm_num) (by norm_num [p, abs_le])
  have h5 := advance h4 0.69643646223229 0.000000001 (by norm_num) (by norm_num [p, abs_le])
  exact h5.2

private theorem singleton_family {I : Type*} [Fintype I] [Subsingleton I] (x : I → ℝ)
    (i : I) (h : 0 < x i) : family x i = 1 := by
  let _ : Nonempty I := ⟨i⟩
  have he : x = fun _ => x i := funext fun j => congrArg x (Subsingleton.elim j i)
  rw [he]
  unfold family mass capped
  simp [h.ne']

private theorem singleton_rows (x : Fin 1 → ℝ) (h : 0 < x 0) (l : ℝ) :
    weight l x = fun _ => 1 := by
  have he : x = fun _ => x 0 := funext fun j => congrArg x (Subsingleton.elim j 0)
  rw [he]
  funext i
  simp [weight, gate, h.ne']

abbrev oneActive : Fin 1 → Bool := ![true]

theorem singleton_factors (O G : Fin 1 → Mat 1 1) (l : ℝ)
    (hy : 0.000000000000001 ≤ ‖O 0‖) :
    let f := factors (nominal 1 1) O G oneActive l
    f.1 0 = 1 ∧ f.2 0 = 1 := by
  let e : Active oneActive := ⟨0, rfl⟩
  let k := nominal 1 1
  have he : 0 < k.scoreEps := by norm_num [k, nominal]
  have hc : Fintype.card (Active oneActive) ≤ 1000000 :=
    (Fintype.card_subtype_le _).trans (by simp)
  have ht : (0 : ℝ) ≤ 0.000000000000001 := by norm_num
  intro f
  constructor
  · exact (factors_family he O G oneActive (nominal_count hc 1 1) l e).trans
      (singleton_family _ e (he.trans_le (score_ge _ _ _ _)))
  · refine (factors_radius ht (nominal_floor 1 1) O G oneActive l e).trans ?_
    let b := rowScores k.cosEps k.scoreEps (routed oneActive O) (routed oneActive G) e
    have hb : 0 < b 0 := he.trans_le (score_ge k.cosEps k.scoreEps
      (row (routed oneActive O e) 0) (row (routed oneActive G e) 0))
    rw [singleton_rows b hb, routed, radius,
      rows_one, norm_block]
    change (if ‖O 0‖ = 0 then 1 else ‖O 0‖ / max ‖O 0‖ 0.000000000000001) = 1
    rw [max_eq_left hy, ite_eq_right (ne_of_gt ((by norm_num : (0 : ℝ) < 0.000000000000001).trans_le hy)),
      div_self (ne_of_gt ((by norm_num : (0 : ℝ) < 0.000000000000001).trans_le hy))]

theorem step_eq : step.1 0 0 0 = -(1 / 8) * (0.2 * y + 0.01) := by
  let e : Active oneActive := ⟨0, rfl⟩
  let k := nominal 1 1
  let G := fun _ : Fin 1 => scalar 1
  let M := fun _ : Fin 1 => scalar 0
  let l := scheduledStrength (1 / 8) (1 / 4)
  let O := orth k (inputs k oneActive G M)
  have ho : O 0 = scalar y := by
    change orth k (inputs k oneActive G M) e.val = _
    have hi : inputs k oneActive G M e.val = scalar 1.95 := by
      rw [inputs_eq]
      ext i j
      norm_num [Muon.source, Muon.buffer, G, M, scalar, k, nominal]
    rw [orth_eq (nominal_quintic 1 1), hi, scalar_run, abs_of_pos (by norm_num)]
    rfl
  have hy : 0.000000000000001 ≤ ‖O 0‖ := by
    rw [ho, scalar_norm]
    refine le_trans ?_ (le_abs_self _)
    have h := (abs_le.mp y_interval).1
    norm_num at h ⊢
    linarith
  obtain ⟨hc, hr⟩ := singleton_factors O (masked oneActive G) l hy
  have he := packed_entry k G M G oneActive (1/8) l e
  change (packed k G M G oneActive (1/8) l).1 e.val 0 0 = _
  rw [he]
  change ((-(1/8) : ℝ) •
    (((k.shapeScale * (factors k O (masked oneActive G) oneActive l).1 0) *
      (factors k O (masked oneActive G) oneActive l).2 0) • O 0 + k.decay • G 0)) 0 0 = _
  rw [show (factors k O (masked oneActive G) oneActive l).1 0 = 1 from hc,
    show (factors k O (masked oneActive G) oneActive l).2 0 = 1 from hr, ho]
  norm_num [k, nominal, G, scalar]

theorem step_0 : |step.1 0 0 0 - (-0.01866091156)| ≤ 0.0000000001 := by
  rw [step_eq]
  have h := abs_le.mp y_interval
  norm_num [abs_le] at h ⊢
  constructor <;> linarith

theorem step_1 : |step.2 0 0 0 - 1| ≤ 0 := by
  norm_num [step, momentum_eq, next, masked, nominal]

end Compass.Jax.Samples
