module

public import Compass.Jax.Orthogonalize
public import Compass.Jax.Factors
public import Compass.Gradient

/-! Real semantics of the traced packed Optax update. The mask selects the
participating experts. No assumption that positive participation implies a
nonzero gradient is made. 'packed' returns (additive delta, next momentum). -/

@[expose] public section
noncomputable section
namespace Compass.Jax
open NS Matrix

variable {E : Type*} {m n : ℕ}

def masked (active : E → Bool) (G : E → Mat m n) (e : E) : Mat m n :=
  Matrix.of fun i j => if active e then G e i j else 0

def next (k : Constants) (active : E → Bool) (G M : E → Mat m n) (e : E) : Mat m n :=
  Matrix.of fun i j => if active e then k.beta * M e i j + masked active G e i j else M e i j

def inputs (k : Constants) (active : E → Bool) (G M : E → Mat m n) (e : E) : Mat m n :=
  masked active G e + k.beta • next k active G M e

theorem masked_eq (active : E → Bool) (G : E → Mat m n) (e : Active active) :
    masked active G e.val = G e.val := by
  ext i j
  simp [masked, e.property]

theorem next_eq (k : Constants) (active : E → Bool) (G M : E → Mat m n) (e : Active active) :
    next k active G M e.val = Muon.buffer k.beta (G e.val) (M e.val) := by
  ext i j
  simp [next, masked_eq, Muon.buffer, e.property]

theorem inputs_eq (k : Constants) (active : E → Bool) (G M : E → Mat m n) (e : Active active) :
    inputs k active G M e.val = Muon.source k.beta (G e.val) (M e.val) := by
  rw [inputs, next_eq, masked_eq]
  rfl

variable [Fintype E]

theorem momentum_eq (k : Constants) (G M P : E → Mat m n) (active : E → Bool) (lr l : ℝ) :
    (packed k G M P active lr l).2 = next k active G M := rfl

theorem packed_inactive (k : Constants) (G M P : E → Mat m n) (active : E → Bool)
    (lr l : ℝ) (e : E) (h : active e = false) :
    (packed k G M P active lr l).1 e = 0 ∧ (packed k G M P active lr l).2 e = M e := by
  constructor
  · ext i j
    simp only [packed, Matrix.of_apply, h, Bool.false_eq_true, ↓reduceIte, add_zero, mul_zero,
      Matrix.zero_apply]
  · rw [momentum_eq]
    ext i j
    simp [next, h]

theorem packed_entry (k : Constants) (G M P : E → Mat m n) (active : E → Bool)
    (lr l : ℝ) (e : Active active) :
    let O := orth k (inputs k active G M)
    let f := factors k O (masked active G) active l
    (packed k G M P active lr l).1 e.val =
      (-lr) • (((k.shapeScale * f.1 e.val) * f.2 e.val) • O e.val + k.decay • P e.val) := by
  intro O f
  ext i j
  change -lr * ((if active e.val then
    O e.val i j * f.2 e.val * f.1 e.val * k.shapeScale else 0) +
    (if active e.val then k.decay * P e.val i j else 0)) = _
  rw [ite_eq_left e.property, ite_eq_left e.property]
  simp only [Matrix.smul_apply, Matrix.add_apply, smul_eq_mul]
  ring

/-- The paper direction restricted to the active subfamily. -/
def proposal (k : Constants) (τ : ℝ) (active : E → Bool) (l : ℝ) (G M : E → Mat m n) :=
  compass k.shapeScale τ (clip l) k.cosEps k.scoreEps
    (fun e : Active active => Muon.direction 5 k.nsEps k.beta (G e.val) (M e.val))
    (routed active G)

theorem packed_active {k : Constants} (hk : Quintic k) (he : 0 < k.scoreEps)
    {τ : ℝ} (ht : 0 ≤ τ) (hf : k.floorSq = τ ^ 2) (G M P : E → Mat m n) (active : E → Bool)
    (hc : (Fintype.card (Active active) : ℝ) * k.scoreEps ≤ 1) (lr l : ℝ) (e : Active active) :
    block ((packed k G M P active lr l).1 e.val) =
      (-lr) • (proposal k τ active l G M e + k.decay • block (P e.val)) ∧
    (packed k G M P active lr l).2 e.val = Muon.buffer k.beta (G e.val) (M e.val) := by
  let O := orth k (inputs k active G M)
  have hO : routed active O = fun d : Active active =>
      Muon.direction 5 k.nsEps k.beta (G d.val) (M d.val) := by
    funext d
    unfold routed O
    rw [orth_eq hk, inputs_eq]
    rfl
  have hG : routed active (masked active G) = routed active G := by
    funext d
    unfold routed
    rw [masked_eq]
  refine ⟨?_, by rw [momentum_eq, next_eq]⟩
  rw [packed_entry k G M P active lr l e]
  rw [block_smul, block_add, block_smul, block_smul, factors_family he _ _ _ hc,
    factors_radius ht hf, hG]
  unfold proposal
  rw [← hO, compass, update, phi_eq, smul_smul]
  rfl

theorem schedule (lr peak : ℝ) :
    scheduledStrength lr peak = lr / peak ∧ constantStrength = 1 := ⟨rfl, rfl⟩

/-- The emitted default coefficients and constants satisfy the hypotheses. -/
theorem packed_nominal (G M P : E → Mat m n) (active : E → Bool)
    (hc : Fintype.card (Active active) ≤ 1000000) (lr l : ℝ) (e : Active active) :
    let k := nominal m n
    block ((packed k G M P active lr l).1 e.val) =
      (-lr) • (proposal k 0.000000000000001 active l G M e + (0.01 : ℝ) • block (P e.val)) ∧
    (packed k G M P active lr l).2 e.val = Muon.buffer 0.95 (G e.val) (M e.val) :=
  packed_active (τ := 0.000000000000001) (nominal_quintic m n)
    (by norm_num [nominal]) (by norm_num) (nominal_floor m n)
    G M P active (nominal_count hc m n) lr l e

end Compass.Jax
