module

public import Compass.Jax.Generated
public import Compass.TightBound

/-! Link the lifted scan, including the tall-matrix transpose, to the
verified Newton–Schulz map. -/

@[expose] public section
noncomputable section
namespace Compass.Jax
open NS Matrix
open scoped Matrix.Norms.Frobenius

variable {E : Type*} {m n : ℕ}

def Quintic (k : Constants) :=
  k.linear = 3.4445 ∧ k.cubic = -4.7750 ∧ k.quintic = 2.0315

theorem nominal_quintic (m n : ℕ) : Quintic (nominal m n) := ⟨rfl, rfl, rfl⟩

theorem iteration_eq {k : Constants} (h : Quintic k) :
    (iteration k : Mat m n → Mat m n) = NS.step := by
  funext X
  simp only [iteration, NS.step, h.1, h.2.1, h.2.2]

theorem sum_sq (X : Mat m n) : (∑ i, ∑ j, X i j * X i j) = ‖X‖ ^ 2 := by
  rw [frob_sq]
  simp only [sq]

theorem normalized_eq (X : Mat m n) (ξ : ℝ) :
    Matrix.of (fun i j => X i j / (Real.sqrt (∑ a, ∑ b, X a b * X a b) + ξ)) =
      NS.normalize ξ X := by
  rw [sum_sq X, Real.sqrt_sq (norm_nonneg _)]
  ext i j
  exact (inv_mul_eq_div _ _).symm

theorem orthWide_eq {k : Constants} (h : Quintic k) (source : E → Mat m n) (e : E) :
    orthWide k source e = NS.run 5 k.nsEps (source e) := by
  unfold orthWide
  dsimp only
  rw [iteration_eq h, normalized_eq]
  rfl

theorem orthTall_eq {k : Constants} (h : Quintic k) (source : E → Mat m n) (e : E) :
    orthTall k source e = NS.run 5 k.nsEps (source e) := by
  have hn : Matrix.of (fun j i => source e i j /
      (Real.sqrt (∑ a, ∑ b, source e a b * source e a b) + k.nsEps)) =
      NS.normalize k.nsEps (source e)ᵀ := by
    rw [← transpose_transpose (NS.normalize k.nsEps (source e)ᵀ)]
    rw [NS.normalize, frobenius_norm_transpose, transpose_smul, transpose_transpose]
    exact congrArg Matrix.transpose (normalized_eq (source e) k.nsEps)
  unfold orthTall
  dsimp only
  rw [iteration_eq h, hn]
  change (NS.run 5 k.nsEps (source e)ᵀ)ᵀ = _
  rw [NS.run_transpose, transpose_transpose]

theorem orth_eq {k : Constants} (h : Quintic k) (source : E → Mat m n) (e : E) :
    orth k source e = NS.run 5 k.nsEps (source e) := by
  unfold orth
  split
  · exact orthTall_eq h source e
  · exact orthWide_eq h source e

theorem orth_bound {k : Constants} (h : Quintic k) (hξ : 0 < k.nsEps)
    (X Y : E → Mat m n) (e : E) :
    ‖orth k X e - orth k Y e‖ ≤
      3.4445 ^ 5 * ‖X e - Y e‖ / denom k.nsEps ‖X e‖ ‖Y e‖ := by
  rw [orth_eq h, orth_eq h]
  exact tight_bound _ hξ _ _

end Compass.Jax
