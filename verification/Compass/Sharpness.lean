module

public import Compass.Stability

/-! The improvement from 3 to 2 is best possible for the floored radius map.
On a unit ray the map for h = 1 is a ↦ a² / τ between zero and τ. -/

@[expose] public section
noncomputable section
namespace Compass
variable {R C : Type*} [Fintype R] [Fintype C]

omit [Fintype R] [Fintype C] in
@[simp] theorem rows_one (X : Block R C) : rows (fun _ => 1) X = X := by
  ext p
  exact one_mul _

theorem phi_on_ray {X : Block R C} (hx : ‖X‖ = 1) {t : ℝ} (ht : 0 ≤ t)
    {τ : ℝ} (ht' : t ≤ τ) :
    phi τ (fun _ => 1) (t • X) = (t ^ 2 / τ) • X := by
  have hr : ‖t • X‖ = t := by rw [norm_smul, Real.norm_of_nonneg ht, hx, mul_one]
  rw [phi, rows_one, unitAt, hr, max_eq_right ht', smul_smul, smul_smul]
  congr 1
  ring

theorem sharp_on_ray {τ L : ℝ} (ht : 0 < τ) (hL : L < 2) {X : Block R C} (hx : ‖X‖ = 1) :
    ∃ A B : Block R C, L * ‖A - B‖ <
      ‖phi τ (fun _ => 1) A - phi τ (fun _ => 1) B‖ := by
  let t : ℝ := max 0 (L / 2)
  have ht0 : 0 ≤ t := le_max_left _ _
  have ht1 : t < 1 := max_lt zero_lt_one (by linarith)
  have htL : L < 1 + t := by
    have : L / 2 ≤ t := le_max_right _ _
    linarith
  have hp : t * τ < τ := mul_lt_of_lt_one_left ht ht1
  refine ⟨τ • X, (t * τ) • X, ?_⟩
  rw [phi_on_ray hx ht.le le_rfl, phi_on_ray hx (mul_nonneg ht0 ht.le) hp.le,
    ← sub_smul, ← sub_smul, norm_smul, norm_smul, hx, mul_one, mul_one,
    Real.norm_of_nonneg (sub_nonneg.mpr hp.le), Real.norm_eq_abs]
  refine lt_of_lt_of_le ?_ (le_abs_self _)
  calc
    _ < (1 + t) * (τ - t * τ) := mul_lt_mul_of_pos_right htL (sub_pos.mpr hp)
    _ = _ := by field_simp; ring

/-- The one-row, one-column case alone rules out every L < 2. -/
theorem radius_sharp {τ L : ℝ} (ht : 0 < τ) (hL : L < 2) :
    ∃ A B : Block (Fin 1) (Fin 1), L * ‖A - B‖ <
      ‖phi τ (fun _ => 1) A - phi τ (fun _ => 1) B‖ := by
  let X : Block (Fin 1) (Fin 1) := WithLp.toLp 2 (fun _ => (1 : ℝ))
  have hx : ‖X‖ = 1 := by
    apply (sq_eq_sq₀ (norm_nonneg _) zero_le_one).mp
    simp [EuclideanSpace.real_norm_sq_eq, X]
  exact sharp_on_ray ht hL hx

@[simp] theorem high_const {E : Type*} [Fintype E] [Nonempty E] (c : ℝ) :
    high (fun _ : E => c) = c := by
  obtain ⟨e⟩ := ‹Nonempty E›
  exact le_antisymm (high_le fun _ => le_rfl) (le_high (fun _ => c) e)

/-- The improvement is sharp even with genuine alignment scores and one expert.
Both gradients vanish, so both score differences are zero. The precomputed
directions are free inputs, as in the perturbation theorem. -/
theorem compass_sharp {τ L s ζ ε l : ℝ} (ht : 0 < τ) (hL : L < 2) (hs : 0 < s) (he : 0 < ε) :
    ∃ O O' : Fin 1 → Block (Fin 1) (Fin 1),
      deltaA (matrixScores ζ ε O 0) (matrixScores ζ ε O' 0) = 0 ∧
      deltaB (rowScores ζ ε O 0) (rowScores ζ ε O' 0) = 0 ∧
      s * (L * deltaO O O') <
        avg (fun e => ‖compass s τ l ζ ε O 0 e - compass s τ l ζ ε O' 0 e‖) := by
  obtain ⟨A, B, h⟩ := radius_sharp ht hL
  refine ⟨fun _ => A, fun _ => B, ?_⟩
  have hweight : weight l (fun _ : Fin 1 => ε) = fun _ => 1 := by
    funext i
    simp [weight, gate, he.ne']
  have hz (i : Fin 1) : row (0 : Block (Fin 1) (Fin 1)) i = 0 := by ext; simp
  have hf (i : Fin 1) : family (fun _ : Fin 1 => ε) i = 1 := by
    unfold family mass capped
    simp [he.ne']
  unfold compass update matrixScores rowScores
  simp [deltaA, deltaB, deltaO, score, cosine, hz, hweight, hf, ← smul_sub, norm_smul,
    Real.norm_of_nonneg hs.le]
  exact mul_lt_mul_of_pos_left h hs

end Compass
