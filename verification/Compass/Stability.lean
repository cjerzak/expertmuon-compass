module

public import Compass.AboveFloor

/-! The perturbation bound for one fixed nonempty family of active experts.
Scores may depend on the same gradient as the directions. No independence assumption
or regularity assumption on the map producing directions is needed. -/

@[expose] public section
noncomputable section
namespace Compass

section
variable {ι : Type*} [Fintype ι] [Nonempty ι]

def high (x : ι → ℝ) : ℝ := Finset.univ.sup' Finset.univ_nonempty x
def low (x : ι → ℝ) : ℝ := Finset.univ.inf' Finset.univ_nonempty x

theorem le_high (x : ι → ℝ) (i : ι) : x i ≤ high x :=
  Finset.le_sup' x (Finset.mem_univ i)

theorem high_le {x : ι → ℝ} {c : ℝ} (h : ∀ i, x i ≤ c) : high x ≤ c :=
  Finset.sup'_le _ _ (fun i _ => h i)

theorem high_nonneg {x : ι → ℝ} (h : ∀ i, 0 ≤ x i) : 0 ≤ high x := by
  obtain ⟨i⟩ := ‹Nonempty ι›
  exact (h i).trans (le_high x i)

theorem low_le (x : ι → ℝ) (i : ι) : low x ≤ x i :=
  Finset.inf'_le x (Finset.mem_univ i)

theorem le_low {x : ι → ℝ} {c : ℝ} (h : ∀ i, c ≤ x i) : c ≤ low x :=
  Finset.le_inf' _ _ (fun i _ => h i)

end

theorem scaled_error {H : Type*} [NormedAddCommGroup H] [NormedSpace ℝ H]
    {s c c' D M : ℝ} (hs : 0 ≤ s) (hc : 0 ≤ c) {x y : H}
    (hd : ‖x - y‖ ≤ D) (hm : ‖y‖ ≤ M) :
    ‖(s * c) • x - (s * c') • y‖ ≤ (s * D) * c + (s * M) * |c - c'| := by
  have hsplit : (s * c) • x - (s * c') • y =
      (s * c) • (x - y) + (s * (c - c')) • y := by
    rw [smul_sub, mul_sub, sub_smul]
    abel
  rw [hsplit]
  refine (norm_add_le _ _).trans ?_
  rw [norm_smul, norm_smul, Real.norm_of_nonneg (mul_nonneg hs hc),
    Real.norm_eq_abs, abs_mul, abs_of_nonneg hs]
  refine add_le_add ?_ ?_
  · exact (mul_le_mul_of_nonneg_left hd (mul_nonneg hs hc)).trans_eq (by ring)
  · exact (mul_le_mul_of_nonneg_left hm (mul_nonneg hs (abs_nonneg _))).trans_eq (by ring)

variable {E R C : Type*} [Fintype E] [Fintype R] [Fintype C]

/-- Unscaled alignment scores of matrices and rows. -/
def matrixScores (ζ ε : ℝ) (O G : E → Block R C) (e : E) := score ζ ε (O e) (G e)
def rowScores (ζ ε : ℝ) (O G : E → Block R C) (e : E) (i : R) :=
  score ζ ε (row (O e) i) (row (G e) i)

/-- Direction before learning rate, descent sign and decoupled weight decay. -/
def update (s τ l : ℝ) (a : E → ℝ) (b : E → R → ℝ) (O : E → Block R C) (e : E) :=
  (s * family a e) • phi τ (weight l (b e)) (O e)

def compass (s τ l ζ ε : ℝ) (O G : E → Block R C) :=
  update s τ l (matrixScores ζ ε O G) (rowScores ζ ε O G) O

variable [Nonempty E] [Nonempty R]

def deltaO (O O' : E → Block R C) := high fun e => ‖O e - O' e‖
def maximumNorm (O : E → Block R C) := high fun e => ‖O e‖
def deltaA (a a' : E → ℝ) := high fun e => |a e - a' e|
def deltaB (b b' : E → R → ℝ) := high fun e => high fun i => |b e i - b' e i|
def minMass (a a' : E → ℝ) := min (mass a) (mass a')
def minRowMean (b b' : E → R → ℝ) := low fun e => min (avg (b e)) (avg (b' e))

theorem weight_in_unit {x : R → ℝ} {ε l : ℝ} (he : 0 < ε)
    (hx : ∀ i, ε ≤ x i) (hl : l ∈ Set.Icc (0 : ℝ) 1) (i : R) :
    weight l x i ∈ Set.Icc (0 : ℝ) 1 :=
  ⟨(weight_range he hx hl i).1.le, (weight_range he hx hl i).2.2⟩

/-- A common radius bound for the pairs in this particular family. -/
def RadiusBound (τ L : ℝ) (O O' : E → Block R C) :=
  ∀ e (h : R → ℝ), (∀ i, h i ∈ Set.Icc (0 : ℝ) 1) →
    ‖phi τ h (O e) - phi τ h (O' e)‖ ≤ L * ‖O e - O' e‖

/-- A version with arbitrary upper and lower bounds, useful for composing estimates.
The index type E must be the same on both sides. -/
theorem stability_of_bounds {L s τ l ε A B M dO da db : ℝ}
    {a a' : E → ℝ} {b b' : E → R → ℝ} {O O' : E → Block R C}
    (hs : 0 ≤ s) (hl : l ∈ Set.Icc (0 : ℝ) 1) (he : 0 < ε)
    (ha : ∀ e, ε ≤ a e) (ha' : ∀ e, ε ≤ a' e)
    (hb : ∀ e i, ε ≤ b e i) (hb' : ∀ e i, ε ≤ b' e i)
    (hL : 0 ≤ L) (hφ : RadiusBound τ L O O')
    (hA : 0 < A) (hA' : A ≤ mass a) (hB : 0 < B) (hB' : ∀ e, B ≤ avg (b e))
    (hM : ∀ e, ‖O' e‖ ≤ M) (hO : ∀ e, ‖O e - O' e‖ ≤ dO)
    (hda : ∀ e, |a e - a' e| ≤ da) (hdb : ∀ e i, |b e i - b' e i| ≤ db) :
    avg (fun e => ‖update s τ l a b O e - update s τ l a' b' O' e‖) ≤
      s * (L * dO + 2 * M * da / A + 2 * l * M * db / B) := by
  obtain ⟨e₀⟩ := ‹Nonempty E›
  obtain ⟨i₀⟩ := ‹Nonempty R›
  have hm : 0 ≤ M := (norm_nonneg _).trans (hM e₀)
  have hd : 0 ≤ db := (abs_nonneg _).trans (hdb e₀ i₀)
  have hn : 0 ≤ 2 * l * db / B :=
    div_nonneg (mul_nonneg (mul_nonneg (by norm_num) hl.1) hd) hB.le
  let D := L * dO + (2 * l * db / B) * M
  have hpoint : ∀ e, ‖update s τ l a b O e - update s τ l a' b' O' e‖ ≤
      (s * D) * family a e + (s * M) * |family a e - family a' e| := by
    intro e
    apply scaled_error hs (family_pos he ha e).le
    · have hrow := weight_error he (hb' e) hl.1 hB (hB' e) (hdb e)
      exact (norm_sub_le_norm_sub_add_norm_sub _ (phi τ (weight l (b e)) (O' e)) _).trans
        (add_le_add ((hφ e _ (weight_in_unit he (hb e) hl)).trans
          (mul_le_mul_of_nonneg_left (hO e) hL))
          ((phi_weight_error τ hn hrow (O' e)).trans (mul_le_mul_of_nonneg_left (hM e) hn)))
    · exact (phi_bound τ (weight_in_unit he (hb' e) hl) (O' e)).trans (hM e)
  refine (avg_mono hpoint).trans ?_
  rw [avg_add, avg_mul, avg_mul, family_avg he ha]
  have hc := family_error_avg he ha' hA hA' hda
  refine (add_le_add (le_refl (s * D * 1))
    (mul_le_mul_of_nonneg_left hc (mul_nonneg hs hm))).trans_eq ?_
  dsimp [D]
  ring

/-- The stronger bound with the actual finite maxima and minima, for generic scores. -/
theorem stability_of_lipschitz {L s τ l ε : ℝ} {a a' : E → ℝ} {b b' : E → R → ℝ}
    (hs : 0 ≤ s) (hl : l ∈ Set.Icc (0 : ℝ) 1) (he : 0 < ε)
    (ha : ∀ e, ε ≤ a e) (ha' : ∀ e, ε ≤ a' e)
    (hb : ∀ e i, ε ≤ b e i) (hb' : ∀ e i, ε ≤ b' e i) (O O' : E → Block R C)
    (hL : 0 ≤ L) (hφ : RadiusBound τ L O O') :
    ε ≤ minMass a a' ∧ ε ≤ minRowMean b b' ∧
    avg (fun e => ‖update s τ l a b O e - update s τ l a' b' O' e‖) ≤
      s * (L * deltaO O O' + 2 * maximumNorm O' * deltaA a a' / minMass a a' +
        2 * l * maximumNorm O' * deltaB b b' / minRowMean b b') := by
  have hA : ε ≤ minMass a a' := le_min (mass_ge ha) (mass_ge ha')
  have hB : ε ≤ minRowMean b b' := le_low fun e => le_min (le_avg (hb e)) (le_avg (hb' e))
  refine ⟨hA, hB, stability_of_bounds hs hl he ha ha' hb hb' hL hφ (he.trans_le hA)
    (min_le_left _ _) (he.trans_le hB) ?_ ?_ ?_ ?_ ?_⟩
  · exact fun e => (low_le (fun j => min (avg (b j)) (avg (b' j))) e).trans (min_le_left _ _)
  · exact le_high (fun e => ‖O' e‖)
  · exact le_high (fun e => ‖O e - O' e‖)
  · exact le_high (fun e => |a e - a' e|)
  · intro e i
    exact (le_high (fun j => |b e j - b' e j|) i).trans
      (le_high (fun k => high fun j => |b k j - b' k j|) e)

/-- Uniform guarantee including the floor region. -/
theorem stability {s τ l ε : ℝ} {a a' : E → ℝ} {b b' : E → R → ℝ}
    (hs : 0 ≤ s) (hl : l ∈ Set.Icc (0 : ℝ) 1) (he : 0 < ε)
    (ha : ∀ e, ε ≤ a e) (ha' : ∀ e, ε ≤ a' e)
    (hb : ∀ e i, ε ≤ b e i) (hb' : ∀ e i, ε ≤ b' e i) (O O' : E → Block R C) :
    ε ≤ minMass a a' ∧ ε ≤ minRowMean b b' ∧
    avg (fun e => ‖update s τ l a b O e - update s τ l a' b' O' e‖) ≤
      s * (2 * deltaO O O' + 2 * maximumNorm O' * deltaA a a' / minMass a a' +
        2 * l * maximumNorm O' * deltaB b b' / minRowMean b b') :=
  stability_of_lipschitz hs hl he ha ha' hb hb' O O' (by norm_num)
    (fun _ _ hh => phi_lipschitz τ hh _ _)

/-- The improved guarantee applies without a floor, and also whenever each
nonzero input meets the floor. Zero directions are allowed on either side. -/
theorem stability_above_floor {s τ l ε : ℝ} {a a' : E → ℝ} {b b' : E → R → ℝ}
    (hs : 0 ≤ s) (hl : l ∈ Set.Icc (0 : ℝ) 1) (he : 0 < ε)
    (ha : ∀ e, ε ≤ a e) (ha' : ∀ e, ε ≤ a' e)
    (hb : ∀ e i, ε ≤ b e i) (hb' : ∀ e i, ε ≤ b' e i) (O O' : E → Block R C)
    (hx : ∀ e, O e = 0 ∨ τ ≤ ‖O e‖) (hy : ∀ e, O' e = 0 ∨ τ ≤ ‖O' e‖) :
    ε ≤ minMass a a' ∧ ε ≤ minRowMean b b' ∧
    avg (fun e => ‖update s τ l a b O e - update s τ l a' b' O' e‖) ≤
      s * (Real.sqrt (4 / 3) * deltaO O O' + 2 * maximumNorm O' * deltaA a a' / minMass a a' +
        2 * l * maximumNorm O' * deltaB b b' / minRowMean b b') :=
  stability_of_lipschitz hs hl he ha ha' hb hb' O O' (by positivity)
    (fun e _ hh => phi_untruncated hh (hx e) (hy e))

/-- The paper's theorem with its original coefficient 3, specialized to scores
computed from the actual directions and gradients, and allowing a floor τ. -/
theorem paper_bound {s τ l ζ ε : ℝ}
    (hs : 0 < s) (hl : l ∈ Set.Icc (0 : ℝ) 1) (he : 0 < ε)
    (O G O' G' : E → Block R C) :
    let a := matrixScores ζ ε O G
    let a' := matrixScores ζ ε O' G'
    let b := rowScores ζ ε O G
    let b' := rowScores ζ ε O' G'
    0 < minMass a a' ∧ 0 < minRowMean b b' ∧
    avg (fun e => ‖compass s τ l ζ ε O G e - compass s τ l ζ ε O' G' e‖) ≤
      s * (3 * deltaO O O' + 2 * maximumNorm O' * deltaA a a' / minMass a a' +
        2 * l * maximumNorm O' * deltaB b b' / minRowMean b b') := by
  let a := matrixScores ζ ε O G
  let a' := matrixScores ζ ε O' G'
  let b := rowScores ζ ε O G
  let b' := rowScores ζ ε O' G'
  obtain ⟨hA, hB, h⟩ := stability (τ := τ) (a := a) (a' := a') (b := b) (b' := b')
    hs.le hl he (fun _ => score_ge _ _ _ _) (fun _ => score_ge _ _ _ _)
    (fun _ _ => score_ge _ _ _ _) (fun _ _ => score_ge _ _ _ _) O O'
  have hd : 0 ≤ deltaO O O' := high_nonneg (fun e => norm_nonneg (O e - O' e))
  exact ⟨he.trans_le hA, he.trans_le hB, h.trans (mul_le_mul_of_nonneg_left
    (add_le_add (add_le_add (show 2 * deltaO O O' ≤ 3 * deltaO O O' by linarith)
      le_rfl) le_rfl) hs.le)⟩

end Compass
