module

public import Compass.Stability
public import Compass.TightBound

/-! Perturbation of the clipped gradients, with the previous momentum
held fixed. This composes the matrix, score and factor bounds. -/

@[expose] public section
noncomputable section
namespace Compass.Muon
open NS
open scoped Matrix.Norms.Frobenius

variable {m n : ℕ}

def buffer (β : ℝ) (G M : Mat m n) := β • M + G

def source (β : ℝ) (G M : Mat m n) := G + β • buffer β G M

def direction (k : ℕ) (ξ β : ℝ) (G M : Mat m n) := block (run k ξ (source β G M))

theorem source_eq (β : ℝ) (G M : Mat m n) :
    source β G M = (1 + β) • G + (β ^ 2) • M := by
  rw [source, buffer, smul_add, smul_smul, pow_two, add_smul, one_smul]
  abel

theorem source_sub (β : ℝ) (G G' M : Mat m n) :
    source β G M - source β G' M = (1 + β) • (G - G') := by
  rw [source_eq, source_eq, add_sub_add_right_eq_sub, smul_sub]

def directionError (k : ℕ) (ξ β : ℝ) (G G' M : Mat m n) :=
  3.4445 ^ k * (1 + β) * ‖G - G'‖ / denom ξ ‖source β G M‖ ‖source β G' M‖

theorem direction_error (k : ℕ) {ξ β : ℝ} (hξ : 0 < ξ) (hβ : 0 ≤ β) (G G' M : Mat m n) :
    ‖direction k ξ β G M - direction k ξ β G' M‖ ≤ directionError k ξ β G G' M := by
  rw [direction, direction, ← block_sub, norm_block]
  refine (tight_bound k hξ _ _).trans_eq ?_
  rw [source_sub, norm_smul, Real.norm_of_nonneg (by positivity), ← mul_assoc, directionError]

/-- The direction error formula as printed in the supplement. -/
theorem direction_paper {ξ β : ℝ} (hξ : 0 < ξ) (hβ : 0 ≤ β) (G G' M : Mat m n) :
    ‖direction 5 ξ β G M - direction 5 ξ β G' M‖ ≤
    2 * 4.25 ^ 5 * (1 + β) * ‖G - G'‖ / (min ‖source β G M‖ ‖source β G' M‖ + ξ) := by
  rw [direction, direction, ← block_sub, norm_block]
  refine (five hξ (source β G M) (source β G' M)).2.2.2.2.2.2.2.trans_eq ?_
  rw [source_sub, norm_smul, Real.norm_of_nonneg (by positivity), ← mul_assoc]

def scoreError {H : Type*} [NormedAddCommGroup H] (ζ : ℝ) (x y x' : H) (dO dG : ℝ) :=
  2 * (‖y‖ * dO + ‖x'‖ * dG) / (‖x‖ * ‖y‖ + ζ)

theorem score_budget {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]
    {ζ dO dG : ℝ} (hζ : 0 < ζ) (ε : ℝ) {x y x' y' : H}
    (hO : ‖x - x'‖ ≤ dO) (hG : ‖y - y'‖ ≤ dG) :
    |score ζ ε x y - score ζ ε x' y'| ≤ scoreError ζ x y x' dO dG := by
  refine (score_error hζ ε x y x' y').trans ?_
  exact div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left (add_le_add
    (mul_le_mul_of_nonneg_left hO (norm_nonneg _))
    (mul_le_mul_of_nonneg_left hG (norm_nonneg _))) (by norm_num)) (by positivity)

theorem row_diff {R C : Type*} [Fintype R] [Fintype C] {X Y : Block R C} {d : ℝ}
    (h : ‖X - Y‖ ≤ d) (i : R) : ‖row X i - row Y i‖ ≤ d := by
  rw [← row_sub]
  exact (row_le _ i).trans h

variable {E : Type*} [Fintype E] [Nonempty E] [NeZero m]

/-- A budget for update errors expressed through matrix gradient errors. -/
def budget (k : ℕ) (s l ξ β ζ ε : ℝ) (G G' M : E → Mat m n) : ℝ :=
    let O := fun e => direction k ξ β (G e) (M e)
    let O' := fun e => direction k ξ β (G' e) (M e)
    let g := fun e => block (G e)
    let g' := fun e => block (G' e)
    let d := fun e => directionError k ξ β (G e) (G' e) (M e)
    let dg := fun e => ‖G e - G' e‖
    let da := high fun e => scoreError ζ (O e) (g e) (O' e) (d e) (dg e)
    let db := high fun e => high fun i =>
      scoreError ζ (row (O e) i) (row (g e) i) (row (O' e) i) (d e) (dg e)
    let A := minMass (matrixScores ζ ε O g) (matrixScores ζ ε O' g')
    let B := minRowMean (rowScores ζ ε O g) (rowScores ζ ε O' g')
    s * (2 * high d + 2 * maximumNorm O' * da / A + 2 * l * maximumNorm O' * db / B)

/-- All score errors on the right are bounded using the original matrix gradient
differences. The clipping procedure is arbitrary, provided the active family
and previous momenta agree. The norms and means may be data-dependent. -/
theorem gradient_bound (k : ℕ) {s τ l ξ β ζ ε : ℝ} (hs : 0 ≤ s)
    (hl : l ∈ Set.Icc (0 : ℝ) 1) (hξ : 0 < ξ) (hβ : 0 ≤ β) (hζ : 0 < ζ) (he : 0 < ε)
    (G G' M : E → Mat m n) :
    let O := fun e => direction k ξ β (G e) (M e)
    let O' := fun e => direction k ξ β (G' e) (M e)
    let g := fun e => block (G e)
    let g' := fun e => block (G' e)
    avg (fun e => ‖compass s τ l ζ ε O g e - compass s τ l ζ ε O' g' e‖) ≤
      budget k s l ξ β ζ ε G G' M := by
  intro O O' g g'
  let d := fun e => directionError k ξ β (G e) (G' e) (M e)
  let dg := fun e => ‖G e - G' e‖
  let A := minMass (matrixScores ζ ε O g) (matrixScores ζ ε O' g')
  let B := minRowMean (rowScores ζ ε O g) (rowScores ζ ε O' g')
  dsimp only [budget]
  have ho (e) : ‖O e - O' e‖ ≤ d e := direction_error k hξ hβ _ _ _
  have hg (e) : ‖g e - g' e‖ ≤ dg e := by
    dsimp [g, g', dg]
    rw [← block_sub, norm_block]
  have ha (e) : ε ≤ matrixScores ζ ε O g e := score_ge _ _ _ _
  have ha' (e) : ε ≤ matrixScores ζ ε O' g' e := score_ge _ _ _ _
  have hb (e i) : ε ≤ rowScores ζ ε O g e i := score_ge _ _ _ _
  have hb' (e i) : ε ≤ rowScores ζ ε O' g' e i := score_ge _ _ _ _
  have hA : ε ≤ A := le_min (mass_ge ha) (mass_ge ha')
  have hB : ε ≤ B := le_low fun e => le_min (le_avg (hb e)) (le_avg (hb' e))
  refine stability_of_bounds (L := 2) hs hl he ha ha' hb hb' (by norm_num)
    (fun _ _ hh => phi_lipschitz τ hh _ _) (he.trans_le hA) (min_le_left _ _)
    (he.trans_le hB) ?_ (le_high (fun e => ‖O' e‖)) (fun e => (ho e).trans (le_high d e)) ?_ ?_
  · intro e
    exact (low_le (fun j => min (avg (rowScores ζ ε O g j))
      (avg (rowScores ζ ε O' g' j))) e).trans (min_le_left _ _)
  · intro e
    exact (score_budget hζ ε (ho e) (hg e)).trans
      (le_high (fun j => scoreError ζ (O j) (g j) (O' j) (d j) (dg j)) e)
  · intro e i
    let bnd := fun j r =>
      scoreError ζ (row (O j) r) (row (g j) r) (row (O' j) r) (d j) (dg j)
    exact (score_budget hζ ε (row_diff (ho e) i) (row_diff (hg e) i)).trans
      ((le_high (bnd e) i).trans (le_high (fun j => high (bnd j)) e))

end Compass.Muon
