module

public import Compass.Jax.Enclosures

/-! Two full-rank rectangular CPU witnesses. The expert is active, its
gradient is zero, and its previous momentum has two distinct singular
values. The constant rate is 1/8. Every parameter is one, so even the
off-diagonal entries receive weight decay. -/

@[expose] public section
noncomputable section
namespace Compass.Jax.Samples
open NS Matrix
open scoped Matrix.Norms.Frobenius

def tile (x y : ℝ) : Mat 2 4 := !![x, 0, 0, 0; 0, y, 0, 0]

theorem tile_step (x y : ℝ) : NS.step (tile x y) = tile (p x) (p y) := by
  ext i j
  simp only [NS.step, Matrix.add_apply, Matrix.smul_apply, Matrix.mul_apply, transpose_apply,
    Fin.sum_univ_succ]
  fin_cases i <;> fin_cases j <;> simp [tile, p] <;> ring

def firstValue := p^[5] (3.61 / 4.5125001)
def secondValue := p^[5] (2.7075 / 4.5125001)

theorem first_bound : |firstValue - 1.119203901397311| ≤ 0.0000000001 := by
  have h0 : Near (3.61 / 4.5125001) 0.799999982271469 0.000000000000001 := by
    norm_num [Near, abs_le]
  have h1 := advance h0 0.976481947709482 0.00000000000001 (by norm_num) (by norm_num [p, abs_le])
  have h2 := advance h1 0.721117564961386 0.0000000000001 (by norm_num) (by norm_num [p, abs_le])
  have h3 := advance h2 1.089456869618349 0.000000000001 (by norm_num) (by norm_num [p, abs_le])
  have h4 := advance h3 0.696044774007519 0.00000000001 (by norm_num) (by norm_num [p, abs_le])
  have h5 := advance h4 1.119203901397311 0.0000000001 (by norm_num) (by norm_num [p, abs_le])
  exact h5.2

theorem second_bound : |secondValue - 0.722876125414712| ≤ 0.0000000001 := by
  have h0 : Near (2.7075 / 4.5125001) 0.599999986703601 0.000000000000001 := by
    norm_num [Near, abs_le]
  have h1 := advance h0 1.193269445266543 0.00000000000001 (by norm_num) (by norm_num [p, abs_le])
  have h2 := advance h1 0.911917725792167 0.0000000000001 (by norm_num) (by norm_num [p, abs_le])
  have h3 := advance h2 0.801137666531420 0.000000000001 (by norm_num) (by norm_num [p, abs_le])
  have h4 := advance h3 0.974702402704825 0.00000000001 (by norm_num) (by norm_num [p, abs_le])
  have h5 := advance h4 0.722876125414712 0.0000000001 (by norm_num) (by norm_num [p, abs_le])
  exact h5.2

theorem tile_run :
    run 5 0.0000001 ((0.9025 : ℝ) • tile 4 3) = tile firstValue secondValue := by
  have hn : ‖(0.9025 : ℝ) • tile 4 3‖ = 4.5125 := by
    rw [← sq_eq_sq₀ (norm_nonneg _) (by norm_num), frob_sq]
    norm_num [tile, Fin.sum_univ_succ]
  have hz : NS.normalize 0.0000001 ((0.9025 : ℝ) • tile 4 3) =
      tile (3.61 / 4.5125001) (2.7075 / 4.5125001) := by
    rw [NS.normalize, hn]
    ext i j
    fin_cases i <;> fin_cases j <;> norm_num [tile]
  rw [run, hz]
  simp only [Function.iterate_succ_apply', Function.iterate_zero_apply, tile_step,
    firstValue, secondValue]

theorem tile_floor : 0.000000000000001 ≤ ‖tile firstValue secondValue‖ := by
  rw [← sq_le_sq₀ (by norm_num) (norm_nonneg _), frob_sq]
  have h := (abs_le.mp first_bound).1
  norm_num [tile, Fin.sum_univ_succ] at h ⊢
  nlinarith [sq_nonneg secondValue]

/-- The zero-gradient, nonzero-buffer case of the actual packed trace. -/
theorem routed_zero {m n : ℕ} [NeZero m] (M : Fin 1 → Mat m n) (P : Fin 1 → Mat m n)
    (hsize : max m n = 4) {X : Mat m n} (hX : run 5 0.0000001 ((0.9025 : ℝ) • M 0) = X)
    (hx : 0.000000000000001 ≤ ‖X‖) :
    let out := packed (nominal m n) 0 M P oneActive (1/8) constantStrength
    out.1 0 = (-(1/8) : ℝ) • ((0.4 : ℝ) • X + (0.01 : ℝ) • P 0) ∧
    out.2 0 = (0.95 : ℝ) • M 0 := by
  intro out
  let e : Active oneActive := ⟨0, rfl⟩
  let k := nominal m n
  let O := orth k (inputs k oneActive 0 M)
  let G := masked oneActive (0 : Fin 1 → Mat m n)
  let f := factors k O G oneActive constantStrength
  have he : 0 < k.scoreEps := by norm_num [k, nominal]
  have ho : O e.val = X := by
    unfold O
    have hi : inputs k oneActive 0 M e.val = (0.9025 : ℝ) • M 0 := by
      rw [inputs_eq]
      norm_num [Muon.source, Muon.buffer, k, nominal, smul_smul, e]
    rw [orth_eq (nominal_quintic m n), hi]
    exact hX
  have hc : f.1 e.val = 1 :=
    (factors_family he O G oneActive (nominal_clamp oneActive m n) constantStrength e).trans
      (singleton_family _ e (he.trans_le (score_ge _ _ _ _)))
  have hr : f.2 e.val = 1 := by
    have ht : (0 : ℝ) ≤ 0.000000000000001 := by norm_num
    refine (factors_radius (k := k) ht (nominal_floor m n) O G oneActive
      constantStrength e).trans ?_
    have hg : routed oneActive G e = 0 := by
      unfold routed G
      rw [masked_eq]
      rfl
    have hw : weight (clip constantStrength)
        (rowScores k.cosEps k.scoreEps (routed oneActive O) (routed oneActive G) e) =
        fun _ => 1 := by
      have hz (i : Fin m) : row (0 : Block (Fin m) (Fin n)) i = 0 := by ext; simp
      have hb : rowScores k.cosEps k.scoreEps (routed oneActive O) (routed oneActive G) e =
          fun _ => k.scoreEps := by
        funext i
        simp [rowScores, hg, hz, score, cosine]
      rw [hb]
      funext i
      simp [weight, gate, he.ne']
    rw [hw, routed, ho, radius, rows_one, norm_block, max_eq_left hx]
    simp [div_self (ne_of_gt ((by norm_num : (0 : ℝ) < 0.000000000000001).trans_le hx))]
  constructor
  · change (packed k 0 M P oneActive (1/8) constantStrength).1 e.val = _
    rw [packed_entry k 0 M P oneActive (1/8) constantStrength e]
    change (-(1/8) : ℝ) • (((k.shapeScale * f.1 e.val) * f.2 e.val) • O e.val +
      k.decay • P e.val) = _
    have hs : k.shapeScale = 0.4 := by
      have h4 : Real.sqrt 4 = 2 := (Real.sqrt_eq_iff_mul_self_eq
        (by norm_num) (by norm_num)).mpr (by norm_num)
      have hmax : max (m : ℝ) (n : ℝ) = 4 := by exact_mod_cast hsize
      norm_num [k, nominal, hmax, h4]
    rw [hs, hc, hr, ho, mul_one, mul_one]
    rfl
  · change (packed k 0 M P oneActive (1/8) constantStrength).2 e.val = _
    rw [momentum_eq, next_eq, Muon.buffer, Pi.zero_apply, add_zero]
    rfl

def applied (x y : ℝ) : Mat 2 4 :=
  (-(1/8) : ℝ) • ((0.4 : ℝ) • tile x y + (0.01 : ℝ) • (Matrix.of fun _ _ => 1))

def centerDelta := applied 1.119203901397311 0.722876125414712
def centerBuffer := (0.95 : ℝ) • tile 4 3

theorem delta_bound : ‖applied firstValue secondValue - centerDelta‖ ≤ 0.0000000001 := by
  rw [centerDelta, applied, applied, ← smul_sub, add_sub_add_right_eq_sub, ← smul_sub,
    norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs]
  have hx := (sq_le_sq₀ (abs_nonneg _) (by norm_num)).mpr first_bound
  have hy := (sq_le_sq₀ (abs_nonneg _) (by norm_num)).mpr second_bound
  rw [sq_abs] at hx hy
  rw [← sq_le_sq₀ (by positivity) (by norm_num), mul_pow, mul_pow, frob_sq]
  norm_num [tile, Fin.sum_univ_succ] at hx hy ⊢
  linarith only [hx, hy]

theorem wide_eq : wide.1 0 = applied firstValue secondValue ∧ wide.2 0 = centerBuffer := by
  have hm : (fun e : Fin 1 => Matrix.of fun (i : Fin 2) (j : Fin 4) =>
      ![![![4, 0, 0, 0], ![0, 3, 0, 0]]] e i j) = (fun _ => tile 4 3) := by
    funext e
    fin_cases e
    rfl
  unfold wide
  rw [hm]
  exact routed_zero (fun _ => tile 4 3) (fun _ => Matrix.of fun _ _ => 1)
    (by decide) tile_run tile_floor

theorem tall_eq : tall.1 0 = (applied firstValue secondValue)ᵀ ∧ tall.2 0 = centerBufferᵀ := by
  have hm : (fun e : Fin 1 => Matrix.of fun (i : Fin 4) (j : Fin 2) =>
      ![![![4, 0], ![0, 3], ![0, 0], ![0, 0]]] e i j) = (fun _ => (tile 4 3)ᵀ) := by
    funext e
    ext i j
    fin_cases e
    fin_cases i <;> fin_cases j <;> rfl
  have ho : run 5 0.0000001 ((0.9025 : ℝ) • (tile 4 3)ᵀ) = (tile firstValue secondValue)ᵀ := by
    rw [← transpose_smul, run_transpose, tile_run]
  unfold tall
  rw [hm]
  simp only [applied, centerBuffer, transpose_smul, transpose_add]
  exact routed_zero (fun _ => (tile 4 3)ᵀ) (fun _ => Matrix.of fun _ _ => 1)
    (by decide) ho (by rw [frobenius_norm_transpose]; exact tile_floor)

theorem wide_1 : ‖wide.1 0 - centerDelta‖ ≤ 0.0000000001 := by
  rw [wide_eq.1]
  exact delta_bound

theorem wide_2 : ‖wide.2 0 - centerBuffer‖ ≤ 0 := by simp [wide_eq.2]

theorem tall_1 : ‖tall.1 0 - centerDeltaᵀ‖ ≤ 0.0000000001 := by
  rw [tall_eq.1, ← transpose_sub, frobenius_norm_transpose]
  exact delta_bound

theorem tall_2 : ‖tall.2 0 - centerBufferᵀ‖ ≤ 0 := by simp [tall_eq.2]

end Compass.Jax.Samples
