module

public import NumLean.Rounding.ScalarInstances
public import NumLean.Rounding.Internal.IEEE.OfBits
public import NumLeanBridge

/-! Theorems on the concrete Lean IEEE models. The finiteness premises
matter. These are facts about the indicated operations, not an assertion
about an undocumented choice of XLA accumulator or fusion. -/

@[expose] public section
noncomputable section
namespace Compass.Rounding
open NumLean NumLean.Rounding

theorem binary32 : IsRoundingModel (toReal : Float32 → ℝ) (ROps.IsFinite ·)
    (2 ^ (-24 : ℤ)) (2 ^ (-150 : ℤ)) := by
  rw [← NumLean.Float32.Lemmas.unitRoundoff_eq_two_zpow,
    ← NumLean.Float32.Lemmas.underflowBound_eq_two_zpow]
  exact LawfulRoundingROps.isRoundingModel

theorem binary64 : IsRoundingModel (toReal : Float → ℝ) (ROps.IsFinite ·)
    (2 ^ (-53 : ℤ)) (2 ^ (-1075 : ℤ)) := by
  rw [← NumLean.Float64.Lemmas.unitRoundoff_eq_two_zpow,
    ← NumLean.Float64.Lemmas.underflowBound_eq_two_zpow]
  exact LawfulRoundingROps.isRoundingModel

theorem active_update32 (x α c s wd p rate : Float32)
    (hf : ROps.IsFinite (rate * (x * α * c * s + wd * p))) :
    |toReal (rate * (x * α * c * s + wd * p)) -
      toReal rate * (toReal x * toReal α * toReal c * toReal s + toReal wd * toReal p)| ≤
      finalError (2 ^ (-24 : ℤ)) (2 ^ (-150 : ℤ)) (toReal x) (toReal α)
        (toReal c) (toReal s) (toReal wd) (toReal p) (toReal rate) :=
  roundedUpdate binary32 x α c s wd p rate hf

/-- Fused multiply-add has a different rounding site from two separate
operations. This covers the case of a single fused momentum refresh. -/
theorem fused_buffer32 (β m g : Float32) (h : ROps.IsFinite (ROps.fma β m g)) :
    |toReal (ROps.fma β m g) - (toReal β * toReal m + toReal g)| ≤
      2 ^ (-24 : ℤ) * |toReal β * toReal m + toReal g| + 2 ^ (-150 : ℤ) := by
  rw [← NumLean.Float32.Lemmas.unitRoundoff_eq_two_zpow,
    ← NumLean.Float32.Lemmas.underflowBound_eq_two_zpow]
  exact LawfulRoundingROps.fma_error_le h

theorem sqrt32 (a : Float32) (h : ROps.IsFinite (ROps.sqrt a)) :
    |toReal (ROps.sqrt a) - Real.sqrt (toReal a)| ≤
      2 ^ (-24 : ℤ) * Real.sqrt (toReal a) + 2 ^ (-150 : ℤ) := by
  rw [← NumLean.Float32.Lemmas.unitRoundoff_eq_two_zpow,
    ← NumLean.Float32.Lemmas.underflowBound_eq_two_zpow]
  exact LawfulRoundingROps.sqrt_error_le h

/-- Taking the maximum of finite operands does not introduce a new error. -/
theorem clamp32 {x y : Float32} (hx : ROps.IsFinite x) (hy : ROps.IsFinite y)
    {a b δ : ℝ} (ha : |toReal x - a| ≤ δ) (hb : |toReal y - b| ≤ δ) :
    |toReal (ROps.max x y) - max a b| ≤ δ := by
  rw [LawfulRoundingROps.toReal_max hx hy]
  exact max_error ha hb

def u32 : ℝ := 2 ^ (-24 : ℤ)
def eta32 : ℝ := 2 ^ (-150 : ℤ)

/-- Rounded division with perturbed numerator and denominator. -/
theorem quotient32 {x y : Float32} {a b δ : ℝ}
    (hx : ROps.IsFinite x) (hy : ROps.IsFinite y) (hf : ROps.IsFinite (x / y))
    (hp : 0 < toReal y) (hb : 0 < b) (hn : |toReal x - a| ≤ δ) (hd : |toReal y - b| ≤ δ) :
    |toReal (x / y) - a / b| ≤
      u32 * |toReal x / toReal y| + eta32 + δ / toReal y * (1 + |a / b|) :=
  (abs_sub_le _ (toReal x / toReal y) _).trans (add_le_add
    (binary32.div_error_le hx hy hf) (ratio_error hp le_rfl hb hn hd))

/-- Sufficient for the cap in both gate calculations. -/
theorem gate32 {x y : Float32} {a b δ : ℝ}
    (hx : ROps.IsFinite x) (hy : ROps.IsFinite y) (hf : ROps.IsFinite (x / y))
    (h1 : ROps.IsFinite (1 : Float32))
    (hp : 0 < toReal y) (hb : 0 < b) (hn : |toReal x - a| ≤ δ) (hd : |toReal y - b| ≤ δ) :
    |toReal (ROps.min 1 (x / y)) - min 1 (a / b)| ≤
      u32 * |toReal x / toReal y| + eta32 + δ / toReal y * (1 + |a / b|) := by
  rw [LawfulRoundingROps.toReal_min h1 hf, LawfulRoundingROps.toReal_one]
  have h := quotient32 hx hy hf hp hb hn hd
  exact min_error (by simpa only [sub_self, abs_zero] using (abs_nonneg _).trans h) h

theorem sqrt_error {a b : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) :
    |Real.sqrt a - Real.sqrt b| ≤ Real.sqrt |a - b| := by
  rw [← sq_le_sq₀ (abs_nonneg _) (Real.sqrt_nonneg _), sq_abs, Real.sq_sqrt (abs_nonneg _)]
  have aux (x y : ℝ) (hx : 0 ≤ x) (hy : x ≤ y) :
      (Real.sqrt x - Real.sqrt y) ^ 2 ≤ y - x := by
    have h := mul_le_mul_of_nonneg_left (Real.sqrt_le_sqrt hy) (Real.sqrt_nonneg x)
    nlinarith [Real.sq_sqrt hx, Real.sq_sqrt (hx.trans hy)]
  rcases le_total a b with h | h
  · rw [abs_of_nonpos (sub_nonpos.mpr h), neg_sub]
    exact aux a b ha h
  · rw [abs_of_nonneg (sub_nonneg.mpr h), ← neg_sq, neg_sub]
    exact aux b a hb h

/-- The positive-energy branch of the radius. H, S and t are the ideal
weighted energy, energy and squared floor. The decoded inputs may each
differ by δ. The zero-energy branch is a separate discrete decision. -/
theorem radius32 {h s f : Float32} {H S t δ : ℝ}
    (hh : ROps.IsFinite h) (hs : ROps.IsFinite s) (hf : ROps.IsFinite f)
    (hq : ROps.IsFinite (h / ROps.max f s))
    (hr : ROps.IsFinite (ROps.sqrt (h / ROps.max f s)))
    (hp : 0 < toReal f) (ht : 0 < t) (hH : 0 ≤ H)
    (hn : 0 ≤ toReal (h / ROps.max f s))
    (eh : |toReal h - H| ≤ δ) (es : |toReal s - S| ≤ δ) (ef : |toReal f - t| ≤ δ) :
    let d := ROps.max f s
    let q := h / d
    let exactRatio := H / max t S
    |toReal (ROps.sqrt q) - Real.sqrt exactRatio| ≤
      u32 * Real.sqrt (toReal q) + eta32 +
        Real.sqrt (u32 * |toReal h / toReal d| + eta32 + δ / toReal d * (1 + |exactRatio|)) := by
  intro d q exactRatio
  have hd : 0 < toReal d := by
    rw [show toReal d = _ from LawfulRoundingROps.toReal_max hf hs]
    exact hp.trans_le (le_max_left _ _)
  have hb : 0 < max t S := ht.trans_le (le_max_left _ _)
  have hv := quotient32 hh (LawfulRoundingROps.isFinite_max hf hs) hq hd hb eh
    (clamp32 hf hs ef es)
  refine (abs_sub_le _ (Real.sqrt (toReal q)) _).trans (add_le_add (sqrt32 q hr) ?_)
  exact (sqrt_error hn (div_nonneg hH hb.le)).trans (Real.sqrt_le_sqrt hv)

/-- Explicitly guard the exponent field. NumLean's rational bit decoder
maps non-finite words to zero, so a numeric bound alone would be unsafe. -/
def FiniteWord (w : UInt32) : Prop := w.toNat / 2 ^ 23 % 256 < 255

def Observed (w : UInt32) (exactValue tol : ℝ) : Prop :=
  FiniteWord w ∧ |toReal (Float32.ofBits w) - exactValue| ≤ tol

theorem certify {x center r tol : ℝ} (w : UInt32) (h : |x - center| ≤ r)
    (hf : FiniteWord w) (hd : |(bitsValue32 w : ℝ) - center| + r ≤ tol) : Observed w x tol := by
  refine ⟨hf, ?_⟩
  rw [NumLean.Float32.Lemmas.toReal_ofBits]
  have h' : |center - x| ≤ r := by rwa [abs_sub_comm]
  exact (abs_sub_le _ center _).trans ((add_le_add (le_refl _) h').trans hd)

section
open scoped Matrix.Norms.Frobenius
variable {m n : ℕ}

def decoded (w : Matrix (Fin m) (Fin n) UInt32) : NS.Mat m n :=
  Matrix.of fun i j => toReal (Float32.ofBits (w i j))

def ObservedMatrix (w : Matrix (Fin m) (Fin n) UInt32) (x : NS.Mat m n) (tol : ℝ) : Prop :=
  (∀ i j, FiniteWord (w i j)) ∧ ‖decoded w - x‖ ≤ tol

theorem certify_matrix {x center : NS.Mat m n} {r tol : ℝ}
    (w : Matrix (Fin m) (Fin n) UInt32) (h : ‖x - center‖ ≤ r)
    (hf : ∀ i j, FiniteWord (w i j))
    (hd : 0 ≤ tol - r ∧ ‖decoded w - center‖ ^ 2 ≤ (tol - r) ^ 2) :
    ObservedMatrix w x tol := by
  have hd' := (sq_le_sq₀ (norm_nonneg _) hd.1).mp hd.2
  rw [norm_sub_rev] at h
  exact ⟨hf, (norm_sub_le_norm_sub_add_norm_sub _ center _).trans
    ((add_le_add hd' h).trans_eq (sub_add_cancel _ _))⟩

end
end Compass.Rounding
