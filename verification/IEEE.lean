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

end Compass.Rounding
