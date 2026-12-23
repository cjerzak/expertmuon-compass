module

public import IEEE
public import Compass.Jax.GateSamples

/-! A positive normal binary32 direction can have zero computed energy.
For this example the radius discrepancy is large but the absolute change
to the scaled entry is extremely small. -/

@[expose] public section
noncomputable section
namespace Compass.Jax.Samples
open Compass.Rounding NumLean

theorem square_underflows :
    let x := Float32.ofBits 0x17800000
    toReal x = 1 / 2 ^ 80 ∧ x * x = Float32.ofBits 0 := by
  constructor
  · rw [NumLean.Float32.Lemmas.toReal_ofBits]
    norm_num [bitsValue32, UInt32.toNat_ofNat]
  · rfl

theorem tiny_gap (w : UInt32) (hf : FiniteWord w) (h : (bitsValue32 w : ℝ) = 1) :
    Observed w 1 0 ∧ 0.999 < |toReal (Float32.ofBits w) - tiny.2 0| := by
  unfold Observed
  rw [NumLean.Float32.Lemmas.toReal_ofBits, h, tiny_radius]
  exact ⟨⟨hf, by norm_num⟩, by norm_num⟩

theorem tiny_step_error : |(1 : ℝ) / 2 ^ 80 - tiny.2 0 * (1 / 2 ^ 80)| < 1 / 10 ^ 24 := by
  rw [tiny_radius]
  norm_num

end Compass.Jax.Samples
