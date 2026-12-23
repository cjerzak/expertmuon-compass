module

public import NumLean.Mathlib.Rounding.Approx
public import NumLean.Mathlib.Rounding.SumTree
public import NumLean.Mathlib.Rounding.BinaryFormat
public import Compass.Jax.Stability

/-! Local floating-point error bounds for live operations of the JAX trace.

The arithmetic here assumes separate operations satisfying the NumLean model,
with finite results. A compiler may instead fuse an expression or use a different
accumulator. No claim about the implementation of a particular backend follows
from these conditional results alone. -/

@[expose] public section
noncomputable section
namespace Compass.Rounding
open NumLean.Rounding

variable {F : Type*} [Add F] [Sub F] [Mul F] [Div F] [Zero F]
  {val : F → ℝ} {finite : F → Prop} {u η : ℝ}

/-- Multiply an approximate left operand with error E by b. -/
def mult (u η a b E : ℝ) := (1 + u) * |b| * E + u * |a * b| + η

/-- Add two approximate operands with errors E and D. -/
def plus (u a b E D : ℝ) := (1 + u) * (E + D) + u * |a + b|

def product (u η x y : ℝ) := u * |x * y| + η

def bufferError (u η β m g : ℝ) := (1 + u) * product u η β m + u * |β * m + g|

theorem roundedBuffer (model : IsRoundingModel val finite u η) (β m g : F)
    (hf : finite (β * m + g)) :
    |val (β * m + g) - (val β * val m + val g)| ≤ bufferError u η (val β) (val m) (val g) :=
  add_error_le_of_approx model (model.mul_error_le (model.isFinite_add hf).1) hf

/-- The active Nesterov input, using the refreshed buffer. -/
theorem roundedSource (model : IsRoundingModel val finite u η) (β m g : F)
    (hf : finite (g + β * (β * m + g))) :
    let b := val β * val m + val g
    let s := val g + val β * b
    let err := bufferError u η (val β) (val m) (val g)
    |val (g + β * (β * m + g)) - s| ≤
      (1 + u) * ((1 + u) * |val β| * err + u * |val β * b| + η) + u * |s| := by
  have hm := (model.isFinite_add hf).2
  have hb := roundedBuffer model β m g (model.isFinite_mul hm).2
  exact add_error_le_of_approx_right model (mul_error_le_of_approx_right model hb hm) hf

theorem roundedScale (model : IsRoundingModel val finite u η) (x α c : F)
    (hf : finite (x * α * c)) :
    |val (x * α * c) - val x * val α * val c| ≤
      mult u η (val x * val α) (val c) (product u η (val x) (val α)) :=
  mul_error_le_of_approx model (model.mul_error_le (model.isFinite_mul hf).1) hf

/-- Error through radius, family scale, shape scale, decoupled decay and
the signed learning rate. The comparison uses the exact decoded operands. -/
def finalError (u η x α c s wd p rate : ℝ) :=
  let e1 := product u η x α
  let e2 := mult u η (x * α) c e1
  let e3 := mult u η (x * α * c) s e2
  let e4 := plus u (x * α * c * s) (wd * p) e3 (product u η wd p)
  (1 + u) * |rate| * e4 + u * |rate * (x * α * c * s + wd * p)| + η

theorem roundedUpdate (model : IsRoundingModel val finite u η) (x α c s wd p rate : F)
    (hf : finite (rate * (x * α * c * s + wd * p))) :
    |val (rate * (x * α * c * s + wd * p)) -
      val rate * (val x * val α * val c * val s + val wd * val p)| ≤
      finalError u η (val x) (val α) (val c) (val s) (val wd) (val p) (val rate) := by
  have ha := (model.isFinite_mul hf).2
  obtain ⟨hs, hd⟩ := model.isFinite_add ha
  have hc := roundedScale model x α c (model.isFinite_mul hs).1
  have he := add_error_le_of_approx_both model (mul_error_le_of_approx model hc hs)
    (model.mul_error_le hd) ha
  exact mul_error_le_of_approx_right model he hf

/-- Dot product for any binary reduction tree. This applies to row dot
products, energies (take x = y) and non-fused matrix product entries. -/
theorem roundedDot {I : Type*} (model : IsRoundingModel val finite u η) (x y : I → F)
    (t : SumTree I) (hf : finite (t.eval (fun i => x i * y i)))
    (hd : GammaValid u t.depth) :
    let exactProd := fun i => val (x i) * val (y i)
    let err := fun i => product u η (val (x i)) (val (y i))
    |val (t.eval fun i => x i * y i) - t.eval exactProd| ≤
      gamma u t.depth * t.eval (fun i => |exactProd i| + err i) + t.eval err := by
  intro exactProd err
  refine SumTree.eval_error_le_of_approx model exactProd err t ?_ hf hd
  exact (SumTree.all_iff_forall_mem_leaves t).mpr fun _ _ h => model.mul_error_le h

/-- If every index occurs exactly once the real target is the Finset sum
used in the generated graph. No assumption about the evaluation order. -/
theorem tree_sum {I : Type*} [Fintype I] (t : SumTree I)
    (h : (t.leaves : Multiset I) = Finset.univ.val) (g : I → ℝ) :
    t.eval g = ∑ i, g i := by
  rw [SumTree.eval_eq_sum_leaves]
  exact congrArg Multiset.sum (congrArg (Multiset.map g) h)

theorem roundedWeightedEnergy {I : Type*} (model : IsRoundingModel val finite u η)
    (h z : I → F) (t : SumTree I) (hf : finite (t.eval fun i => h i * h i * z i))
    (hd : GammaValid u t.depth) :
    let actual := fun i => h i * h i * z i
    let ideal := fun i => val (h i) * val (h i) * val (z i)
    let err := fun i => mult u η (val (h i) * val (h i)) (val (z i))
      (product u η (val (h i)) (val (h i)))
    |val (t.eval actual) - t.eval ideal| ≤
      gamma u t.depth * t.eval (fun i => |ideal i| + err i) + t.eval err := by
  intro actual ideal err
  refine SumTree.eval_error_le_of_approx model ideal err t ?_ hf hd
  exact (SumTree.all_iff_forall_mem_leaves t).mpr
    fun i _ hi => roundedScale model (h i) (h i) (z i) hi

end Compass.Rounding
