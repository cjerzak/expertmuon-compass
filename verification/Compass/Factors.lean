module

public import Mathlib.Analysis.InnerProductSpace.PiL2
public import Mathlib.Tactic.Linarith
public import Mathlib.Tactic.NormNum
public import Mathlib.Tactic.FieldSimp
public import Mathlib.Tactic.Positivity
public import Mathlib.Tactic.Ring

/-! The scalar part of Compass. Indices range over the participating experts, or over
the rows of one participating expert. All means have a nonempty domain. -/

@[expose] public section
noncomputable section
open Finset
namespace Compass

variable {ι : Type*} [Fintype ι]

def avg (x : ι → ℝ) : ℝ := (∑ i, x i) / Fintype.card ι

theorem avg_add (x y : ι → ℝ) :
    avg (fun i => x i + y i) = avg x + avg y := by
  simp only [avg, sum_add_distrib, add_div]

theorem avg_sub (x y : ι → ℝ) :
    avg (fun i => x i - y i) = avg x - avg y := by
  simp only [avg, sum_sub_distrib, sub_div]

theorem avg_mul (k : ℝ) (x : ι → ℝ) :
    avg (fun i => k * x i) = k * avg x := by
  rw [avg, avg, ← mul_sum, mul_div_assoc]

theorem avg_div (x : ι → ℝ) (k : ℝ) :
    avg (fun i => x i / k) = avg x / k := by
  rw [avg, avg, ← sum_div, div_right_comm]

theorem avg_mono {x y : ι → ℝ} (h : ∀ i, x i ≤ y i) : avg x ≤ avg y :=
  div_le_div_of_nonneg_right (sum_le_sum (fun i _ => h i)) (by positivity)

theorem avg_nonneg {x : ι → ℝ} (h : ∀ i, 0 ≤ x i) : 0 ≤ avg x :=
  div_nonneg (sum_nonneg (fun i _ => h i)) (by positivity)

variable [Nonempty ι]

theorem size_pos (ι : Type*) [Fintype ι] [Nonempty ι] : 0 < (Fintype.card ι : ℝ) := by
  exact_mod_cast Fintype.card_pos

@[simp] theorem avg_const (c : ℝ) : avg (fun _ : ι => c) = c := by
  simp only [avg, sum_const, card_univ, nsmul_eq_mul]
  exact mul_div_cancel_left₀ c (ne_of_gt (size_pos ι))

theorem le_avg {x : ι → ℝ} {c : ℝ} (h : ∀ i, c ≤ x i) : c ≤ avg x := by
  simpa only [avg_const] using avg_mono (x := fun _ => c) h

theorem avg_le {x : ι → ℝ} {c : ℝ} (h : ∀ i, x i ≤ c) : avg x ≤ c := by
  simpa only [avg_const] using avg_mono (y := fun _ => c) h

theorem avg_error {x y : ι → ℝ} {δ : ℝ} (h : ∀ i, |x i - y i| ≤ δ) :
    |avg x - avg y| ≤ δ := by
  rw [← avg_sub, abs_le]
  exact ⟨le_avg fun i => (abs_le.mp (h i)).1, avg_le fun i => (abs_le.mp (h i)).2⟩

theorem min_error {x y x' y' δ : ℝ} (hx : |x - x'| ≤ δ) (hy : |y - y'| ≤ δ) :
    |min x y - min x' y'| ≤ δ := by
  obtain ⟨hx₁, hx₂⟩ := abs_le.mp hx
  obtain ⟨hy₁, hy₂⟩ := abs_le.mp hy
  rw [abs_le]
  constructor
  · have h : min x' y' - δ ≤ min x y := le_min
      (by linarith [min_le_left x' y']) (by linarith [min_le_right x' y'])
    linarith
  · have h : min x y - δ ≤ min x' y' := le_min
      (by linarith [min_le_left x y]) (by linarith [min_le_right x y])
    linarith

theorem max_error {x y x' y' δ : ℝ} (hx : |x - x'| ≤ δ) (hy : |y - y'| ≤ δ) :
    |max x y - max x' y'| ≤ δ := by
  obtain ⟨hx₁, hx₂⟩ := abs_le.mp hx
  obtain ⟨hy₁, hy₂⟩ := abs_le.mp hy
  rw [abs_le]
  constructor
  · have h : max x' y' ≤ max x y + δ := max_le
      (by linarith [le_max_left x y]) (by linarith [le_max_right x y])
    linarith
  · have h : max x y ≤ max x' y' + δ := max_le
      (by linarith [le_max_left x' y']) (by linarith [le_max_right x' y'])
    linarith

/-- One quotient estimate suffices for family gates, row gates and regularized cosines. -/
theorem ratio_error {x y p q δ L : ℝ} (hL : 0 < L) (hp : L ≤ p) (hq : 0 < q)
    (hx : |x - y| ≤ δ) (hd : |p - q| ≤ δ) :
    |x / p - y / q| ≤ δ / L * (1 + |y / q|) := by
  have hpos := hL.trans_le hp
  have hδ : 0 ≤ δ := (abs_nonneg _).trans hx
  have heq : x / p - y / q = ((x - y) + y / q * (q - p)) / p := by
    field_simp
    ring
  rw [heq, abs_div, abs_of_pos hpos]
  calc
    _ ≤ (|x - y| + |y / q| * |q - p|) / p := by
      apply div_le_div_of_nonneg_right _ hpos.le
      simpa only [abs_mul] using abs_add_le (x - y) (y / q * (q - p))
    _ ≤ (δ + |y / q| * δ) / L := by
      rw [abs_sub_comm q p]
      exact div_le_div₀ (by positivity)
        (add_le_add hx (mul_le_mul_of_nonneg_left hd (abs_nonneg _))) hL hp
    _ = _ := by ring

/-- Cap before family renormalization. -/
def capped (x : ι → ℝ) (i : ι) := min (x i) (avg x)
def mass (x : ι → ℝ) := avg (capped x)
def family (x : ι → ℝ) (i : ι) := capped x i / mass x
def gate (x : ι → ℝ) (i : ι) := min 1 (x i / avg x)
def weight (l : ℝ) (x : ι → ℝ) (i : ι) := (1 - l) + l * gate x i

variable {x y : ι → ℝ} {ε δ L l : ℝ}

theorem capped_ge (hx : ∀ i, ε ≤ x i) (i : ι) : ε ≤ capped x i :=
  le_min (hx i) (le_avg hx)

theorem mass_ge (hx : ∀ i, ε ≤ x i) : ε ≤ mass x := le_avg (capped_ge hx)

theorem family_pos (he : 0 < ε) (hx : ∀ i, ε ≤ x i) (i : ι) :
    0 < family x i := div_pos (he.trans_le (capped_ge hx i)) (he.trans_le (mass_ge hx))

theorem family_avg (he : 0 < ε) (hx : ∀ i, ε ≤ x i) : avg (family x) = 1 := by
  unfold family
  rw [avg_div]
  exact div_self (ne_of_gt (he.trans_le (mass_ge hx)))

omit [Nonempty ι] in
theorem same_family_above {i j : ι} (hi : avg x ≤ x i) (hj : avg x ≤ x j) :
    family x i = family x j := by simp [family, capped, min_eq_right hi, min_eq_right hj]

theorem gate_pos (he : 0 < ε) (hx : ∀ i, ε ≤ x i) (i : ι) :
    0 < gate x i :=
  lt_min zero_lt_one (div_pos (he.trans_le (hx i)) (he.trans_le (le_avg hx)))

omit [Nonempty ι] in
theorem gate_le (x : ι → ℝ) (i : ι) : gate x i ≤ 1 := min_le_left _ _

omit [Nonempty ι] in
theorem gate_eq (h : 0 < avg x) (i : ι) : gate x i = capped x i / avg x := by
  rcases le_total (x i) (avg x) with hi | hi
  · rw [gate, capped, min_eq_left hi, min_eq_right ((div_le_one h).mpr hi)]
  · rw [gate, capped, min_eq_right hi, min_eq_left ((one_le_div h).mpr hi),
      div_self h.ne']

omit [Nonempty ι] in
theorem gate_avg (h : 0 < avg x) : avg (gate x) = mass x / avg x := by
  rw [show gate x = fun i => capped x i / avg x from funext (gate_eq h), avg_div]
  rfl

theorem gate_avg_floor (he : 0 < ε) (hx : ∀ i, ε ≤ x i)
    (count : (Fintype.card ι : ℝ) * ε ≤ 1) : ε ≤ avg (gate x) := by
  have hm := he.trans_le (le_avg hx)
  obtain ⟨i, _, hi⟩ := exists_max_image univ x univ_nonempty
  have ha : avg x ≤ x i := avg_le (fun j => hi j (mem_univ j))
  have hi' : gate x i = 1 := min_eq_left ((one_le_div hm).mpr ha)
  rw [avg, le_div_iff₀ (size_pos ι), mul_comm]
  exact count.trans (hi' ▸ single_le_sum (f := gate x)
    (fun j _ => (gate_pos he hx j).le) (mem_univ i) : (1 : ℝ) ≤ ∑ j, gate x j)

/-- Both denominator floors in the implementation are inactive under this condition. -/
theorem family_clamps (he : 0 < ε) (hx : ∀ i, ε ≤ x i) (hv : ε ≤ avg (gate x)) (i : ι) :
    let v := fun j => min 1 (x j / max ε (avg x))
    v i / max ε (avg v) = family x i := by
  dsimp only
  rw [max_eq_right (le_avg hx)]
  change gate x i / max ε (avg (gate x)) = family x i
  have hm := he.trans_le (le_avg hx)
  rw [max_eq_right hv, gate_eq hm, gate_avg hm, family]
  exact div_div_div_cancel_right₀ hm.ne' _ _

theorem weight_range (he : 0 < ε) (hx : ∀ i, ε ≤ x i) (hl : l ∈ Set.Icc (0 : ℝ) 1)
    (i : ι) : 0 < weight l x i ∧ 1 - l ≤ weight l x i ∧ weight l x i ≤ 1 := by
  have hp := gate_pos he hx i
  have hq := gate_le x i
  have h₁ := mul_nonneg hl.1 hp.le
  have h₂ := mul_le_mul_of_nonneg_left hq hl.1
  unfold weight
  refine ⟨?_, by linarith, by linarith⟩
  rcases hl.1.eq_or_lt with h | h
  · simp [← h]
  · exact add_pos_of_nonneg_of_pos (sub_nonneg.mpr hl.2) (mul_pos h hp)

omit [Nonempty ι] in
@[simp] theorem weight_zero (x : ι → ℝ) (i : ι) : weight 0 x i = 1 := by simp [weight]
omit [Nonempty ι] in
@[simp] theorem weight_one (x : ι → ℝ) (i : ι) : weight 1 x i = gate x i := by simp [weight]

theorem capped_error (h : ∀ i, |x i - y i| ≤ δ) (i : ι) :
    |capped x i - capped y i| ≤ δ := min_error (h i) (avg_error h)

theorem family_error (he : 0 < ε) (hy : ∀ i, ε ≤ y i)
    (hL : 0 < L) (hLx : L ≤ mass x) (h : ∀ i, |x i - y i| ≤ δ) (i : ι) :
    |family x i - family y i| ≤ δ / L * (1 + family y i) := by
  have hh := ratio_error hL hLx (he.trans_le (mass_ge hy)) (capped_error h i)
    (avg_error (capped_error h))
  have pos := family_pos he hy i
  unfold family at pos ⊢
  rwa [abs_of_pos pos] at hh

theorem family_error_avg (he : 0 < ε) (hy : ∀ i, ε ≤ y i)
    (hL : 0 < L) (hLx : L ≤ mass x) (h : ∀ i, |x i - y i| ≤ δ) :
    avg (fun i => |family x i - family y i|) ≤ 2 * δ / L := by
  refine (avg_mono (family_error he hy hL hLx h)).trans ?_
  rw [avg_mul, avg_add, avg_const, family_avg he hy]
  exact le_of_eq (by ring)

theorem gate_error (he : 0 < ε) (hy : ∀ i, ε ≤ y i)
    (hL : 0 < L) (hLx : L ≤ avg x) (h : ∀ i, |x i - y i| ≤ δ) (i : ι) :
    |gate x i - gate y i| ≤ 2 * δ / L := by
  have hx' := hL.trans_le hLx
  have hy' := he.trans_le (le_avg hy)
  have hr := ratio_error hL hLx hy' (capped_error h i) (avg_error h)
  rw [← gate_eq hx', ← gate_eq hy', abs_of_pos (gate_pos he hy i)] at hr
  have hd : 0 ≤ δ := (abs_nonneg _).trans (h i)
  calc
    _ ≤ δ / L * (1 + gate y i) := hr
    _ ≤ δ / L * (1 + 1) := mul_le_mul_of_nonneg_left
      (add_le_add le_rfl (gate_le y i)) (by positivity)
    _ = _ := by ring

theorem weight_error (he : 0 < ε) (hy : ∀ i, ε ≤ y i) (hl : 0 ≤ l)
    (hL : 0 < L) (hLx : L ≤ avg x) (h : ∀ i, |x i - y i| ≤ δ) (i : ι) :
    |weight l x i - weight l y i| ≤ 2 * l * δ / L := by
  rw [weight, weight, add_sub_add_left_eq_sub, ← mul_sub, abs_mul, abs_of_nonneg hl]
  exact (mul_le_mul_of_nonneg_left (gate_error he hy hL hLx h i) hl).trans_eq (by ring)

end Compass
