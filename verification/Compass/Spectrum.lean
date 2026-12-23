module

public import Compass.Iteration
public import Compass.Norms

/-! Rank, multiset of singular values, operator and Frobenius norm bounds.
No continuity of the choice of singular vectors is required. -/

@[expose] public section
noncomputable section
namespace Compass.NS
open Matrix
open scoped Matrix.Norms.Frobenius

variable {m n : ℕ} {A U : Mat m n} {σ : Fin n → ℝ} {V : Mat n n}

theorem Frame.sq_norm (h : Frame A U σ V) : ‖A‖ ^ 2 = ∑ i, σ i ^ 2 := by
  rw [trace_frob, h.gram, trace_mul_comm, ← Matrix.mul_assoc,
    (mem_orthogonalGroup_iff' _ _).mp h.orthogonal, Matrix.one_mul, trace_diagonal]

theorem Frame.le_norm (h : Frame A U σ V) (i : Fin n) : σ i ≤ ‖A‖ := by
  rw [← sq_le_sq₀ (h.nonneg i) (norm_nonneg _), h.sq_norm]
  exact Finset.single_le_sum (f := fun j => σ j ^ 2) (fun j _ => sq_nonneg _) (Finset.mem_univ i)

theorem Frame.op_le (h : Frame A U σ V) {r : ℝ} (hr : 0 ≤ r) (hb : ∀ i, σ i ≤ r) :
    op A ≤ r := by
  rw [← sq_le_sq₀ (op_nonneg _) hr, ← op_gram, h.gram, op_conjugate h.orthogonal,
    op_diagonal, pi_norm_le_iff_of_nonneg (sq_nonneg _)]
  intro i
  rw [Real.norm_of_nonneg (sq_nonneg _)]
  exact pow_le_pow_left₀ (h.nonneg i) (hb i) _

theorem Frame.rank_eq (h : Frame A U σ V) :
    A.rank = Fintype.card {i // σ i ≠ 0} := by
  have hd : IsUnit V.det := Matrix.UnitaryGroup.det_isUnit ⟨V, h.orthogonal⟩
  have ht : IsUnit Vᵀ.det := by rwa [det_transpose]
  rw [← rank_transpose_mul_self, h.gram, rank_mul_eq_left_of_isUnit_det _ _ ht,
    rank_mul_eq_right_of_isUnit_det _ _ hd, rank_diagonal]
  simp

theorem Frame.frob_le (h : Frame A U σ V) {r : ℝ} (hr : 0 ≤ r) (hb : ∀ i, σ i ≤ r) :
    ‖A‖ ≤ r * Real.sqrt A.rank := by
  rw [← sq_le_sq₀ (norm_nonneg _) (by positivity), mul_pow, Real.sq_sqrt (by positivity),
    h.sq_norm, h.rank_eq, ← Fintype.sum_subtype_add_sum_subtype (fun i => σ i ≠ 0)]
  have hz : ∑ i : {i // ¬ σ i ≠ 0}, σ i.val ^ 2 = 0 :=
    Finset.sum_eq_zero (fun i _ => by simp [not_ne_iff.mp i.property])
  rw [hz, add_zero]
  refine (Finset.sum_le_sum (s := Finset.univ)
    (fun i _ => pow_le_pow_left₀ (h.nonneg i.val) (hb i.val) 2)).trans_eq ?_
  rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul, mul_comm]

theorem Frame.gram_roots (h : Frame A U σ V) :
    (Aᵀ * A).charpoly.roots = Finset.univ.val.map (fun i => σ i ^ 2) := by
  rw [SciLean.Theory.LinearAlgebra.Schur.charpoly_eq_of_orthogonal_conj h.orthogonal h.gram,
    Matrix.charpoly_diagonal, Polynomial.roots_prod _ _
      (Finset.prod_ne_zero_iff.mpr fun _ _ => Polynomial.X_sub_C_ne_zero _)]
  simp only [Polynomial.roots_X_sub_C, Multiset.bind_singleton]

/-- A frame can permute the singular values, including their multiplicities. -/
theorem Frame.values (h : Frame A U σ V) :
    Finset.univ.val.map (singular A) = Finset.univ.val.map σ := by
  obtain ⟨U', V', h'⟩ := exists_frame A
  have he := congrArg (Multiset.map Real.sqrt) (h'.gram_roots.symm.trans h.gram_roots)
  simpa only [Multiset.map_map, Function.comp_def, Real.sqrt_sq (h.nonneg _),
    Real.sqrt_sq (h'.nonneg _)] using he

theorem Frame.normalized_range (h : Frame A U σ V) {ε : ℝ} (he : 0 < ε) (i : Fin n) :
    σ i / (‖A‖ + ε) ∈ Set.Ico (0 : ℝ) 1 :=
  ⟨div_nonneg (h.nonneg _) (by positivity), (div_lt_one (by positivity)).mpr
    ((h.le_norm i).trans_lt (lt_add_of_pos_right _ he))⟩

theorem Frame.transformed_range (h : Frame A U σ V) (k : ℕ) {ε : ℝ} (he : 0 < ε) (i : Fin n) :
    transformed k ε A σ i ∈ Set.Icc (0 : ℝ) 1.21 := by
  have hi := h.normalized_range he i
  exact iterate_range k ⟨hi.1, hi.2.le.trans (by norm_num)⟩

theorem Frame.transformed_ne_zero (h : Frame A U σ V) (k : ℕ) {ε : ℝ} (he : 0 < ε) (i : Fin n) :
    transformed k ε A σ i ≠ 0 ↔ σ i ≠ 0 := by
  constructor
  · intro hn hz
    simp [transformed, hz] at hn
  · intro hn
    exact (iterate_pos k (div_pos ((h.nonneg i).lt_of_ne (Ne.symm hn)) (by positivity :
      0 < ‖A‖ + ε))).ne'

theorem rank_run (k : ℕ) {ε : ℝ} (he : 0 < ε) (A : Mat m n) :
    (run k ε A).rank = A.rank := by
  obtain ⟨U, V, h⟩ := exists_frame A
  rw [(h.run_frame k he).rank_eq, h.rank_eq]
  exact Fintype.card_congr (Equiv.subtypeEquivRight (h.transformed_ne_zero k he))

theorem op_run (k : ℕ) {ε : ℝ} (he : 0 < ε) (A : Mat m n) :
    op (run k ε A) ≤ 1.21 := by
  obtain ⟨U, V, h⟩ := exists_frame A
  exact (h.run_frame k he).op_le (by norm_num) fun i => (h.transformed_range k he i).2

theorem frob_run (k : ℕ) {ε : ℝ} (he : 0 < ε) (A : Mat m n) :
    ‖run k ε A‖ ≤ 1.21 * Real.sqrt A.rank := by
  obtain ⟨U, V, h⟩ := exists_frame A
  rw [← rank_run k he A]
  exact (h.run_frame k he).frob_le (by norm_num) fun i => (h.transformed_range k he i).2

theorem singular_run (k : ℕ) {ε : ℝ} (he : 0 < ε) (A : Mat m n) :
    Finset.univ.val.map (singular (run k ε A)) =
      Finset.univ.val.map (transformed k ε A (singular A)) := by
  obtain ⟨U, V, h⟩ := exists_frame A
  exact (h.run_frame k he).values

end Compass.NS
