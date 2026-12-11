/-
  HoneCore.WishartPullback
  Pure-Init Lean 4.36.0 constructive proofs (zero Mathlib, literal [] axioms)
  for Wishart-regularised pullback metric g_a = J^T J + a I strict positive-definiteness,
  2x2 rank-1 collapse cure (det = a² + a||u||² > 0), exact orthogonal micro-plasticity
  non-interference, and g_a-orthogonal Pythagorean risk additivity.
-/

import HoneCore.Arith

namespace HoneCore.Wishart

open HoneCore.Arith

/-- Quadratic form of regularized Wishart pullback g_a = J^T J + a I in 2D:
    v^T (J^T J + a I) v = ||J v||² + a ||v||². -/
def jv1 (j11 j12 v1 v2 : Int) : Int := j11 * v1 + j12 * v2
def jv2 (j21 j22 v1 v2 : Int) : Int := j21 * v1 + j22 * v2

def pullbackQuad2 (j11 j12 j21 j22 a v1 v2 : Int) : Int :=
  let y1 := jv1 j11 j12 v1 v2
  let y2 := jv2 j21 j22 v1 v2
  (y1 * y1 + y2 * y2) + a * (v1 * v1 + v2 * v2)

/-- Bilinear form ⟨u, v⟩_{g_a} = ⟨J u, J v⟩ + a ⟨u, v⟩. -/
def pullbackBilin2 (j11 j12 j21 j22 a u1 u2 v1 v2 : Int) : Int :=
  let yu1 := jv1 j11 j12 u1 u2
  let yu2 := jv2 j21 j22 u1 u2
  let yv1 := jv1 j11 j12 v1 v2
  let yv2 := jv2 j21 j22 v1 v2
  (yu1 * yv1 + yu2 * yv2) + a * (u1 * v1 + u2 * v2)

private theorem sq_add (x y : Int) :
    (x + y) * (x + y) = x * x + y * y + 2 * (x * y) := by
  rw [zadd_mul, zmul_add, zmul_add, zmul_comm y x, ztwo_mul]
  exact zadd_outer_pair (x * x) (x * y) (x * y) (y * y)

/-- Lower bound: v^T (J^T J + a I) v ≥ a ||v||² unconditionally for all J, a, v. -/
theorem pullback_ge_ridge (j11 j12 j21 j22 a v1 v2 : Int) :
    a * (v1 * v1 + v2 * v2) ≤ pullbackQuad2 j11 j12 j21 j22 a v1 v2 := by
  unfold pullbackQuad2
  dsimp only
  have hJ : 0 ≤ jv1 j11 j12 v1 v2 * jv1 j11 j12 v1 v2 +
                jv2 j21 j22 v1 v2 * jv2 j21 j22 v1 v2 :=
    znonneg_add (zsq_nonneg _) (zsq_nonneg _)
  have h := zle_add_right hJ (a * (v1 * v1 + v2 * v2))
  rw [zzero_add] at h
  exact h

/-- Strict positive-definiteness of g_a = J^T J + a I for every a > 0 and non-zero v:
    Even when J is singular or zero (rank-collapsed), v^T g_a v > 0 strictly. -/
theorem pullback_strict_pos_def (j11 j12 j21 j22 a v1 v2 : Int)
    (ha : 0 < a) (hv : 0 < v1 * v1 + v2 * v2) :
    0 < pullbackQuad2 j11 j12 j21 j22 a v1 v2 := by
  have hprod : 0 < a * (v1 * v1 + v2 * v2) := zpos_mul ha hv
  exact zlt_of_lt_of_le hprod (pullback_ge_ridge j11 j12 j21 j22 a v1 v2)

/-- 2x2 determinant of rank-1 outer product u u^T vanishes identically (Wishart rank collapse). -/
def det2 (m11 m12 m21 m22 : Int) : Int := m11 * m22 - m12 * m21

private theorem rank1_diag_eq_off (u1 u2 : Int) :
    (u1 * u1) * (u2 * u2) = (u1 * u2) * (u2 * u1) := by
  rw [zmul_swap_pair u1 u1 u2 u2, zmul_comm u1 u2]

theorem rank1_outer_det_zero (u1 u2 : Int) :
    det2 (u1 * u1) (u1 * u2) (u2 * u1) (u2 * u2) = 0 := by
  unfold det2
  rw [rank1_diag_eq_off, zsub_self]

private theorem cancel_X_rearrange (X B C D : Int) :
    ((X + B) + (C + D)) - X = D + (B + C) := by
  rw [zsub_eq_add_neg]
  calc ((X + B) + (C + D)) + -X
      = (X + (B + (C + D))) + -X := congrArg (· + -X) (zadd_assoc _ _ _)
    _ = ((B + (C + D)) + X) + -X := congrArg (· + -X) (zadd_comm _ _)
    _ = (B + (C + D)) + (X + -X) := zadd_assoc _ _ _
    _ = (B + (C + D)) + 0 := by rw [zadd_neg_self]
    _ = B + (C + D) := zadd_zero _
    _ = B + (D + C) := congrArg (B + ·) (zadd_comm _ _)
    _ = (B + D) + C := (zadd_assoc _ _ _).symm
    _ = (D + B) + C := congrArg (· + C) (zadd_comm _ _)
    _ = D + (B + C) := zadd_assoc _ _ _

/-- Exact Wishart ridge determinant identity:
    det(u u^T + a I) = a² + a (u1² + u2²). -/
theorem wishart_ridge_det_identity (u1 u2 a : Int) :
    det2 (u1 * u1 + a) (u1 * u2) (u2 * u1) (u2 * u2 + a) =
    a * a + a * (u1 * u1 + u2 * u2) := by
  unfold det2
  rw [zadd_mul, zmul_add, zmul_add, rank1_diag_eq_off, zmul_comm (u1 * u1) a,
      cancel_X_rearrange, ← zmul_add]

/-- Strict non-singularity of rank-1 Wishart pullback for every a > 0. -/
theorem wishart_ridge_det_pos (u1 u2 a : Int) (ha : 0 < a) :
    0 < det2 (u1 * u1 + a) (u1 * u2) (u2 * u1) (u2 * u2 + a) := by
  rw [wishart_ridge_det_identity]
  have h1 : 0 < a * a := zpos_mul ha ha
  have hu : 0 ≤ u1 * u1 + u2 * u2 := znonneg_add (zsq_nonneg u1) (zsq_nonneg u2)
  have h2 : 0 ≤ a * (u1 * u1 + u2 * u2) := znonneg_mul (zle_of_lt ha) hu
  have h3 := zle_add_left h2 (a * a)
  rw [zadd_zero] at h3
  exact zlt_of_lt_of_le h1 h3

private theorem lin2_add (r1 r2 w1 w2 d1 d2 : Int) :
    r1 * (w1 + d1) + r2 * (w2 + d2) = (r1 * w1 + r2 * w2) + (r1 * d1 + r2 * d2) := by
  rw [zmul_add, zmul_add]
  exact zadd_four_swap _ _ _ _

private theorem jv1_add (j11 j12 u1 u2 v1 v2 : Int) :
    jv1 j11 j12 (u1 + v1) (u2 + v2) = jv1 j11 j12 u1 u2 + jv1 j11 j12 v1 v2 :=
  lin2_add j11 j12 u1 u2 v1 v2

private theorem jv2_add (j21 j22 u1 u2 v1 v2 : Int) :
    jv2 j21 j22 (u1 + v1) (u2 + v2) = jv2 j21 j22 u1 u2 + jv2 j21 j22 v1 v2 :=
  lin2_add j21 j22 u1 u2 v1 v2

/--
  Exact orthogonal micro-plasticity non-interference:
  If an adapter update δ lies in ker(J) (i.e. J δ = 0), then linearised base
  outputs J(w + δ) = J(w) are identically preserved.
-/
theorem orthogonal_adapter_preserves_output (j11 j12 j21 j22 w1 w2 d1 d2 : Int)
    (hker1 : jv1 j11 j12 d1 d2 = 0) (hker2 : jv2 j21 j22 d1 d2 = 0) :
    jv1 j11 j12 (w1 + d1) (w2 + d2) = jv1 j11 j12 w1 w2 ∧
    jv2 j21 j22 (w1 + d1) (w2 + d2) = jv2 j21 j22 w1 w2 := by
  constructor
  · rw [jv1_add, hker1, zadd_zero]
  · rw [jv2_add, hker2, zadd_zero]

/--
  Kernel-orthogonal adapter energy identity:
  When J δ = 0, the Wishart pullback quadratic cost reduces purely to a · ||δ||².
-/
theorem orthogonal_adapter_pure_ridge_cost (j11 j12 j21 j22 a d1 d2 : Int)
    (hker1 : jv1 j11 j12 d1 d2 = 0) (hker2 : jv2 j21 j22 d1 d2 = 0) :
    pullbackQuad2 j11 j12 j21 j22 a d1 d2 = a * (d1 * d1 + d2 * d2) := by
  unfold pullbackQuad2
  dsimp only
  rw [hker1, hker2, zzero_mul, zadd_zero, zzero_add]

/--
  Exact g_a-orthogonal Pythagorean decomposition for multi-adapter composition:
  ||u + v||²_{g_a} = ||u||²_{g_a} + ||v||²_{g_a} + 2 ⟨u, v⟩_{g_a}.
  Hence g_a-orthogonal adapters compose with zero quadratic cross-interference.
-/
theorem pullback_polarization_identity (j11 j12 j21 j22 a u1 u2 v1 v2 : Int) :
    pullbackQuad2 j11 j12 j21 j22 a (u1 + v1) (u2 + v2) =
    pullbackQuad2 j11 j12 j21 j22 a u1 u2 +
    pullbackQuad2 j11 j12 j21 j22 a v1 v2 +
    2 * pullbackBilin2 j11 j12 j21 j22 a u1 u2 v1 v2 := by
  unfold pullbackQuad2 pullbackBilin2
  dsimp only
  rw [jv1_add, jv2_add, sq_add, sq_add, sq_add u1 v1, sq_add u2 v2,
      zadd_sum6, zadd_sum6, zmul_add, zmul_add, zadd_sum6,
      ← zmul_add 2, ← zmul_add 2]
  have h2a : a * (2 * (u1 * v1 + u2 * v2)) = 2 * (a * (u1 * v1 + u2 * v2)) := by
    rw [← zmul_assoc, zmul_comm a 2, zmul_assoc]
  rw [h2a, ← zmul_add 2]

/-- Corollary: g_a-orthogonal adapters satisfy exact Pythagorean risk additivity. -/
theorem pullback_pythagorean_orthogonal (j11 j12 j21 j22 a u1 u2 v1 v2 : Int)
    (horth : pullbackBilin2 j11 j12 j21 j22 a u1 u2 v1 v2 = 0) :
    pullbackQuad2 j11 j12 j21 j22 a (u1 + v1) (u2 + v2) =
    pullbackQuad2 j11 j12 j21 j22 a u1 u2 +
    pullbackQuad2 j11 j12 j21 j22 a v1 v2 := by
  rw [pullback_polarization_identity, horth, zmul_zero, zadd_zero]

end HoneCore.Wishart
