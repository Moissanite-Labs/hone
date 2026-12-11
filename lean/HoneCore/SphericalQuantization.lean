/-
  HoneCore.SphericalQuantization
  Pure-Init Lean 4.36.0 constructive proofs (zero Mathlib, literal [] axioms)
  for bounded quantisation distortion under canonical spherical gauge vs un-gauged
  radial scaling, exact spherical Voronoi nearest-centroid <-> max-inner-product
  equivalence, zero-multiply ternary dot-product reduction, and constructive
  Gram-lift SO(2) invariance + Cauchy-Schwarz non-negativity.
-/

import HoneCore.GaugeInvariance

namespace HoneCore.Quantization

open HoneCore.Arith
open HoneCore.Gauge

/-- Squared quantisation error between two 2D vectors. -/
def errSq2 (w1 w2 q1 q2 : Int) : Int :=
  (w1 - q1) * (w1 - q1) + (w2 - q2) * (w2 - q2)

private theorem sq_sub (x y : Int) :
    (x - y) * (x - y) = x * x + y * y - 2 * (x * y) := by
  rw [zsub_mul, zmul_sub, zmul_sub, zmul_comm y x, ztwo_mul,
      zsub_eq_add_neg, zsub_eq_add_neg, zsub_eq_add_neg, zsub_eq_add_neg,
      zneg_add, zneg_neg, zneg_add]
  exact zadd_outer_pair (x * x) (-(x * y)) (-(x * y)) (y * y)

/-- Squared quantisation error expansion: ||w - c||² = ||w||² + ||c||² - 2 ⟨w, c⟩. -/
theorem errSq2_expand (w1 w2 c1 c2 : Int) :
    errSq2 w1 w2 c1 c2 =
    normSq2 w1 w2 + normSq2 c1 c2 - 2 * dot2 w1 w2 c1 c2 := by
  unfold errSq2 normSq2 dot2
  rw [sq_sub w1 c1, sq_sub w2 c2,
      zsub_eq_add_neg, zsub_eq_add_neg, zsub_eq_add_neg, zmul_add, zneg_add]
  exact zadd_sum6 _ _ _ _ _ _

/--
  Exact spherical Voronoi nearest-centroid equivalence (forward):
  On a canonical constant-radius sphere (||c||² = ||c'||²),
  greater inner product implies strictly/weakly smaller squared Euclidean distortion.
  Justifies zero-norm-correction max-dot SRAM LUT codebook assignment.
-/
theorem spherical_voronoi_max_dot_imp_min_err (w1 w2 c1 c2 d1 d2 : Int)
    (heqNorm : normSq2 c1 c2 = normSq2 d1 d2)
    (hdot : dot2 w1 w2 d1 d2 ≤ dot2 w1 w2 c1 c2) :
    errSq2 w1 w2 c1 c2 ≤ errSq2 w1 w2 d1 d2 := by
  rw [errSq2_expand, errSq2_expand, heqNorm]
  have h2 : 2 * dot2 w1 w2 d1 d2 ≤ 2 * dot2 w1 w2 c1 c2 :=
    zle_mul_nonneg_left (znonneg_ofNat 2) hdot
  have hneg : -(2 * dot2 w1 w2 c1 c2) ≤ -(2 * dot2 w1 w2 d1 d2) :=
    zneg_le_neg h2
  rw [zsub_eq_add_neg, zsub_eq_add_neg]
  exact zle_add_left hneg (normSq2 w1 w2 + normSq2 d1 d2)

/--
  Exact spherical Voronoi nearest-centroid equivalence (converse):
  On a canonical constant-radius sphere (||c||² = ||c'||²),
  smaller squared Euclidean distortion implies greater inner product.
-/
theorem spherical_voronoi_min_err_imp_max_dot (w1 w2 c1 c2 d1 d2 : Int)
    (heqNorm : normSq2 c1 c2 = normSq2 d1 d2)
    (herr : errSq2 w1 w2 c1 c2 ≤ errSq2 w1 w2 d1 d2) :
    dot2 w1 w2 d1 d2 ≤ dot2 w1 w2 c1 c2 := by
  rw [errSq2_expand, errSq2_expand, heqNorm, zsub_eq_add_neg, zsub_eq_add_neg] at herr
  have hneg : -(2 * dot2 w1 w2 c1 c2) ≤ -(2 * dot2 w1 w2 d1 d2) :=
    zle_of_add_le_add_left herr
  have h2 : 2 * dot2 w1 w2 d1 d2 ≤ 2 * dot2 w1 w2 c1 c2 :=
    zle_of_neg_le_neg hneg
  exact zle_of_two_mul_le h2

/--
  Un-gauged radial blow-up theorem:
  Scaling an un-gauged weight & its codebook grid by factor s inflates squared
  quantisation distortion quadratically: ||s·w - s·q||² = s² · ||w - q||².
-/
theorem ungauged_radial_distortion_amplification (s w1 w2 q1 q2 : Int) :
    errSq2 (s * w1) (s * w2) (s * q1) (s * q2) = s * s * errSq2 w1 w2 q1 q2 := by
  unfold errSq2
  rw [← zmul_sub, ← zmul_sub]
  exact normSq2_scale s (w1 - q1) (w2 - q2)

private theorem diff_sq_factor (h e : Int) :
    (h - e) * (h + e) = h * h - e * e := by
  rw [zsub_mul, zmul_add, zmul_add, zmul_comm e h,
      zsub_eq_add_neg, zsub_eq_add_neg, zneg_add]
  calc (h * h + h * e) + (-(h * e) + -(e * e))
      = h * h + (h * e + (-(h * e) + -(e * e))) := zadd_assoc _ _ _
    _ = h * h + ((h * e + -(h * e)) + -(e * e)) := congrArg (h * h + ·) (zadd_assoc _ _ _).symm
    _ = h * h + (0 + -(e * e)) := by rw [zadd_neg_self]
    _ = h * h + -(e * e) := by rw [zzero_add]

/--
  Canonical bounded coordinatewise distortion envelope:
  If each coordinate residual satisfies -h ≤ w_i - q_i ≤ h,
  then squared 2D distortion is bounded by 2 h², independent of any upstream gauge factor.
-/
theorem canonical_bounded_distortion_2d (w1 w2 q1 q2 h : Int)
    (h1l : -h ≤ w1 - q1) (h1u : w1 - q1 ≤ h)
    (h2l : -h ≤ w2 - q2) (h2u : w2 - q2 ≤ h) :
    errSq2 w1 w2 q1 q2 ≤ 2 * (h * h) := by
  have hsqBound : ∀ e : Int, -h ≤ e → e ≤ h → e * e ≤ h * h := by
    intro e hl hu
    have hnonneg1 : 0 ≤ h - e := znonneg_diff_of_le hu
    have hnonneg2 : 0 ≤ h + e := by
      have hsub : 0 ≤ e - (-h) := znonneg_diff_of_le hl
      rw [zsub_eq_add_neg, zneg_neg, zadd_comm] at hsub
      exact hsub
    have hprod : 0 ≤ (h - e) * (h + e) := znonneg_mul hnonneg1 hnonneg2
    rw [diff_sq_factor] at hprod
    exact zle_of_nonneg_diff hprod
  unfold errSq2
  rw [ztwo_mul]
  exact zle_add_both (hsqBound (w1 - q1) h1l h1u) (hsqBound (w2 - q2) h2l h2u)

/-- Native ternary weight alphabet {-1, 0, +1} for multiplier-free SRAM kernels. -/
inductive Trit where
  | neg : Trit
  | zero : Trit
  | pos : Trit

/-- Integer value of a ternary weight. -/
def Trit.toInt : Trit → Int
  | .neg => -1
  | .zero => 0
  | .pos => 1

/-- Standard multiply-accumulate dot product with ternary weights. -/
def ternaryMac : List (Trit × Int) → Int
  | [] => 0
  | (t, x) :: xs => t.toInt * x + ternaryMac xs

/-- Multiplier-free positive-channel sum (explicit match, zero axioms). -/
def ternaryPosSum : List (Trit × Int) → Int
  | [] => 0
  | (.neg, _) :: xs => ternaryPosSum xs
  | (.zero, _) :: xs => ternaryPosSum xs
  | (.pos, x) :: xs => x + ternaryPosSum xs

/-- Multiplier-free negative-channel sum (explicit match, zero axioms). -/
def ternaryNegSum : List (Trit × Int) → Int
  | [] => 0
  | (.neg, x) :: xs => x + ternaryNegSum xs
  | (.zero, _) :: xs => ternaryNegSum xs
  | (.pos, _) :: xs => ternaryNegSum xs

/--
  Exact multiplier-free SRAM ternary kernel equivalence:
  ∑_i q_i · x_i = (∑_{q_i = +1} x_i) - (∑_{q_i = -1} x_i) identically over ℤ.
-/
theorem ternary_mac_eq_add_sub :
    ∀ xs : List (Trit × Int),
    ternaryMac xs = ternaryPosSum xs - ternaryNegSum xs
  | [] => rfl
  | (.pos, x) :: xs => by
      have ih := ternary_mac_eq_add_sub xs
      change 1 * x + ternaryMac xs = (x + ternaryPosSum xs) - ternaryNegSum xs
      rw [zone_mul, ih, zsub_eq_add_neg, zsub_eq_add_neg, zadd_assoc]
  | (.zero, x) :: xs => by
      have ih := ternary_mac_eq_add_sub xs
      change 0 * x + ternaryMac xs = ternaryPosSum xs - ternaryNegSum xs
      rw [zzero_mul, zzero_add, ih]
  | (.neg, x) :: xs => by
      have ih := ternary_mac_eq_add_sub xs
      change (-1 : Int) * x + ternaryMac xs = ternaryPosSum xs - (x + ternaryNegSum xs)
      rw [zneg_mul, zone_mul, ih, zsub_eq_add_neg, zsub_eq_add_neg, zneg_add]
      calc -x + (ternaryPosSum xs + -ternaryNegSum xs)
          = (-x + ternaryPosSum xs) + -ternaryNegSum xs := (zadd_assoc _ _ _).symm
        _ = (ternaryPosSum xs + -x) + -ternaryNegSum xs := congrArg (· + -ternaryNegSum xs) (zadd_comm _ _)
        _ = ternaryPosSum xs + (-x + -ternaryNegSum xs) := zadd_assoc _ _ _

/-- 2-vector Gram determinant det(G(x, y)) = ||x||² ||y||² - ⟨x, y⟩². -/
def gramDet2 (x1 x2 y1 y2 : Int) : Int :=
  normSq2 x1 x2 * normSq2 y1 y2 - dot2 x1 x2 y1 y2 * dot2 x1 x2 y1 y2

private theorem lagrange_cancel (A1 A2 B1 B2 K : Int) :
    ((A1 + A2) + (B1 + B2)) - ((A1 + B2) + K) = (A2 + B1) - K := by
  have hre : (A1 + A2) + (B1 + B2) = (A1 + B2) + (A2 + B1) := by
    calc (A1 + A2) + (B1 + B2)
        = (A1 + A2) + (B2 + B1) := by rw [zadd_comm B1 B2]
      _ = (A1 + B2) + (A2 + B1) := zadd_four_swap A1 A2 B2 B1
  rw [hre, zsub_eq_add_neg, zsub_eq_add_neg, zneg_add]
  calc ((A1 + B2) + (A2 + B1)) + (-(A1 + B2) + -K)
      = ((A2 + B1) + (A1 + B2)) + (-(A1 + B2) + -K) := congrArg (· + _) (zadd_comm _ _)
    _ = (A2 + B1) + ((A1 + B2) + (-(A1 + B2) + -K)) := zadd_assoc _ _ _
    _ = (A2 + B1) + (((A1 + B2) + -(A1 + B2)) + -K) := congrArg ((A2 + B1) + ·) (zadd_assoc _ _ _).symm
    _ = (A2 + B1) + (0 + -K) := by rw [zadd_neg_self]
    _ = (A2 + B1) + -K := by rw [zzero_add]

/--
  Constructive Lagrange identity in ℤ:
  det(G(x, y)) = (x₁ y₂ - x₂ y₁)².
  Directly certifies non-negativity of the spherical Gram lift & Cauchy-Schwarz
  with zero axioms [].
-/
theorem gramDet2_lagrange_identity (x1 x2 y1 y2 : Int) :
    gramDet2 x1 x2 y1 y2 = (x1 * y2 - x2 * y1) * (x1 * y2 - x2 * y1) := by
  unfold gramDet2 normSq2 dot2
  have hL : (x1 * x1 + x2 * x2) * (y1 * y1 + y2 * y2) =
      ((x1 * y1) * (x1 * y1) + (x1 * y2) * (x1 * y2)) +
      ((x2 * y1) * (x2 * y1) + (x2 * y2) * (x2 * y2)) := by
    rw [zadd_mul, zmul_add, zmul_add,
        zmul_swap_pair x1 x1 y1 y1, zmul_swap_pair x1 x1 y2 y2,
        zmul_swap_pair x2 x2 y1 y1, zmul_swap_pair x2 x2 y2 y2]
  have hD : (x1 * y1 + x2 * y2) * (x1 * y1 + x2 * y2) =
      ((x1 * y1) * (x1 * y1) + (x2 * y2) * (x2 * y2)) +
      ((x1 * y1) * (x2 * y2) + (x2 * y2) * (x1 * y1)) := by
    rw [zadd_mul, zmul_add, zmul_add]
    exact zadd_outer_pair _ _ _ _
  have hR : (x1 * y2 - x2 * y1) * (x1 * y2 - x2 * y1) =
      ((x1 * y2) * (x1 * y2) + (x2 * y1) * (x2 * y1)) -
      ((x1 * y2) * (x2 * y1) + (x2 * y1) * (x1 * y2)) := by
    rw [zsub_mul, zmul_sub, zmul_sub,
        zsub_eq_add_neg, zsub_eq_add_neg, zsub_eq_add_neg, zsub_eq_add_neg,
        zneg_add, zneg_neg, zneg_add]
    exact zadd_outer_pair _ _ _ _
  have hcross : (x1 * y1) * (x2 * y2) = (x1 * y2) * (x2 * y1) := by
    rw [zmul_swap_pair x1 y1 x2 y2, zmul_comm y1 y2, ← zmul_swap_pair x1 y2 x2 y1]
  have hcross2 : (x2 * y2) * (x1 * y1) = (x2 * y1) * (x1 * y2) := by
    rw [zmul_comm (x2 * y2) (x1 * y1), hcross, zmul_comm (x1 * y2) (x2 * y1)]
  rw [hL, hD, hR, hcross, hcross2]
  exact lagrange_cancel _ _ _ _ _

/-- Exact Gram determinant non-negativity (constructive Cauchy-Schwarz). -/
theorem gramDet2_nonneg (x1 x2 y1 y2 : Int) :
    0 ≤ gramDet2 x1 x2 y1 y2 := by
  rw [gramDet2_lagrange_identity]
  exact zsq_nonneg _

/--
  Exact SO(2) Gram-lift invariance:
  det(G(R x, R y)) = (c² + s²)² · det(G(x, y)).
  Certifies that spherical relational Gram lifts are invariant under orthogonal
  basis rotations up to the exact squared rotation norm.
-/
theorem gramDet2_rope_invariance (c s x1 x2 y1 y2 : Int) :
    gramDet2 (rope2X c s x1 x2) (rope2Y c s x1 x2)
             (rope2X c s y1 y2) (rope2Y c s y1 y2) =
    (c * c + s * s) * (c * c + s * s) * gramDet2 x1 x2 y1 y2 := by
  unfold gramDet2
  rw [rope2_normSq_identity, rope2_normSq_identity, rope2_dot_invariance]
  rw [zmul_swap_pair (c * c + s * s) (normSq2 x1 x2) (c * c + s * s) (normSq2 y1 y2),
      zmul_swap_pair (c * c + s * s) (dot2 x1 x2 y1 y2) (c * c + s * s) (dot2 x1 x2 y1 y2),
      ← zmul_sub]

end HoneCore.Quantization
