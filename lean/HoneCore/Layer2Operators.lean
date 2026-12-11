import HoneCore.Arith
import HoneCore.GaugeInvariance
import HoneCore.ContractiveRefinement

/-!
# HoneCore.Layer2Operators

Machine-checked Pure-`Init` Lean 4.36.0 certificates for the Layer-2 operator mechanisms
of the Hone statistical refinement architecture (zero Mathlib, zero `sorry`, literal `[]` axioms):

- Exact rank-1 Woodbury / Sherman-Morrison fast-weight compilation & reversibility (H8),
- Exact multigrid Galerkin coarse-grid energy conservation & restriction-prolongation adjointness (H9),
- Exact data-gauge quotient loss & empirical risk orbit invariance (H10),
- Exact structured orthogonal Cayley/Givens & Householder norm preservation and involution (H11),
- Exact delta-sparse linear incremental propagation & settled-coordinate zero-work identity (H12),
- Exact neuro-algebraic proximal projection non-expansiveness & composed geometric contraction (H13),
- Exact implicit fixed-point sensitivity envelope & proof-carrying orthogonal patch additivity (H14).
-/

namespace HoneCore.Layer2

open HoneCore.Arith
open HoneCore.Gauge
open HoneCore.Refinement

/-! ## H8: Algebraic Fast-Weight Compilation (Exact Woodbury / Wishart Rank-1 Operator) -/

/-- Forward action of rank-1 Wishart-regularized operator (a*I + u u^T) on (v1, v2), x-coordinate. -/
def woodburyFwdX (a u1 u2 v1 v2 : Int) : Int :=
  a * v1 + dot2 u1 u2 v1 v2 * u1

/-- Forward action of rank-1 Wishart-regularized operator (a*I + u u^T) on (v1, v2), y-coordinate. -/
def woodburyFwdY (a u1 u2 v1 v2 : Int) : Int :=
  a * v2 + dot2 u1 u2 v1 v2 * u2

/-- Cleared-denominator Woodbury inverse operator (a + ||u||^2)*y - <u,y>*u, x-coordinate. -/
def woodburyInvScaledX (a u1 u2 y1 y2 : Int) : Int :=
  (a + normSq2 u1 u2) * y1 - dot2 u1 u2 y1 y2 * u1

/-- Cleared-denominator Woodbury inverse operator (a + ||u||^2)*y - <u,y>*u, y-coordinate. -/
def woodburyInvScaledY (a u1 u2 y1 y2 : Int) : Int :=
  (a + normSq2 u1 u2) * y2 - dot2 u1 u2 y1 y2 * u2

/-- Inner projection identity: <u, (a*I + u u^T) v> = (a + ||u||^2) * <u, v>. -/
theorem woodbury_inner_proj (a u1 u2 v1 v2 : Int) :
    dot2 u1 u2 (woodburyFwdX a u1 u2 v1 v2) (woodburyFwdY a u1 u2 v1 v2) =
    (a + normSq2 u1 u2) * dot2 u1 u2 v1 v2 := by
  unfold woodburyFwdX woodburyFwdY
  unfold dot2 normSq2
  rw [zmul_add, zmul_add,
      zadd_four_swap (u1 * (a * v1)) (u1 * ((u1 * v1 + u2 * v2) * u1))
                     (u2 * (a * v2)) (u2 * ((u1 * v1 + u2 * v2) * u2))]
  have h1 : u1 * (a * v1) + u2 * (a * v2) = a * (u1 * v1 + u2 * v2) := by
    rw [← zmul_assoc u1 a v1, zmul_comm u1 a, zmul_assoc a u1 v1,
        ← zmul_assoc u2 a v2, zmul_comm u2 a, zmul_assoc a u2 v2, ← zmul_add]
  have h2 : u1 * ((u1 * v1 + u2 * v2) * u1) + u2 * ((u1 * v1 + u2 * v2) * u2) =
            (u1 * u1 + u2 * u2) * (u1 * v1 + u2 * v2) := by
    rw [zmul_comm u1 ((u1 * v1 + u2 * v2) * u1), zmul_assoc (u1 * v1 + u2 * v2) u1 u1,
        zmul_comm u2 ((u1 * v1 + u2 * v2) * u2), zmul_assoc (u1 * v1 + u2 * v2) u2 u2,
        ← zmul_add, zmul_comm (u1 * v1 + u2 * v2) (u1 * u1 + u2 * u2)]
  rw [h1, h2, ← zadd_mul]

/-- Exact cleared-denominator Sherman-Morrison-Woodbury inverse (x-coordinate). -/
theorem woodbury_rank1_exact_inverse_x (a u1 u2 v1 v2 : Int) :
    woodburyInvScaledX a u1 u2 (woodburyFwdX a u1 u2 v1 v2) (woodburyFwdY a u1 u2 v1 v2) =
    a * (a + normSq2 u1 u2) * v1 := by
  unfold woodburyInvScaledX
  rw [woodbury_inner_proj]
  unfold woodburyFwdX
  rw [zmul_add, zmul_assoc (a + normSq2 u1 u2) (dot2 u1 u2 v1 v2) u1,
      zsub_eq_add_neg, zadd_assoc, zadd_neg_self, zadd_zero,
      ← zmul_assoc (a + normSq2 u1 u2) a v1, zmul_comm (a + normSq2 u1 u2) a]

/-- Exact cleared-denominator Sherman-Morrison-Woodbury inverse (y-coordinate). -/
theorem woodbury_rank1_exact_inverse_y (a u1 u2 v1 v2 : Int) :
    woodburyInvScaledY a u1 u2 (woodburyFwdX a u1 u2 v1 v2) (woodburyFwdY a u1 u2 v1 v2) =
    a * (a + normSq2 u1 u2) * v2 := by
  unfold woodburyInvScaledY
  rw [woodbury_inner_proj]
  unfold woodburyFwdY
  rw [zmul_add, zmul_assoc (a + normSq2 u1 u2) (dot2 u1 u2 v1 v2) u2,
      zsub_eq_add_neg, zadd_assoc, zadd_neg_self, zadd_zero,
      ← zmul_assoc (a + normSq2 u1 u2) a v2, zmul_comm (a + normSq2 u1 u2) a]

/-- Strict positivity of the Wishart-Woodbury denominator a + ||u||^2 for any ridge a > 0. -/
theorem woodbury_denom_pos (a u1 u2 : Int) (ha : 0 < a) :
    0 < a + normSq2 u1 u2 := by
  have hle : a ≤ a + normSq2 u1 u2 := by
    have h0 := zle_add_left (normSq2_nonneg u1 u2) a
    rw [zadd_zero] at h0
    exact h0
  exact zlt_of_lt_of_le ha hle

/-- Exact reversibility of compiled rank-1 fast-weight update (x-coordinate). -/
theorem woodbury_exact_reversibility_x (a u1 u2 v1 v2 : Int) :
    woodburyFwdX a u1 u2 v1 v2 - dot2 u1 u2 v1 v2 * u1 = a * v1 := by
  unfold woodburyFwdX
  rw [zsub_eq_add_neg, zadd_assoc, zadd_neg_self, zadd_zero]

/-- Exact reversibility of compiled rank-1 fast-weight update (y-coordinate). -/
theorem woodbury_exact_reversibility_y (a u1 u2 v1 v2 : Int) :
    woodburyFwdY a u1 u2 v1 v2 - dot2 u1 u2 v1 v2 * u2 = a * v2 := by
  unfold woodburyFwdY
  rw [zsub_eq_add_neg, zadd_assoc, zadd_neg_self, zadd_zero]

/-! ## H9: Multigrid Coarse-to-Fine Renormalization (Galerkin Energy Conservation) -/

/-- Fine-grid symmetric quadratic form <x, A x> in 2D. -/
def fineEnergy2 (a11 a12 a22 x1 x2 : Int) : Int :=
  x1 * (a11 * x1 + a12 * x2) + x2 * (a12 * x1 + a22 * x2)

/-- Galerkin coarse operator P^T A P for prolongation P(c) = (c, c). -/
def coarseOp2 (a11 a12 a22 : Int) : Int :=
  (a11 + a12) + (a12 + a22)

/-- Exact Galerkin coarse-grid variational energy conservation: <P c, A (P c)> = (P^T A P) c^2. -/
theorem galerkin_coarse_energy_conservation (a11 a12 a22 c : Int) :
    fineEnergy2 a11 a12 a22 c c = coarseOp2 a11 a12 a22 * (c * c) := by
  unfold fineEnergy2 coarseOp2
  rw [← zadd_mul a11 a12 c, ← zadd_mul a12 a22 c,
      zmul_comm c ((a11 + a12) * c), zmul_assoc (a11 + a12) c c,
      zmul_comm c ((a12 + a22) * c), zmul_assoc (a12 + a22) c c,
      ← zadd_mul]

/-- Exact restriction-prolongation adjoint duality <A x, P c> = <R (A x), c>. -/
theorem multigrid_restriction_prolongation_adjoint (a11 a12 a22 x1 x2 c : Int) :
    dot2 (a11 * x1 + a12 * x2) (a12 * x1 + a22 * x2) c c =
    ((a11 * x1 + a12 * x2) + (a12 * x1 + a22 * x2)) * c := by
  unfold dot2
  rw [← zadd_mul]

/-! ## H10: Data-Gauge Quotient Training (Exact Orbit & Empirical Risk Invariance) -/

/-- Pointwise loss invariance on canonical quotient representatives. -/
theorem quotient_loss_orbit_invariance {α β γ : Type}
    (Q : α → β) (g : α → α) (L : β → γ)
    (hQ : ∀ x, Q (g x) = Q x) (x : α) :
    L (Q (g x)) = L (Q x) :=
  congrArg L (hQ x)

/-- Zero orbit-variation difference under integer-valued canonical quotient loss. -/
theorem quotient_loss_diff_zero {α β : Type}
    (Q : α → β) (g : α → α) (L : β → Int)
    (hQ : ∀ x, Q (g x) = Q x) (x : α) :
    L (Q (g x)) - L (Q x) = 0 := by
  rw [hQ x, zsub_self]

/-- Polymorphic empirical risk sum over a dataset list (zero axioms). -/
def riskSum {α : Type} (f : α → Nat) : List α → Nat
  | [] => 0
  | x :: xs => f x + riskSum f xs

/-- Dataset-level empirical risk invariance under arbitrary equivalence-class representative swaps. -/
theorem quotient_empirical_risk_invariant {α β : Type}
    (Q : α → β) (g : α → α) (L : β → Nat)
    (hQ : ∀ x, Q (g x) = Q x) :
    ∀ xs : List α,
      riskSum (fun x => L (Q (g x))) xs = riskSum (fun x => L (Q x)) xs
  | [] => rfl
  | x :: xs => by
      change L (Q (g x)) + riskSum (fun x => L (Q (g x))) xs =
             L (Q x) + riskSum (fun x => L (Q x)) xs
      rw [hQ x, quotient_empirical_risk_invariant Q g L hQ xs]

/-! ## H11: Fast Structured Orthogonal Cayley & Householder Operators -/

/-- Cleared-denominator 2D rational Cayley rotation, x-coordinate. -/
def cayleyX (c s x y : Int) : Int :=
  (c * c - s * s) * x - (2 * c * s) * y

/-- Cleared-denominator 2D rational Cayley rotation, y-coordinate. -/
def cayleyY (c s x y : Int) : Int :=
  (2 * c * s) * x + (c * c - s * s) * y

private theorem sq_sub_plus_four_prod (A B : Int) :
    (A - B) * (A - B) + (4 * A) * B = (A + B) * (A + B) := by
  have hL : (A - B) * (A - B) = (A * A + B * B) + -(2 * (A * B)) := by
    rw [zsub_mul, zmul_sub, zmul_sub, zmul_comm B A,
        zsub_eq_add_neg, zsub_eq_add_neg, zsub_eq_add_neg, zneg_add, zneg_neg,
        zadd_comm (-(A * B)) (B * B),
        zadd_four_swap (A * A) (-(A * B)) (B * B) (-(A * B)),
        ← zneg_add, ← ztwo_mul]
  have hR : (A + B) * (A + B) = (A * A + B * B) + 2 * (A * B) := by
    rw [zadd_mul, zmul_add, zmul_add, zmul_comm B A,
        zadd_comm (A * B) (B * B),
        zadd_four_swap (A * A) (A * B) (B * B) (A * B),
        ← ztwo_mul]
  have h4 : (4 * A) * B = 2 * (A * B) + 2 * (A * B) := by
    have h4eq : (4 : Int) = 2 + 2 := rfl
    rw [h4eq, zadd_mul, zadd_mul, zmul_assoc 2 A B]
  rw [hL, hR, h4, zadd_assoc, ← zadd_assoc (-(2 * (A * B))),
      zneg_add_self, zzero_add]

private theorem two_cs_sq (c s : Int) :
    (2 * c * s) * (2 * c * s) = (4 * (c * c)) * (s * s) := by
  have h4 : (2 : Int) * 2 = 4 := rfl
  calc (2 * c * s) * (2 * c * s)
      = ((2 * c) * (2 * c)) * (s * s) := zmul_swap_pair (2 * c) s (2 * c) s
    _ = ((2 * 2) * (c * c)) * (s * s) := by rw [zmul_swap_pair 2 c 2 c]
    _ = (4 * (c * c)) * (s * s) := by rw [h4]

/-- Exact Pythagorean factor identity for rational Cayley blocks: (c^2 - s^2)^2 + (2cs)^2 = (c^2 + s^2)^2. -/
theorem cayley_pythagorean_factor (c s : Int) :
    (c * c - s * s) * (c * c - s * s) + (2 * c * s) * (2 * c * s) =
    (c * c + s * s) * (c * c + s * s) := by
  rw [two_cs_sq]
  exact sq_sub_plus_four_prod (c * c) (s * s)

/-- Exact squared-norm preservation of a structured 2D Cayley rotation block (SO(2) by construction). -/
theorem cayley_block_normSq_preservation (c s x y : Int) :
    normSq2 (cayleyX c s x y) (cayleyY c s x y) =
    ((c * c + s * s) * (c * c + s * s)) * normSq2 x y := by
  change normSq2 (rope2X (c * c - s * s) (2 * c * s) x y)
                 (rope2Y (c * c - s * s) (2 * c * s) x y) = _
  rw [rope2_normSq_identity, cayley_pythagorean_factor]

/-- Exact inner-product preservation of a structured 2D Cayley rotation block. -/
theorem cayley_block_dot_preservation (c s x1 y1 x2 y2 : Int) :
    dot2 (cayleyX c s x1 y1) (cayleyY c s x1 y1) (cayleyX c s x2 y2) (cayleyY c s x2 y2) =
    ((c * c + s * s) * (c * c + s * s)) * dot2 x1 y1 x2 y2 := by
  change dot2 (rope2X (c * c - s * s) (2 * c * s) x1 y1)
              (rope2Y (c * c - s * s) (2 * c * s) x1 y1)
              (rope2X (c * c - s * s) (2 * c * s) x2 y2)
              (rope2Y (c * c - s * s) (2 * c * s) x2 y2) = _
  rw [rope2_dot_invariance, cayley_pythagorean_factor]

/-- Cleared-denominator 2D Householder reflection along u = (u1, u2), x-coordinate. -/
def hhX (u1 u2 x1 x2 : Int) : Int :=
  normSq2 u1 u2 * x1 - 2 * dot2 u1 u2 x1 x2 * u1

/-- Cleared-denominator 2D Householder reflection along u = (u1, u2), y-coordinate. -/
def hhY (u1 u2 x1 x2 : Int) : Int :=
  normSq2 u1 u2 * x2 - 2 * dot2 u1 u2 x1 x2 * u2

private theorem hh_coeff_x (u1 u2 x1 x2 : Int) :
    hhX u1 u2 x1 x2 = (u2 * u2 - u1 * u1) * x1 - (2 * u1 * u2) * x2 := by
  unfold hhX normSq2 dot2
  rw [zadd_mul, zmul_add 2 (u1 * x1) (u2 * x2), zadd_mul,
      zsub_eq_add_neg, zneg_add,
      zadd_four_swap (u1 * u1 * x1) (u2 * u2 * x1)
                     (-(2 * (u1 * x1) * u1)) (-(2 * (u2 * x2) * u1))]
  have hA : u1 * u1 * x1 + -(2 * (u1 * x1) * u1) = -(u1 * u1 * x1) := by
    have h2 : 2 * (u1 * x1) * u1 = u1 * u1 * x1 + u1 * u1 * x1 := by
      rw [ztwo_mul, zadd_mul]
      have hm : u1 * x1 * u1 = u1 * u1 * x1 := by
        rw [zmul_assoc u1 x1 u1, zmul_comm x1 u1, ← zmul_assoc u1 u1 x1]
      rw [hm]
    rw [h2, zneg_add, ← zadd_assoc, zadd_neg_self, zzero_add]
  have hB : 2 * (u2 * x2) * u1 = 2 * u1 * u2 * x2 := by
    calc 2 * (u2 * x2) * u1
        = 2 * (u2 * (x2 * u1)) := by rw [zmul_assoc 2 (u2 * x2) u1, zmul_assoc u2 x2 u1]
      _ = 2 * (u2 * (u1 * x2)) := by rw [zmul_comm x2 u1]
      _ = 2 * (u1 * u2 * x2) := by rw [← zmul_assoc u2 u1 x2, zmul_comm u2 u1]
      _ = 2 * u1 * u2 * x2 := by rw [← zmul_assoc 2 (u1 * u2) x2, ← zmul_assoc 2 u1 u2]
  rw [hA, hB, ← zadd_assoc (-(u1 * u1 * x1)) (u2 * u2 * x1),
      zadd_comm (-(u1 * u1 * x1)) (u2 * u2 * x1),
      ← zsub_eq_add_neg (u2 * u2 * x1) (u1 * u1 * x1), ← zsub_mul,
      ← zsub_eq_add_neg]

private theorem hh_coeff_y (u1 u2 x1 x2 : Int) :
    hhY u1 u2 x1 x2 = -((2 * u1 * u2) * x1 + (u2 * u2 - u1 * u1) * x2) := by
  unfold hhY normSq2 dot2
  rw [zadd_mul, zmul_add 2 (u1 * x1) (u2 * x2), zadd_mul,
      zsub_eq_add_neg, zneg_add,
      zadd_comm (u1 * u1 * x2) (u2 * u2 * x2),
      zadd_comm (-(2 * (u1 * x1) * u2)) (-(2 * (u2 * x2) * u2)),
      zadd_four_swap (u2 * u2 * x2) (u1 * u1 * x2)
                     (-(2 * (u2 * x2) * u2)) (-(2 * (u1 * x1) * u2))]
  have hA : u2 * u2 * x2 + -(2 * (u2 * x2) * u2) = -(u2 * u2 * x2) := by
    have h2 : 2 * (u2 * x2) * u2 = u2 * u2 * x2 + u2 * u2 * x2 := by
      rw [ztwo_mul, zadd_mul]
      have hm : u2 * x2 * u2 = u2 * u2 * x2 := by
        rw [zmul_assoc u2 x2 u2, zmul_comm x2 u2, ← zmul_assoc u2 u2 x2]
      rw [hm]
    rw [h2, zneg_add, ← zadd_assoc, zadd_neg_self, zzero_add]
  have hB : 2 * (u1 * x1) * u2 = 2 * u1 * u2 * x1 := by
    calc 2 * (u1 * x1) * u2
        = 2 * (u1 * (x1 * u2)) := by rw [zmul_assoc 2 (u1 * x1) u2, zmul_assoc u1 x1 u2]
      _ = 2 * (u1 * (u2 * x1)) := by rw [zmul_comm x1 u2]
      _ = 2 * (u1 * u2 * x1) := by rw [← zmul_assoc u1 u2 x1]
      _ = 2 * u1 * u2 * x1 := by rw [← zmul_assoc 2 (u1 * u2) x1, ← zmul_assoc 2 u1 u2]
  rw [hA, hB, zadd_comm (u1 * u1 * x2) (-(2 * u1 * u2 * x1)),
      ← zadd_assoc (-(u2 * u2 * x2)) (-(2 * u1 * u2 * x1)) (u1 * u1 * x2),
      zadd_comm (-(u2 * u2 * x2)) (-(2 * u1 * u2 * x1)),
      zadd_assoc (-(2 * u1 * u2 * x1)) (-(u2 * u2 * x2)) (u1 * u1 * x2)]
  have hneg : -(u2 * u2 * x2) + u1 * u1 * x2 = -((u2 * u2 - u1 * u1) * x2) := by
    rw [zsub_mul, zsub_eq_add_neg, zneg_add, zneg_neg]
  rw [hneg, ← zneg_add]

/-- Exact squared-norm preservation of a 2D Householder reflection (O(2) by construction). -/
theorem householder2_normSq_preservation (u1 u2 x1 x2 : Int) :
    normSq2 (hhX u1 u2 x1 x2) (hhY u1 u2 x1 x2) =
    (normSq2 u1 u2 * normSq2 u1 u2) * normSq2 x1 x2 := by
  rw [hh_coeff_x, hh_coeff_y]
  unfold normSq2
  rw [zneg_mul, zmul_neg, zneg_neg]
  change normSq2 (rope2X (u2 * u2 - u1 * u1) (2 * u1 * u2) x1 x2)
                 (rope2Y (u2 * u2 - u1 * u1) (2 * u1 * u2) x1 x2) =
         ((u1 * u1 + u2 * u2) * (u1 * u1 + u2 * u2)) * normSq2 x1 x2
  rw [rope2_normSq_identity]
  have hpyth : (u2 * u2 - u1 * u1) * (u2 * u2 - u1 * u1) + (2 * u1 * u2) * (2 * u1 * u2) =
               (u1 * u1 + u2 * u2) * (u1 * u1 + u2 * u2) := by
    have hcomm : 2 * u1 * u2 = 2 * u2 * u1 := by
      rw [zmul_assoc 2 u1 u2, zmul_comm u1 u2, ← zmul_assoc 2 u2 u1]
    rw [hcomm, cayley_pythagorean_factor u2 u1, zadd_comm (u2 * u2) (u1 * u1)]
  rw [hpyth]

private theorem hh_dot_neg (u1 u2 x1 x2 : Int) :
    dot2 u1 u2 (hhX u1 u2 x1 x2) (hhY u1 u2 x1 x2) =
    -(normSq2 u1 u2 * dot2 u1 u2 x1 x2) := by
  unfold hhX hhY
  unfold dot2 normSq2
  rw [zmul_sub, zmul_sub,
      zsub_eq_add_neg, zsub_eq_add_neg,
      zadd_four_swap (u1 * ((u1 * u1 + u2 * u2) * x1)) (-(u1 * (2 * (u1 * x1 + u2 * x2) * u1)))
                     (u2 * ((u1 * u1 + u2 * u2) * x2)) (-(u2 * (2 * (u1 * x1 + u2 * x2) * u2)))]
  have h1 : u1 * ((u1 * u1 + u2 * u2) * x1) + u2 * ((u1 * u1 + u2 * u2) * x2) =
            (u1 * u1 + u2 * u2) * (u1 * x1 + u2 * x2) := by
    rw [← zmul_assoc u1 (u1 * u1 + u2 * u2) x1, zmul_comm u1 (u1 * u1 + u2 * u2),
        zmul_assoc (u1 * u1 + u2 * u2) u1 x1,
        ← zmul_assoc u2 (u1 * u1 + u2 * u2) x2, zmul_comm u2 (u1 * u1 + u2 * u2),
        zmul_assoc (u1 * u1 + u2 * u2) u2 x2, ← zmul_add]
  have h2 : -(u1 * (2 * (u1 * x1 + u2 * x2) * u1)) + -(u2 * (2 * (u1 * x1 + u2 * x2) * u2)) =
            -(2 * ((u1 * u1 + u2 * u2) * (u1 * x1 + u2 * x2))) := by
    rw [← zneg_add]
    apply congrArg (fun z => -z)
    have ht1 : u1 * (2 * (u1 * x1 + u2 * x2) * u1) =
               2 * ((u1 * u1) * (u1 * x1 + u2 * x2)) := by
      calc u1 * (2 * (u1 * x1 + u2 * x2) * u1)
          = 2 * (u1 * ((u1 * x1 + u2 * x2) * u1)) := by
              rw [zmul_assoc 2 (u1 * x1 + u2 * x2) u1, ← zmul_assoc u1 2, zmul_comm u1 2, zmul_assoc 2 u1]
        _ = 2 * ((u1 * u1) * (u1 * x1 + u2 * x2)) := by
              rw [zmul_comm (u1 * x1 + u2 * x2) u1, ← zmul_assoc u1 u1 (u1 * x1 + u2 * x2)]
    have ht2 : u2 * (2 * (u1 * x1 + u2 * x2) * u2) =
               2 * ((u2 * u2) * (u1 * x1 + u2 * x2)) := by
      calc u2 * (2 * (u1 * x1 + u2 * x2) * u2)
          = 2 * (u2 * ((u1 * x1 + u2 * x2) * u2)) := by
              rw [zmul_assoc 2 (u1 * x1 + u2 * x2) u2, ← zmul_assoc u2 2, zmul_comm u2 2, zmul_assoc 2 u2]
        _ = 2 * ((u2 * u2) * (u1 * x1 + u2 * x2)) := by
              rw [zmul_comm (u1 * x1 + u2 * x2) u2, ← zmul_assoc u2 u2 (u1 * x1 + u2 * x2)]
    rw [ht1, ht2, ← zmul_add, ← zadd_mul]
  rw [h1, h2, ztwo_mul, zneg_add, ← zadd_assoc, zadd_neg_self, zzero_add]

/-- Exact Householder involution (x-coordinate): H_u(H_u(x)) = ||u||^4 * x. -/
theorem householder2_involution_x (u1 u2 x1 x2 : Int) :
    hhX u1 u2 (hhX u1 u2 x1 x2) (hhY u1 u2 x1 x2) =
    (normSq2 u1 u2 * normSq2 u1 u2) * x1 := by
  change normSq2 u1 u2 * hhX u1 u2 x1 x2 -
         2 * dot2 u1 u2 (hhX u1 u2 x1 x2) (hhY u1 u2 x1 x2) * u1 = _
  rw [hh_dot_neg]
  unfold hhX
  rw [zmul_sub, zmul_neg, zneg_mul, zsub_eq_add_neg, zneg_neg,
      ← zmul_assoc (normSq2 u1 u2) (normSq2 u1 u2) x1,
      zsub_eq_add_neg, zadd_assoc]
  have hcancel : -(normSq2 u1 u2 * (2 * dot2 u1 u2 x1 x2 * u1)) +
                 2 * (normSq2 u1 u2 * dot2 u1 u2 x1 x2) * u1 = 0 := by
    have heq : normSq2 u1 u2 * (2 * dot2 u1 u2 x1 x2 * u1) =
               2 * (normSq2 u1 u2 * dot2 u1 u2 x1 x2) * u1 := by
      rw [← zmul_assoc (normSq2 u1 u2) (2 * dot2 u1 u2 x1 x2) u1,
          ← zmul_assoc (normSq2 u1 u2) 2 (dot2 u1 u2 x1 x2),
          zmul_comm (normSq2 u1 u2) 2,
          zmul_assoc 2 (normSq2 u1 u2) (dot2 u1 u2 x1 x2)]
    rw [heq, zneg_add_self]
  rw [hcancel, zadd_zero]

/-- Exact Householder involution (y-coordinate): H_u(H_u(x)) = ||u||^4 * x. -/
theorem householder2_involution_y (u1 u2 x1 x2 : Int) :
    hhY u1 u2 (hhX u1 u2 x1 x2) (hhY u1 u2 x1 x2) =
    (normSq2 u1 u2 * normSq2 u1 u2) * x2 := by
  change normSq2 u1 u2 * hhY u1 u2 x1 x2 -
         2 * dot2 u1 u2 (hhX u1 u2 x1 x2) (hhY u1 u2 x1 x2) * u2 = _
  rw [hh_dot_neg]
  unfold hhY
  rw [zmul_sub, zmul_neg, zneg_mul, zsub_eq_add_neg, zneg_neg,
      ← zmul_assoc (normSq2 u1 u2) (normSq2 u1 u2) x2,
      zsub_eq_add_neg, zadd_assoc]
  have hcancel : -(normSq2 u1 u2 * (2 * dot2 u1 u2 x1 x2 * u2)) +
                 2 * (normSq2 u1 u2 * dot2 u1 u2 x1 x2) * u2 = 0 := by
    have heq : normSq2 u1 u2 * (2 * dot2 u1 u2 x1 x2 * u2) =
               2 * (normSq2 u1 u2 * dot2 u1 u2 x1 x2) * u2 := by
      rw [← zmul_assoc (normSq2 u1 u2) (2 * dot2 u1 u2 x1 x2) u2,
          ← zmul_assoc (normSq2 u1 u2) 2 (dot2 u1 u2 x1 x2),
          zmul_comm (normSq2 u1 u2) 2,
          zmul_assoc 2 (normSq2 u1 u2) (dot2 u1 u2 x1 x2)]
    rw [heq, zneg_add_self]
  rw [hcancel, zadd_zero]

/-! ## H12: Delta-Sparse / Event-Driven Predictive Refinement -/

/-- One row of a 2D linear operator. -/
def mat2Row (m11 m12 x1 x2 : Int) : Int := m11 * x1 + m12 * x2

/-- Exact delta propagation: M(x + Δx) - M(x) = M(Δx). -/
theorem linear_delta_update_exact (m11 m12 x1 x2 dx1 dx2 : Int) :
    mat2Row m11 m12 (x1 + dx1) (x2 + dx2) - mat2Row m11 m12 x1 x2 =
    mat2Row m11 m12 dx1 dx2 := by
  unfold mat2Row
  rw [zmul_add, zmul_add,
      zadd_four_swap (m11 * x1) (m11 * dx1) (m12 * x2) (m12 * dx2),
      zsub_eq_add_neg, zadd_comm (m11 * x1 + m12 * x2) (m11 * dx1 + m12 * dx2),
      zadd_assoc, zadd_neg_self, zadd_zero]

/-- Settled state (Δx = 0) produces identically zero incremental work. -/
theorem zero_delta_zero_work (m11 m12 : Int) :
    mat2Row m11 m12 0 0 = 0 := by
  unfold mat2Row
  rw [zmul_zero, zmul_zero, zadd_zero]

/-- Settled second coordinate (Δx_2 = 0) contributes identically zero reads/FLOPs. -/
theorem sparse_coord_zero_contrib (m11 m12 dx1 : Int) :
    mat2Row m11 m12 dx1 0 = m11 * dx1 := by
  unfold mat2Row
  rw [zmul_zero, zadd_zero]

/-! ## H13: Alternating Neuro-Algebraic Proximal Splitting -/

/-- Exact L2 non-expansiveness of orthogonal projection Π_1(x1, x2) = (x1, 0) onto a constraint subspace. -/
theorem subspace_proj_nonexpansive_2d (x1 x2 y1 y2 : Int) :
    normSq2 (x1 - y1) 0 ≤ normSq2 (x1 - y1) (x2 - y2) := by
  unfold normSq2
  rw [zmul_zero]
  exact zle_add_left (zsq_nonneg (x2 - y2)) ((x1 - y1) * (x1 - y1))

/-- Alternating neuro-algebraic loop Π_C ∘ T_θ preserves the exact geometric contraction envelope. -/
theorem prox_composed_contraction_nat (p q : Nat) (dRaw dProj : Nat → Nat)
    (hproj : ∀ k, dProj k ≤ dRaw k)
    (hT : ∀ k, q * dRaw (k + 1) ≤ p * dProj k) :
    ∀ n, q ^ n * dProj n ≤ p ^ n * dProj 0 := by
  apply geometric_contraction_nat p q dProj
  intro k
  exact Nat.le_trans (nat_mul_le_mul_left_af q (hproj (k + 1))) (hT k)

/-! ## H14: O(1)-Memory Implicit Fixed-Point Sensitivity & Proof-Carrying Orthogonal Patches -/

/-- Discrete Banach / Implicit Function Theorem fixed-point sensitivity envelope:
    if q * δ ≤ p * δ + q * eps with p ≤ q, then (q - p) * δ ≤ q * eps. -/
theorem fixed_point_perturbation_bound_nat (p q δ eps : Nat)
    (hpq : p ≤ q)
    (hfp : q * δ ≤ p * δ + q * eps) :
    (q - p) * δ ≤ q * eps := by
  have hsplit : p * δ + (q - p) * δ = q * δ := by
    rw [← nat_add_mul_af p (q - p) δ, nat_add_sub_of_le_af hpq]
  rw [← hsplit] at hfp
  exact nat_le_of_add_le_add_left_af hfp

/-- Two Wishart-orthogonal operator patches have identically zero output cross-interference. -/
theorem orthogonal_patches_zero_cross_term (s1 s2 w1x w1y w2x w2y : Int)
    (horth : dot2 w1x w1y w2x w2y = 0) :
    dot2 (s1 * w1x) (s1 * w1y) (s2 * w2x) (s2 * w2y) = 0 := by
  rw [dot2_scale_left]
  have hright : dot2 w1x w1y (s2 * w2x) (s2 * w2y) = s2 * dot2 w1x w1y w2x w2y := by
    unfold dot2
    rw [← zmul_assoc w1x s2 w2x, zmul_comm w1x s2, zmul_assoc s2 w1x w2x,
        ← zmul_assoc w1y s2 w2y, zmul_comm w1y s2, zmul_assoc s2 w1y w2y, ← zmul_add]
  rw [hright, horth, zmul_zero, zmul_zero]

/-- Exact additive energy compositionality of orthogonal proof-carrying operator patches. -/
theorem orthogonal_patches_additive_energy (s1 s2 w1x w1y w2x w2y : Int)
    (horth : dot2 w1x w1y w2x w2y = 0) :
    normSq2 (s1 * w1x + s2 * w2x) (s1 * w1y + s2 * w2y) =
    normSq2 (s1 * w1x) (s1 * w1y) + normSq2 (s2 * w2x) (s2 * w2y) := by
  have hzero := orthogonal_patches_zero_cross_term s1 s2 w1x w1y w2x w2y horth
  unfold normSq2 dot2 at *
  have hexp : ∀ a b : Int, (a + b) * (a + b) = (a * a + b * b) + 2 * (a * b) := by
    intro a b
    rw [zadd_mul, zmul_add, zmul_add, zmul_comm b a,
        zadd_comm (a * b) (b * b),
        zadd_four_swap (a * a) (a * b) (b * b) (a * b),
        ← ztwo_mul]
  rw [hexp (s1 * w1x) (s2 * w2x), hexp (s1 * w1y) (s2 * w2y),
      zadd_four_swap ((s1 * w1x) * (s1 * w1x) + (s2 * w2x) * (s2 * w2x))
                     (2 * ((s1 * w1x) * (s2 * w2x)))
                     ((s1 * w1y) * (s1 * w1y) + (s2 * w2y) * (s2 * w2y))
                     (2 * ((s1 * w1y) * (s2 * w2y))),
      ← zmul_add, hzero, zmul_zero, zadd_zero,
      zadd_four_swap ((s1 * w1x) * (s1 * w1x)) ((s2 * w2x) * (s2 * w2x))
                     ((s1 * w1y) * (s1 * w1y)) ((s2 * w2y) * (s2 * w2y))]

end HoneCore.Layer2
