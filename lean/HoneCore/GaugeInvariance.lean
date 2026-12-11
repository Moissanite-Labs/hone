/-
  HoneCore.GaugeInvariance
  Pure-Init Lean 4.36.0 constructive proofs (zero Mathlib, literal [] axioms)
  for canonical quotient-manifold scale invariance, SO(2) rotary norm/inner-product
  preservation, and exact zero-bit linear-RoPE key-bias gauge separation.
-/

import HoneCore.Arith

namespace HoneCore.Gauge

open HoneCore.Arith

/-- Squared Euclidean norm of a 2D integer block. -/
def normSq2 (x₁ x₂ : Int) : Int :=
  x₁ * x₁ + x₂ * x₂

/-- Euclidean inner product of two 2D integer blocks. -/
def dot2 (x₁ x₂ y₁ y₂ : Int) : Int :=
  x₁ * y₁ + x₂ * y₂

/-- Squared Euclidean norm of a 4D integer block. -/
def normSq4 (x₁ x₂ x₃ x₄ : Int) : Int :=
  x₁ * x₁ + x₂ * x₂ + x₃ * x₃ + x₄ * x₄

/-- Euclidean inner product of two 4D integer blocks. -/
def dot4 (x₁ x₂ x₃ x₄ y₁ y₂ y₃ y₄ : Int) : Int :=
  x₁ * y₁ + x₂ * y₂ + x₃ * y₃ + x₄ * y₄

/-- Integer-scaled 2D rotary (RoPE) block action R(c, s) on (x₁, x₂). -/
def rope2X (c s x₁ x₂ : Int) : Int := c * x₁ - s * x₂
def rope2Y (c s x₁ x₂ : Int) : Int := s * x₁ + c * x₂

private theorem cancel_uv (P Q U V : Int) :
    ((P - U) - V) + ((Q + U) + V) = P + Q := by
  rw [zsub_eq_add_neg, zsub_eq_add_neg]
  calc ((P + -U) + -V) + ((Q + U) + V)
      = (P + -U) + (-V + ((Q + U) + V)) := zadd_assoc _ _ _
    _ = (P + -U) + ((-V + V) + (Q + U)) := by
        rw [zadd_comm (Q + U) V, ← zadd_assoc (-V) V (Q + U)]
    _ = (P + -U) + (0 + (Q + U)) := by rw [zneg_add_self]
    _ = (P + -U) + (Q + U) := by rw [zzero_add]
    _ = P + (-U + (U + Q)) := by rw [zadd_assoc, zadd_comm Q U]
    _ = P + ((-U + U) + Q) := by rw [← zadd_assoc (-U) U Q]
    _ = P + (0 + Q) := by rw [zneg_add_self]
    _ = P + Q := by rw [zzero_add]

/-- Constructive square non-negativity (zero axioms []). -/
theorem int_sq_nonneg (a : Int) : 0 ≤ a * a :=
  zsq_nonneg a

/-- Squared norm of a 2D block is always non-negative. -/
theorem normSq2_nonneg (x₁ x₂ : Int) : 0 ≤ normSq2 x₁ x₂ :=
  znonneg_add (zsq_nonneg x₁) (zsq_nonneg x₂)

/-- Squared norm of a 4D block is always non-negative. -/
theorem normSq4_nonneg (x₁ x₂ x₃ x₄ : Int) : 0 ≤ normSq4 x₁ x₂ x₃ x₄ := by
  unfold normSq4
  exact znonneg_add
    (znonneg_add (znonneg_add (zsq_nonneg x₁) (zsq_nonneg x₂)) (zsq_nonneg x₃))
    (zsq_nonneg x₄)

/-- Radial scaling law for 2D squared norm: ||s·x||² = s²·||x||². -/
theorem normSq2_scale (s x₁ x₂ : Int) :
    normSq2 (s * x₁) (s * x₂) = s * s * normSq2 x₁ x₂ := by
  unfold normSq2
  rw [zmul_swap_pair s x₁ s x₁, zmul_swap_pair s x₂ s x₂, ← zmul_add]

/-- Radial scaling law for 2D inner product: ⟨s·x, y⟩ = s·⟨x, y⟩. -/
theorem dot2_scale_left (s x₁ x₂ y₁ y₂ : Int) :
    dot2 (s * x₁) (s * x₂) y₁ y₂ = s * dot2 x₁ x₂ y₁ y₂ := by
  unfold dot2
  rw [zmul_assoc, zmul_assoc, ← zmul_add]

/--
  Canonical quotient-manifold scale invariance (cleared-denominator cosine similarity):
  Scaling a weight vector x by any radial factor s leaves the squared cosine ratio
  invariant: ⟨s·x, y⟩² · ||x||² = ⟨x, y⟩² · ||s·x||².
-/
theorem cosine_sq_gauge_invariant_2d (s x₁ x₂ y₁ y₂ : Int) :
    (dot2 (s * x₁) (s * x₂) y₁ y₂ * dot2 (s * x₁) (s * x₂) y₁ y₂) * normSq2 x₁ x₂ =
    (dot2 x₁ x₂ y₁ y₂ * dot2 x₁ x₂ y₁ y₂) * normSq2 (s * x₁) (s * x₂) := by
  rw [dot2_scale_left, normSq2_scale, zmul_swap_pair, zmul_comm (s * s), zmul_assoc]

/-- Radial scaling law for 4D squared norm: ||s·x||² = s²·||x||². -/
theorem normSq4_scale (s x₁ x₂ x₃ x₄ : Int) :
    normSq4 (s * x₁) (s * x₂) (s * x₃) (s * x₄) = s * s * normSq4 x₁ x₂ x₃ x₄ := by
  unfold normSq4
  rw [zmul_swap_pair s x₁ s x₁, zmul_swap_pair s x₂ s x₂,
      zmul_swap_pair s x₃ s x₃, zmul_swap_pair s x₄ s x₄,
      ← zmul_add, ← zmul_add, ← zmul_add]

/-- Radial scaling law for 4D inner product: ⟨s·x, y⟩ = s·⟨x, y⟩. -/
theorem dot4_scale_left (s x₁ x₂ x₃ x₄ y₁ y₂ y₃ y₄ : Int) :
    dot4 (s * x₁) (s * x₂) (s * x₃) (s * x₄) y₁ y₂ y₃ y₄ =
    s * dot4 x₁ x₂ x₃ x₄ y₁ y₂ y₃ y₄ := by
  unfold dot4
  rw [zmul_assoc, zmul_assoc, zmul_assoc, zmul_assoc,
      ← zmul_add, ← zmul_add, ← zmul_add]

/--
  Canonical 4D quotient-manifold scale invariance:
  ⟨s·x, y⟩² · ||x||² = ⟨x, y⟩² · ||s·x||² across arbitrary 4D blocks.
-/
theorem cosine_sq_gauge_invariant_4d (s x₁ x₂ x₃ x₄ y₁ y₂ y₃ y₄ : Int) :
    (dot4 (s * x₁) (s * x₂) (s * x₃) (s * x₄) y₁ y₂ y₃ y₄ *
     dot4 (s * x₁) (s * x₂) (s * x₃) (s * x₄) y₁ y₂ y₃ y₄) * normSq4 x₁ x₂ x₃ x₄ =
    (dot4 x₁ x₂ x₃ x₄ y₁ y₂ y₃ y₄ * dot4 x₁ x₂ x₃ x₄ y₁ y₂ y₃ y₄) *
    normSq4 (s * x₁) (s * x₂) (s * x₃) (s * x₄) := by
  rw [dot4_scale_left, normSq4_scale, zmul_swap_pair, zmul_comm (s * s), zmul_assoc]

/--
  Exact zero-bit linear-RoPE key-bias gauge separation (first coordinate):
  R_t(W_k h_t + b_k)_1 = R_t(W_k h_t)_1 + R_t(b_k)_1.
-/
theorem rope2_key_bias_split_x (c s x₁ x₂ b₁ b₂ : Int) :
    rope2X c s (x₁ + b₁) (x₂ + b₂) = rope2X c s x₁ x₂ + rope2X c s b₁ b₂ := by
  unfold rope2X
  rw [zmul_add, zmul_add,
      zsub_eq_add_neg, zsub_eq_add_neg, zsub_eq_add_neg, zneg_add]
  exact zadd_four_swap (c * x₁) (c * b₁) (-(s * x₂)) (-(s * b₂))

/--
  Exact zero-bit linear-RoPE key-bias gauge separation (second coordinate):
  R_t(W_k h_t + b_k)_2 = R_t(W_k h_t)_2 + R_t(b_k)_2.
-/
theorem rope2_key_bias_split_y (c s x₁ x₂ b₁ b₂ : Int) :
    rope2Y c s (x₁ + b₁) (x₂ + b₂) = rope2Y c s x₁ x₂ + rope2Y c s b₁ b₂ := by
  unfold rope2Y
  rw [zmul_add, zmul_add]
  exact zadd_four_swap (s * x₁) (s * b₁) (c * x₂) (c * b₂)

/--
  Exact rotary attention logit decomposition under pre-rotation key bias:
  ⟨q, R_t(x + b)⟩ = ⟨q, R_t(x)⟩ + ⟨q, R_t(b)⟩.
  Enables exact 0-bpw subtraction of static rotary bias before low-bit KV quantisation.
-/
theorem rope2_logit_bias_separation (c s q₁ q₂ x₁ x₂ b₁ b₂ : Int) :
    dot2 q₁ q₂ (rope2X c s (x₁ + b₁) (x₂ + b₂)) (rope2Y c s (x₁ + b₁) (x₂ + b₂)) =
    dot2 q₁ q₂ (rope2X c s x₁ x₂) (rope2Y c s x₁ x₂) +
    dot2 q₁ q₂ (rope2X c s b₁ b₂) (rope2Y c s b₁ b₂) := by
  rw [rope2_key_bias_split_x, rope2_key_bias_split_y]
  unfold dot2
  rw [zmul_add, zmul_add]
  exact zadd_four_swap _ _ _ _

/--
  Brahmagupta–Fibonacci exact rotary norm identity:
  ||R(c, s) x||² = (c² + s²) · ||x||².
  For unit rotations c² + s² = r², rotary phase transport is strictly isometric on S¹.
-/
theorem rope2_normSq_identity (c s x₁ x₂ : Int) :
    normSq2 (rope2X c s x₁ x₂) (rope2Y c s x₁ x₂) =
    (c * c + s * s) * normSq2 x₁ x₂ := by
  unfold normSq2 rope2X rope2Y
  have hsub : (c * x₁ - s * x₂) * (c * x₁ - s * x₂) =
      ((c * x₁) * (c * x₁) + (s * x₂) * (s * x₂) - (c * x₁) * (s * x₂)) - (s * x₂) * (c * x₁) := by
    rw [zsub_mul, zmul_sub, zmul_sub,
        zsub_eq_add_neg, zsub_eq_add_neg, zsub_eq_add_neg, zsub_eq_add_neg,
        zsub_eq_add_neg, zneg_add, zneg_neg]
    exact zadd_outer4 _ _ _ _
  have hadd : (s * x₁ + c * x₂) * (s * x₁ + c * x₂) =
      ((s * x₁) * (s * x₁) + (c * x₂) * (c * x₂) + (s * x₁) * (c * x₂)) + (c * x₂) * (s * x₁) := by
    rw [zadd_mul, zmul_add, zmul_add]
    exact zadd_outer4 _ _ _ _
  have hcross1 : (c * x₁) * (s * x₂) = (s * x₁) * (c * x₂) := by
    rw [zmul_swap_pair c x₁ s x₂, zmul_comm c s, ← zmul_swap_pair s x₁ c x₂]
  have hcross2 : (s * x₂) * (c * x₁) = (c * x₂) * (s * x₁) := by
    rw [zmul_comm (s * x₂) (c * x₁), hcross1, zmul_comm (s * x₁) (c * x₂)]
  rw [hsub, hadd, hcross1, hcross2, cancel_uv,
      zmul_swap_pair c x₁ c x₁, zmul_swap_pair s x₂ s x₂,
      zmul_swap_pair s x₁ s x₁, zmul_swap_pair c x₂ c x₂,
      zadd_mul, zmul_add, zmul_add]
  calc ((c * c) * (x₁ * x₁) + (s * s) * (x₂ * x₂)) +
       ((s * s) * (x₁ * x₁) + (c * c) * (x₂ * x₂))
      = ((c * c) * (x₁ * x₁) + (s * s) * (x₂ * x₂)) +
        ((c * c) * (x₂ * x₂) + (s * s) * (x₁ * x₁)) := by
          rw [zadd_comm ((s * s) * (x₁ * x₁))]
    _ = ((c * c) * (x₁ * x₁) + (c * c) * (x₂ * x₂)) +
        ((s * s) * (x₂ * x₂) + (s * s) * (x₁ * x₁)) := zadd_four_swap _ _ _ _
    _ = ((c * c) * (x₁ * x₁) + (c * c) * (x₂ * x₂)) +
        ((s * s) * (x₁ * x₁) + (s * s) * (x₂ * x₂)) := by
          rw [zadd_comm ((s * s) * (x₂ * x₂))]

/--
  Exact SO(2) rotary inner-product invariance:
  ⟨R(c, s) q, R(c, s) k⟩ = (c² + s²) · ⟨q, k⟩.
-/
theorem rope2_dot_invariance (c s q₁ q₂ k₁ k₂ : Int) :
    dot2 (rope2X c s q₁ q₂) (rope2Y c s q₁ q₂)
         (rope2X c s k₁ k₂) (rope2Y c s k₁ k₂) =
    (c * c + s * s) * dot2 q₁ q₂ k₁ k₂ := by
  unfold dot2 rope2X rope2Y
  have h1 : (c * q₁ - s * q₂) * (c * k₁ - s * k₂) =
      (((c * c) * (q₁ * k₁) + (s * s) * (q₂ * k₂)) - (c * s) * (q₁ * k₂)) - (c * s) * (q₂ * k₁) := by
    rw [zsub_mul, zmul_sub, zmul_sub,
        zmul_swap_pair c q₁ c k₁, zmul_swap_pair s q₂ s k₂,
        zmul_swap_pair c q₁ s k₂, zmul_swap_pair s q₂ c k₁, zmul_comm s c,
        zsub_eq_add_neg, zsub_eq_add_neg, zsub_eq_add_neg, zsub_eq_add_neg,
        zsub_eq_add_neg, zneg_add, zneg_neg]
    exact zadd_outer4 _ _ _ _
  have h2 : (s * q₁ + c * q₂) * (s * k₁ + c * k₂) =
      (((s * s) * (q₁ * k₁) + (c * c) * (q₂ * k₂)) + (c * s) * (q₁ * k₂)) + (c * s) * (q₂ * k₁) := by
    rw [zadd_mul, zmul_add, zmul_add,
        zmul_swap_pair s q₁ s k₁, zmul_swap_pair c q₂ c k₂,
        zmul_swap_pair s q₁ c k₂, zmul_comm s c, zmul_swap_pair c q₂ s k₁]
    exact zadd_outer4 _ _ _ _
  rw [h1, h2, cancel_uv, zadd_mul, zmul_add, zmul_add]
  calc ((c * c) * (q₁ * k₁) + (s * s) * (q₂ * k₂)) +
       ((s * s) * (q₁ * k₁) + (c * c) * (q₂ * k₂))
      = ((c * c) * (q₁ * k₁) + (s * s) * (q₂ * k₂)) +
        ((c * c) * (q₂ * k₂) + (s * s) * (q₁ * k₁)) := by
          rw [zadd_comm ((s * s) * (q₁ * k₁))]
    _ = ((c * c) * (q₁ * k₁) + (c * c) * (q₂ * k₂)) +
        ((s * s) * (q₂ * k₂) + (s * s) * (q₁ * k₁)) := zadd_four_swap _ _ _ _
    _ = ((c * c) * (q₁ * k₁) + (c * c) * (q₂ * k₂)) +
        ((s * s) * (q₁ * k₁) + (s * s) * (q₂ * k₂)) := by
          rw [zadd_comm ((s * s) * (q₂ * k₂))]

end HoneCore.Gauge
