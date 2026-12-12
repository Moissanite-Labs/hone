/-
  BraidedMlaRopeFlash.lean — Pure-Init Lean 4.36.0 (`[]` Axioms) Formalisation of:
  1. Constructive Signed Integers `Z` and Exact Positive-Denominator Rationals `Q`
     with zero `propext`, zero `Classical.choice`, zero `Quot.sound`, and zero external packages.
  2. Multi-Head Latent Attention (MLA) Low-Rank KV Absorption:
     - Arbitrary-dimension `List Z` / `List Q` bilinear rank-1 and rank-2 latent absorption
       `<q, W_UK c> == <W_UK^T q, c>` (`0` algebraic defect) and canonical `4 -> 1` witness `217/20`.
  3. Rational `SO(2)` Rotary Phase Blocks (`R(alpha, beta)` / Cayley `R(p, q)`), Non-Commutativity
     Obstruction to Post-Projection KV Absorption, and Decoupled Content-Positional Factorization:
     - Exact Pythagorean Cayley identity `(q^2 - p^2)^2 + (2 p q)^2 == (q^2 + p^2)^2`, `SO(2)` Gram
       orthogonality `R^T R == rho^2 I_2`, and relative-phase composition `<R_t u, R_s v> == <u, R_{s-t} v>`.
     - Exact closed-form commutator `[R(alpha, beta), W] = beta * [[-(b + c), a - d], [a - d, b + c]]`
       and Frobenius norm squared identity:
         `||[R(alpha, beta), W]||_F^2 == 2 * beta^2 * ((a - d)^2 + (b + c)^2)`.
     - Necessary and sufficient commutativity theorem: for any nontrivial phase `beta != 0`,
       `||[R, W]||_F^2 == 0 <-> (a == d /\ b + c == 0)` (conformal rotation-dilation). Every
       anisotropic diagonal up-projection `diag(a, d)` (`a != d`) strictly fails to commute
       (canonical witness `R(3/5, 4/5)` x `diag(2, 1)` => `||[R, W]||_F^2 = 32/25 > 0`), and
       position-dependent key leakage obstructs any static query-absorbed matrix across `t_1 != t_2`.
     - Exact Decoupled-RoPE orthogonal content/positional split `<q_s, k_t> = <W_UK^T q_s^nope, c_t>
       + <R_s q_s^pe, R_t k_t^pe>` (`0` phase-absorption leakage) + exact linear key-bias split
       `R_t(W_k h + b_k) == R_t(W_k h) + R_t b_k`.
  4. Flash Online-Softmax Projective Semigroup, Independent-Gauge Monoid, Drift, & Phase Amplification:
     - Exact joint projective rescaling invariance `(alpha N_1 + alpha N_2) / (alpha Z_1 + alpha Z_2)
       == (N_1 + N_2) / (Z_1 + Z_2)` (`O_full = 25/16` canonical witness).
     - Exact closed-form asymmetric rescaling drift identity:
         `(N_1 + alpha N_2)(Z_1 + Z_2) - (N_1 + N_2)(Z_1 + alpha Z_2) == (1 - alpha)(N_1 Z_2 - N_2 Z_1)`,
       proving nonzero drift whenever `alpha != 1` and `N_1 Z_2 != N_2 Z_1` (`-31/112` canonical witness),
       plus tile-1 weight-share inflation `(Z_1 + Z_2) / (Z_1 + alpha Z_2) > 1` (`32/21 > 1` for `0 < alpha < 1`)
       amplifying signed phase perturbations.
     - Arbitrary-length backward softmax Jacobian identity `D = <dO, O>` (`175/64` witness) and
       exact logit-gradient zero-sum conservation `sum_i dS_i == 0`.
     - Common-chart commutative semigroup (`SoftmaxTile`, `Z > 0`, nonempty summaries), independent
       two-gauge transition into a shared chart (`GaugedTile`, `gaugedMerge`), and commutative monoid
       with explicit `empty` identity and normalization guard (`SoftmaxSummary`, `summaryOutputQ`).
     - Scope: these theorems prove exact rational/integer algebraic identities over `Q`/`Z`, distinct
       from runtime arithmetic overhead or bit-for-bit IEEE-754 floating-point equivalence.
-/

namespace BraidedMlaRopeFlash

/-! ## Section 1: Pure-`Init` Natural-Number Helpers (Zero `propext`) -/

private theorem nat_add_mul_local (a b c : Nat) : (a + b) * c = a * c + b * c := by
  rw [Nat.mul_comm (a + b) c, Nat.mul_add, Nat.mul_comm c a, Nat.mul_comm c b]

private theorem nat_mul_assoc_local (a b : Nat) : ∀ (c : Nat), (a * b) * c = a * (b * c)
  | 0 => rfl
  | c + 1 => by
    rw [Nat.mul_succ (a * b) c, Nat.mul_succ b c, Nat.mul_add a (b * c) b, nat_mul_assoc_local a b c]

private theorem nat_add4_swap (a b c d : Nat) : (a + b) + (c + d) = (a + c) + (b + d) := by
  rw [Nat.add_assoc, ← Nat.add_assoc b c d, Nat.add_comm b c, Nat.add_assoc c b d, ← Nat.add_assoc]

private theorem nat_add_right_cancel_local {a b : Nat} : ∀ {k}, a + k = b + k → a = b
  | 0, h => h
  | _ + 1, h => nat_add_right_cancel_local (Nat.succ.inj h)

private theorem nat_exists_eq_add_of_le_local {a b : Nat} (h : a ≤ b) : ∃ d, b = a + d := by
  induction h with
  | refl => exact ⟨0, rfl⟩
  | step _ ih =>
    obtain ⟨d, hd⟩ := ih
    exact ⟨d + 1, congrArg Nat.succ hd⟩

private theorem nat_le_of_add_le_add_right_local {a b k : Nat} (h : a + k ≤ b + k) : a ≤ b := by
  obtain ⟨d, hd⟩ := nat_exists_eq_add_of_le_local h
  have hre : (a + k) + d = (a + d) + k := by
    rw [Nat.add_assoc a k d, Nat.add_comm k d, ← Nat.add_assoc a d k]
  rw [hre] at hd
  have hba : b = a + d := nat_add_right_cancel_local hd
  rw [hba]
  exact Nat.le_add_right a d

private theorem nat_lt_of_add_lt_add_right_local {a b k : Nat} (h : a + k < b + k) : a < b := by
  have hle : (a + 1) + k ≤ b + k := by
    rw [Nat.add_assoc a 1 k, Nat.add_comm 1 k, ← Nat.add_assoc a k 1]
    exact Nat.succ_le_of_lt h
  exact nat_le_of_add_le_add_right_local hle

private theorem nat_mul_pos_local {a b : Nat} (ha : 0 < a) (hb : 0 < b) : 0 < a * b := by
  obtain ⟨ka, hka⟩ := nat_exists_eq_add_of_le_local (Nat.succ_le_of_lt ha)
  obtain ⟨kb, hkb⟩ := nat_exists_eq_add_of_le_local (Nat.succ_le_of_lt hb)
  rw [hka, hkb, Nat.one_add, Nat.one_add, Nat.succ_mul, Nat.add_succ]
  exact Nat.zero_lt_succ _

private theorem nat_beq_true_local : ∀ {x y : Nat}, Nat.beq x y = true → x = y
  | 0, 0, _ => rfl
  | 0, _ + 1, h => Bool.noConfusion h
  | _ + 1, 0, h => Bool.noConfusion h
  | _ + 1, _ + 1, h => congrArg Nat.succ (nat_beq_true_local h)

private theorem nat_ble_true_local : ∀ {x y : Nat}, Nat.ble x y = true → x ≤ y
  | 0, _, _ => Nat.zero_le _
  | _ + 1, 0, h => Bool.noConfusion h
  | _ + 1, _ + 1, h => Nat.succ_le_succ (nat_ble_true_local h)

/-! ## Section 2: Constructive Ordered Integral Domain `Z` (`p - n`, Literal `[]` Axioms) -/

set_option genInjectivity false in
structure Z where
  p : Nat
  n : Nat

namespace Z

def ofNat (k : Nat) : Z := ⟨k, 0⟩
def negOfNat (k : Nat) : Z := ⟨0, k⟩
def zero : Z := ⟨0, 0⟩
def one : Z := ⟨1, 0⟩
def two : Z := ⟨2, 0⟩
def add (a b : Z) : Z := ⟨a.p + b.p, a.n + b.n⟩
def neg (a : Z) : Z := ⟨a.n, a.p⟩
def sub (a b : Z) : Z := add a (neg b)
def mul (a b : Z) : Z := ⟨a.p * b.p + a.n * b.n, a.p * b.n + a.n * b.p⟩
def sq (a : Z) : Z := mul a a

def eq (a b : Z) : Prop := a.p + b.n = b.p + a.n
def le (a b : Z) : Prop := a.p + b.n ≤ b.p + a.n
def lt (a b : Z) : Prop := a.p + b.n < b.p + a.n

def eqBool (a b : Z) : Bool := Nat.beq (a.p + b.n) (b.p + a.n)
def leBool (a b : Z) : Bool := Nat.ble (a.p + b.n) (b.p + a.n)
def ltBool (a b : Z) : Bool := Nat.ble (a.p + b.n + 1) (b.p + a.n)

theorem eq_of_eqBool {a b : Z} (h : eqBool a b = true) : eq a b := nat_beq_true_local h
theorem le_of_leBool {a b : Z} (h : leBool a b = true) : le a b := nat_ble_true_local h
theorem lt_of_ltBool {a b : Z} (h : ltBool a b = true) : lt a b := nat_ble_true_local h

theorem eq_refl (a : Z) : eq a a := rfl
theorem eq_symm {a b : Z} (h : eq a b) : eq b a := h.symm

theorem eq_trans {a b c : Z} (h1 : eq a b) (h2 : eq b c) : eq a c := by
  unfold eq at *
  have hsum : (a.p + b.n) + (b.p + c.n) = (b.p + a.n) + (c.p + b.n) := by rw [h1, h2]
  have hl : (a.p + b.n) + (b.p + c.n) = (a.p + c.n) + (b.p + b.n) := by
    rw [Nat.add_comm b.p c.n, nat_add4_swap a.p b.n c.n b.p, Nat.add_comm b.n b.p]
  have hr : (b.p + a.n) + (c.p + b.n) = (c.p + a.n) + (b.p + b.n) := by
    rw [Nat.add_comm b.p a.n, nat_add4_swap a.n b.p c.p b.n, Nat.add_comm a.n c.p]
  rw [hl, hr] at hsum
  exact nat_add_right_cancel_local hsum

theorem eq_add {a b c d : Z} (h1 : eq a b) (h2 : eq c d) : eq (add a c) (add b d) := by
  unfold eq add at *
  rw [nat_add4_swap a.p c.p b.n d.n, nat_add4_swap b.p d.p a.n c.n, h1, h2]

theorem eq_neg {a b : Z} (h : eq a b) : eq (neg a) (neg b) := by
  unfold eq neg at *
  rw [Nat.add_comm a.n b.p, Nat.add_comm b.n a.p]
  exact h.symm

theorem eq_sub {a b c d : Z} (h1 : eq a b) (h2 : eq c d) : eq (sub a c) (sub b d) :=
  eq_add h1 (eq_neg h2)

theorem add_comm (a b : Z) : eq (add a b) (add b a) := by
  unfold eq add
  rw [Nat.add_comm a.p b.p, Nat.add_comm a.n b.n]

theorem add_assoc (a b c : Z) : eq (add (add a b) c) (add a (add b c)) := by
  unfold eq add
  rw [Nat.add_assoc a.p b.p c.p, Nat.add_assoc a.n b.n c.n]

theorem add4_swap (a b c d : Z) : eq (add (add a b) (add c d)) (add (add a c) (add b d)) := by
  unfold eq add
  rw [nat_add4_swap a.p b.p c.p d.p, nat_add4_swap a.n b.n c.n d.n]

theorem add_zero (a : Z) : eq (add a zero) a := by
  unfold eq add zero
  rw [Nat.add_zero, Nat.add_zero]

theorem zero_add (a : Z) : eq (add zero a) a :=
  eq_trans (add_comm zero a) (add_zero a)

theorem add_neg_cancel (a : Z) : eq (add a (neg a)) zero := by
  unfold eq add neg zero
  rw [Nat.add_zero, Nat.zero_add, Nat.add_comm a.p a.n]

theorem neg_add_cancel (a : Z) : eq (add (neg a) a) zero :=
  eq_trans (add_comm (neg a) a) (add_neg_cancel a)

theorem neg_neg (a : Z) : eq (neg (neg a)) a := rfl
theorem neg_add (a b : Z) : eq (neg (add a b)) (add (neg a) (neg b)) := rfl
theorem neg_sub (a b : Z) : eq (neg (sub a b)) (sub b a) := add_comm (neg a) b
theorem sub_self (a : Z) : eq (sub a a) zero := add_neg_cancel a

theorem sub_add_cancel (a b : Z) : eq (add (sub a b) b) a :=
  eq_trans (add_assoc a (neg b) b) (eq_trans (eq_add (eq_refl a) (neg_add_cancel b)) (add_zero a))

theorem add_sub_cancel (a b : Z) : eq (sub (add a b) b) a :=
  eq_trans (add_assoc a b (neg b)) (eq_trans (eq_add (eq_refl a) (add_neg_cancel b)) (add_zero a))

theorem mul_comm (a b : Z) : eq (mul a b) (mul b a) := by
  unfold eq mul
  rw [Nat.mul_comm a.p b.p, Nat.mul_comm a.n b.n,
      Nat.mul_comm a.p b.n, Nat.mul_comm a.n b.p,
      Nat.add_comm (b.n * a.p) (b.p * a.n)]

theorem mul_zero (a : Z) : eq (mul a zero) zero := by
  unfold eq mul zero
  rw [Nat.mul_zero, Nat.mul_zero, Nat.add_zero, Nat.add_zero]

theorem zero_mul (a : Z) : eq (mul zero a) zero :=
  eq_trans (mul_comm zero a) (mul_zero a)

theorem mul_one (a : Z) : eq (mul a one) a := by
  unfold eq mul one
  rw [Nat.mul_one, Nat.mul_zero, Nat.mul_zero, Nat.mul_one, Nat.add_zero, Nat.zero_add]

theorem one_mul (a : Z) : eq (mul one a) a :=
  eq_trans (mul_comm one a) (mul_one a)

theorem mul_add (a b c : Z) : eq (mul a (add b c)) (add (mul a b) (mul a c)) := by
  unfold eq mul add
  rw [Nat.mul_add, Nat.mul_add, Nat.mul_add, Nat.mul_add]
  rw [nat_add4_swap (a.p * b.p) (a.p * c.p) (a.n * b.n) (a.n * c.n)]
  rw [nat_add4_swap (a.p * b.n) (a.p * c.n) (a.n * b.p) (a.n * c.p)]

theorem add_mul (a b c : Z) : eq (mul (add a b) c) (add (mul a c) (mul b c)) :=
  eq_trans (mul_comm (add a b) c)
    (eq_trans (mul_add c a b) (eq_add (mul_comm c a) (mul_comm c b)))

theorem mul_neg_right (a b : Z) : eq (mul a (neg b)) (neg (mul a b)) := by
  unfold eq mul neg
  rw [Nat.add_comm (a.p * b.p) (a.n * b.n), Nat.add_comm (a.p * b.n) (a.n * b.p)]

theorem mul_neg_left (a b : Z) : eq (mul (neg a) b) (neg (mul a b)) :=
  eq_trans (mul_comm (neg a) b) (eq_trans (mul_neg_right b a) (eq_neg (mul_comm b a)))

theorem neg_mul_neg (a b : Z) : eq (mul (neg a) (neg b)) (mul a b) :=
  eq_trans (mul_neg_left a (neg b)) (eq_trans (eq_neg (mul_neg_right a b)) (neg_neg (mul a b)))

theorem mul_sub (a b c : Z) : eq (mul a (sub b c)) (sub (mul a b) (mul a c)) :=
  eq_trans (mul_add a b (neg c)) (eq_add (eq_refl _) (mul_neg_right a c))

theorem sub_mul (a b c : Z) : eq (mul (sub a b) c) (sub (mul a c) (mul b c)) :=
  eq_trans (add_mul a (neg b) c) (eq_add (eq_refl _) (mul_neg_left b c))

theorem eq_mul_right {a b : Z} (c : Z) (h : eq a b) : eq (mul a c) (mul b c) := by
  change a.p + b.n = b.p + a.n at h
  change (a.p * c.p + a.n * c.n) + (b.p * c.n + b.n * c.p)
       = (b.p * c.p + b.n * c.n) + (a.p * c.n + a.n * c.p)
  have h1 : (a.p + b.n) * c.p = (b.p + a.n) * c.p := congrArg (fun t => t * c.p) h
  have h2 : (b.p + a.n) * c.n = (a.p + b.n) * c.n := congrArg (fun t => t * c.n) h.symm
  rw [nat_add_mul_local, nat_add_mul_local] at h1 h2
  have hsum : (a.p * c.p + b.n * c.p) + (b.p * c.n + a.n * c.n) =
              (b.p * c.p + a.n * c.p) + (a.p * c.n + b.n * c.n) := by rw [h1, h2]
  rw [nat_add4_swap (a.p * c.p) (b.n * c.p) (b.p * c.n) (a.n * c.n)] at hsum
  rw [nat_add4_swap (b.p * c.p) (a.n * c.p) (a.p * c.n) (b.n * c.n)] at hsum
  rw [Nat.add_comm (a.p * c.p) (b.p * c.n)] at hsum
  have hl :
      (a.p * c.p + a.n * c.n) + (b.p * c.n + b.n * c.p)
      = (b.p * c.n + a.p * c.p) + (b.n * c.p + a.n * c.n) := by
    rw [nat_add4_swap (a.p * c.p) (a.n * c.n) (b.p * c.n) (b.n * c.p),
        Nat.add_comm (a.p * c.p) (b.p * c.n), Nat.add_comm (a.n * c.n) (b.n * c.p)]
  have hr :
      (b.p * c.p + b.n * c.n) + (a.p * c.n + a.n * c.p)
      = (b.p * c.p + a.p * c.n) + (a.n * c.p + b.n * c.n) := by
    rw [nat_add4_swap (b.p * c.p) (b.n * c.n) (a.p * c.n) (a.n * c.p),
        Nat.add_comm (b.n * c.n) (a.n * c.p)]
  rw [hl, hr]
  exact hsum

theorem eq_mul_left (a : Z) {b c : Z} (h : eq b c) : eq (mul a b) (mul a c) :=
  eq_trans (mul_comm a b) (eq_trans (eq_mul_right a h) (mul_comm c a))

theorem eq_mul {a b c d : Z} (h1 : eq a b) (h2 : eq c d) : eq (mul a c) (mul b d) :=
  eq_trans (eq_mul_right c h1) (eq_mul_left b h2)

theorem mul_assoc (a b c : Z) : eq (mul (mul a b) c) (mul a (mul b c)) := by
  unfold eq mul
  have lp : (a.p * b.p + a.n * b.n) * c.p + (a.p * b.n + a.n * b.p) * c.n =
      (a.p * (b.p * c.p) + a.p * (b.n * c.n)) + (a.n * (b.n * c.p) + a.n * (b.p * c.n)) := by
    rw [nat_add_mul_local, nat_add_mul_local,
        nat_mul_assoc_local, nat_mul_assoc_local, nat_mul_assoc_local, nat_mul_assoc_local]
    exact nat_add4_swap _ _ _ _
  have rp : a.p * (b.p * c.p + b.n * c.n) + a.n * (b.p * c.n + b.n * c.p) =
      (a.p * (b.p * c.p) + a.p * (b.n * c.n)) + (a.n * (b.n * c.p) + a.n * (b.p * c.n)) := by
    rw [Nat.mul_add, Nat.mul_add, Nat.add_comm (a.n * (b.p * c.n)) (a.n * (b.n * c.p))]
  have ln : (a.p * b.p + a.n * b.n) * c.n + (a.p * b.n + a.n * b.p) * c.p =
      (a.p * (b.p * c.n) + a.p * (b.n * c.p)) + (a.n * (b.p * c.p) + a.n * (b.n * c.n)) := by
    rw [nat_add_mul_local, nat_add_mul_local,
        nat_mul_assoc_local, nat_mul_assoc_local, nat_mul_assoc_local, nat_mul_assoc_local]
    rw [nat_add4_swap (a.p * (b.p * c.n)) (a.n * (b.n * c.n))
                      (a.p * (b.n * c.p)) (a.n * (b.p * c.p)),
        Nat.add_comm (a.n * (b.n * c.n)) (a.n * (b.p * c.p))]
  have rn : a.p * (b.p * c.n + b.n * c.p) + a.n * (b.p * c.p + b.n * c.n) =
      (a.p * (b.p * c.n) + a.p * (b.n * c.p)) + (a.n * (b.p * c.p) + a.n * (b.n * c.n)) := by
    rw [Nat.mul_add, Nat.mul_add]
  rw [lp, rp, ln, rn]

theorem ofNat_mul (a b : Nat) : eq (ofNat (a * b)) (mul (ofNat a) (ofNat b)) := by
  change (a * b) + (0 + 0 * b) = a * b
  rw [Nat.zero_mul, Nat.add_zero]

theorem le_refl (a : Z) : le a a := Nat.le_refl _

theorem le_of_eq {a b : Z} (h : eq a b) : le a b := by
  unfold eq le at *
  rw [h]
  exact Nat.le_refl _

theorem le_of_lt {a b : Z} (h : lt a b) : le a b := Nat.le_of_lt h

theorem le_trans {a b c : Z} (h1 : le a b) (h2 : le b c) : le a c := by
  unfold le at *
  have hsum : (a.p + b.n) + (b.p + c.n) ≤ (b.p + a.n) + (c.p + b.n) := Nat.add_le_add h1 h2
  have hl : (a.p + b.n) + (b.p + c.n) = (a.p + c.n) + (b.p + b.n) := by
    rw [Nat.add_comm b.p c.n, nat_add4_swap a.p b.n c.n b.p, Nat.add_comm b.n b.p]
  have hr : (b.p + a.n) + (c.p + b.n) = (c.p + a.n) + (b.p + b.n) := by
    rw [Nat.add_comm b.p a.n, nat_add4_swap a.n b.p c.p b.n, Nat.add_comm a.n c.p]
  rw [hl, hr] at hsum
  exact nat_le_of_add_le_add_right_local hsum

theorem lt_of_le_of_lt {a b c : Z} (h1 : le a b) (h2 : lt b c) : lt a c := by
  unfold le lt at *
  have hsum : (a.p + b.n) + (b.p + c.n) < (b.p + a.n) + (c.p + b.n) :=
    Nat.add_lt_add_of_le_of_lt h1 h2
  have hl : (a.p + b.n) + (b.p + c.n) = (a.p + c.n) + (b.p + b.n) := by
    rw [Nat.add_comm b.p c.n, nat_add4_swap a.p b.n c.n b.p, Nat.add_comm b.n b.p]
  have hr : (b.p + a.n) + (c.p + b.n) = (c.p + a.n) + (b.p + b.n) := by
    rw [Nat.add_comm b.p a.n, nat_add4_swap a.n b.p c.p b.n, Nat.add_comm a.n c.p]
  rw [hl, hr] at hsum
  exact nat_lt_of_add_lt_add_right_local hsum

theorem lt_of_lt_of_le {a b c : Z} (h1 : lt a b) (h2 : le b c) : lt a c := by
  unfold le lt at *
  have hsum : (a.p + b.n) + (b.p + c.n) < (b.p + a.n) + (c.p + b.n) :=
    Nat.add_lt_add_of_lt_of_le h1 h2
  have hl : (a.p + b.n) + (b.p + c.n) = (a.p + c.n) + (b.p + b.n) := by
    rw [Nat.add_comm b.p c.n, nat_add4_swap a.p b.n c.n b.p, Nat.add_comm b.n b.p]
  have hr : (b.p + a.n) + (c.p + b.n) = (c.p + a.n) + (b.p + b.n) := by
    rw [Nat.add_comm b.p a.n, nat_add4_swap a.n b.p c.p b.n, Nat.add_comm a.n c.p]
  rw [hl, hr] at hsum
  exact nat_lt_of_add_lt_add_right_local hsum

theorem lt_trans {a b c : Z} (h1 : lt a b) (h2 : lt b c) : lt a c :=
  lt_of_lt_of_le h1 (le_of_lt h2)

theorem lt_of_eq_left {a b c : Z} (hab : eq a b) (hbc : lt b c) : lt a c :=
  lt_of_le_of_lt (le_of_eq hab) hbc

theorem lt_of_eq_right {a b c : Z} (hab : lt a b) (hbc : eq b c) : lt a c :=
  lt_of_lt_of_le hab (le_of_eq hbc)

theorem le_of_eq_left {a b c : Z} (hab : eq a b) (hbc : le b c) : le a c :=
  le_trans (le_of_eq hab) hbc

theorem le_of_eq_right {a b c : Z} (hab : le a b) (hbc : eq b c) : le a c :=
  le_trans hab (le_of_eq hbc)

theorem lt_irrefl_eq {a b : Z} (hlt : lt a b) (heq : eq a b) : False := by
  unfold lt eq at *
  rw [heq] at hlt
  exact Nat.lt_irrefl _ hlt

theorem le_add {a b c d : Z} (h1 : le a b) (h2 : le c d) : le (add a c) (add b d) := by
  unfold le add at *
  rw [nat_add4_swap a.p c.p b.n d.n, nat_add4_swap b.p d.p a.n c.n]
  exact Nat.add_le_add h1 h2

theorem lt_add_of_le_of_lt {a b c d : Z} (h1 : le a b) (h2 : lt c d) : lt (add a c) (add b d) := by
  unfold le lt add at *
  rw [nat_add4_swap a.p c.p b.n d.n, nat_add4_swap b.p d.p a.n c.n]
  exact Nat.add_lt_add_of_le_of_lt h1 h2

theorem lt_add_of_lt_of_le {a b c d : Z} (h1 : lt a b) (h2 : le c d) : lt (add a c) (add b d) := by
  unfold le lt add at *
  rw [nat_add4_swap a.p c.p b.n d.n, nat_add4_swap b.p d.p a.n c.n]
  exact Nat.add_lt_add_of_lt_of_le h1 h2

theorem lt_neg_swap {a b : Z} (h : lt a b) : lt (neg b) (neg a) := by
  unfold lt neg at *
  rw [Nat.add_comm b.n a.p, Nat.add_comm a.n b.p]
  exact h

theorem trichotomy_zero (a : Z) : lt a zero ∨ eq a zero ∨ lt zero a := by
  change a.p + 0 < 0 + a.n ∨ a.p + 0 = 0 + a.n ∨ 0 + a.n < a.p + 0
  rw [Nat.add_zero, Nat.zero_add]
  cases Nat.lt_or_ge a.p a.n with
  | inl hlt => exact Or.inl hlt
  | inr hge =>
    cases Nat.lt_or_eq_of_le hge with
    | inl hgt => exact Or.inr (Or.inr hgt)
    | inr heq => exact Or.inr (Or.inl heq.symm)

theorem mul_pos {a b : Z} (ha : lt zero a) (hb : lt zero b) : lt zero (mul a b) := by
  change 0 + a.n < a.p + 0 at ha
  change 0 + b.n < b.p + 0 at hb
  rw [Nat.zero_add, Nat.add_zero] at ha hb
  obtain ⟨ka, hka⟩ := nat_exists_eq_add_of_le_local (Nat.succ_le_of_lt ha)
  obtain ⟨kb, hkb⟩ := nat_exists_eq_add_of_le_local (Nat.succ_le_of_lt hb)
  have hap : a.p = a.n + (ka + 1) := by
    rw [hka, Nat.succ_add a.n ka, ← Nat.add_succ a.n ka]
  have hbp : b.p = b.n + (kb + 1) := by
    rw [hkb, Nat.succ_add b.n kb, ← Nat.add_succ b.n kb]
  change 0 + (a.p * b.n + a.n * b.p) < (a.p * b.p + a.n * b.n) + 0
  rw [Nat.zero_add, Nat.add_zero, hap, hbp]
  have hexp1 : ((a.n + (ka + 1)) * (b.n + (kb + 1)) + a.n * b.n) =
      ((a.n + (ka + 1)) * b.n + a.n * (b.n + (kb + 1))) + (ka + 1) * (kb + 1) := by
    rw [nat_add_mul_local a.n (ka + 1) (b.n + (kb + 1)),
        Nat.mul_add a.n b.n (kb + 1),
        Nat.mul_add (ka + 1) b.n (kb + 1),
        nat_add_mul_local a.n (ka + 1) b.n]
    let U := a.n * b.n + a.n * (kb + 1)
    let V := (ka + 1) * b.n
    let W := (ka + 1) * (kb + 1)
    let Z0 := a.n * b.n
    change (U + (V + W)) + Z0 = (Z0 + V) + U + W
    rw [← Nat.add_assoc U V W,
        Nat.add_assoc (U + V) W Z0,
        Nat.add_comm W Z0,
        ← Nat.add_assoc (U + V) Z0 W,
        Nat.add_comm (U + V) Z0,
        Nat.add_comm U V,
        ← Nat.add_assoc Z0 V U]
  rw [hexp1]
  have hpos : 0 < (ka + 1) * (kb + 1) :=
    nat_mul_pos_local (Nat.zero_lt_succ ka) (Nat.zero_lt_succ kb)
  have hlt_add := Nat.add_lt_add_left hpos ((a.n + (ka + 1)) * b.n + a.n * (b.n + (kb + 1)))
  rw [Nat.add_zero] at hlt_add
  exact hlt_add

theorem mul_neg_of_pos_neg {a b : Z} (ha : lt zero a) (hb : lt b zero) : lt (mul a b) zero := by
  have hnb : lt zero (neg b) := lt_neg_swap hb
  have hp : lt zero (mul a (neg b)) := mul_pos ha hnb
  have hp2 : lt zero (neg (mul a b)) := lt_of_eq_right hp (mul_neg_right a b)
  exact lt_neg_swap hp2

theorem mul_pos_of_neg_neg {a b : Z} (ha : lt a zero) (hb : lt b zero) : lt zero (mul a b) := by
  have hna : lt zero (neg a) := lt_neg_swap ha
  have hnb : lt zero (neg b) := lt_neg_swap hb
  have hp : lt zero (mul (neg a) (neg b)) := mul_pos hna hnb
  exact lt_of_eq_right hp (neg_mul_neg a b)

theorem sq_nonneg (a : Z) : le zero (sq a) := by
  unfold sq
  cases trichotomy_zero a with
  | inl hneg => exact le_of_lt (mul_pos_of_neg_neg hneg hneg)
  | inr hrest =>
    cases hrest with
    | inl h0 => exact le_of_eq (eq_symm (eq_trans (eq_mul_right a h0) (zero_mul a)))
    | inr hpos => exact le_of_lt (mul_pos hpos hpos)

theorem sq_pos_of_ne_zero {a : Z} (hne : ¬ eq a zero) : lt zero (sq a) := by
  unfold sq
  cases trichotomy_zero a with
  | inl hneg => exact mul_pos_of_neg_neg hneg hneg
  | inr hrest =>
    cases hrest with
    | inl h0 => exact False.elim (hne h0)
    | inr hpos => exact mul_pos hpos hpos

theorem sq_eq_zero_imp {a : Z} (h0 : eq (sq a) zero) : eq a zero := by
  cases trichotomy_zero a with
  | inl hneg => exact False.elim (lt_irrefl_eq (mul_pos_of_neg_neg hneg hneg) (eq_symm h0))
  | inr hrest =>
    cases hrest with
    | inl hz => exact hz
    | inr hpos => exact False.elim (lt_irrefl_eq (mul_pos hpos hpos) (eq_symm h0))

theorem mul_eq_zero_imp {a b : Z} (hab : eq (mul a b) zero) : eq a zero ∨ eq b zero := by
  cases trichotomy_zero a with
  | inr ha_rest =>
    cases ha_rest with
    | inl ha0 => exact Or.inl ha0
    | inr ha_pos =>
      cases trichotomy_zero b with
      | inl hb_neg =>
        exact absurd hab (fun h0 => lt_irrefl_eq (mul_neg_of_pos_neg ha_pos hb_neg) h0)
      | inr hb_rest =>
        cases hb_rest with
        | inl hb0 => exact Or.inr hb0
        | inr hb_pos =>
          exact absurd (eq_symm hab) (fun h0 => lt_irrefl_eq (mul_pos ha_pos hb_pos) h0)
  | inl ha_neg =>
    cases trichotomy_zero b with
    | inl hb_neg =>
      exact absurd (eq_symm hab) (fun h0 => lt_irrefl_eq (mul_pos_of_neg_neg ha_neg hb_neg) h0)
    | inr hb_rest =>
      cases hb_rest with
      | inl hb0 => exact Or.inr hb0
      | inr hb_pos =>
        have hba : eq (mul b a) zero := eq_trans (mul_comm b a) hab
        exact absurd hba (fun h0 => lt_irrefl_eq (mul_neg_of_pos_neg hb_pos ha_neg) h0)

theorem sum_two_nonneg_eq_zero_imp {a b : Z} (ha : le zero a) (hb : le zero b)
    (hsum : eq (add a b) zero) : eq a zero ∧ eq b zero := by
  cases trichotomy_zero a with
  | inl ha_neg => exact False.elim (Nat.not_lt_of_ge ha ha_neg)
  | inr ha_rest =>
    cases ha_rest with
    | inr ha_pos =>
      have hpos : lt zero (add a b) :=
        lt_of_eq_left (eq_symm (add_zero zero)) (lt_add_of_lt_of_le ha_pos hb)
      exact False.elim (lt_irrefl_eq hpos (eq_symm hsum))
    | inl ha0 =>
      have hb0 : eq b zero :=
        eq_trans (eq_symm (zero_add b)) (eq_trans (eq_add (eq_symm ha0) (eq_refl b)) hsum)
      exact ⟨ha0, hb0⟩

theorem cancel_mul_pos_left {c a b : Z} (hc : lt zero c) (h : eq (mul c a) (mul c b)) : eq a b := by
  have h0 : eq (sub (mul c a) (mul c b)) zero :=
    eq_trans (eq_sub h (eq_refl (mul c b))) (sub_self (mul c b))
  have h1 : eq (mul c (sub a b)) zero :=
    eq_trans (mul_sub c a b) h0
  cases mul_eq_zero_imp h1 with
  | inl hc0 => exact False.elim (lt_irrefl_eq hc (eq_symm hc0))
  | inr hsub0 =>
    have hadd : eq (add (sub a b) b) (add zero b) := eq_add hsub0 (eq_refl b)
    exact eq_trans (eq_symm (sub_add_cancel a b)) (eq_trans hadd (zero_add b))

end Z

/-! ## Section 3: Constructive Exact Rationals `Q` (`num / (denPred + 1)`, Literal `[]` Axioms) -/

set_option genInjectivity false in
structure Q where
  num : Z
  denPred : Nat

namespace Q

def den (q : Q) : Z := Z.ofNat (q.denPred + 1)
def ofZ (z : Z) : Q := ⟨z, 0⟩
def ofNat (k : Nat) : Q := ⟨Z.ofNat k, 0⟩
def zero : Q := ⟨Z.zero, 0⟩
def one : Q := ⟨Z.one, 0⟩

def mulDenPred (a b : Nat) : Nat := a * b + a + b

theorem mulDenPred_succ (a b : Nat) : mulDenPred a b + 1 = (a + 1) * (b + 1) := by
  unfold mulDenPred
  rw [Nat.mul_succ (a + 1) b, nat_add_mul_local a 1 b, Nat.one_mul,
      Nat.add_assoc (a * b) b (a + 1), ← Nat.add_assoc b a 1, Nat.add_comm b a,
      Nat.add_assoc a b 1, ← Nat.add_assoc (a * b) a (b + 1), ← Nat.add_assoc (a * b + a) b 1]

def eq (x y : Q) : Prop := Z.eq (Z.mul x.num y.den) (Z.mul y.num x.den)
def le (x y : Q) : Prop := Z.le (Z.mul x.num y.den) (Z.mul y.num x.den)
def lt (x y : Q) : Prop := Z.lt (Z.mul x.num y.den) (Z.mul y.num x.den)

def eqBool (x y : Q) : Bool := Z.eqBool (Z.mul x.num y.den) (Z.mul y.num x.den)
def leBool (x y : Q) : Bool := Z.leBool (Z.mul x.num y.den) (Z.mul y.num x.den)
def ltBool (x y : Q) : Bool := Z.ltBool (Z.mul x.num y.den) (Z.mul y.num x.den)

def neg (x : Q) : Q := ⟨Z.neg x.num, x.denPred⟩
def add (x y : Q) : Q :=
  ⟨Z.add (Z.mul x.num y.den) (Z.mul y.num x.den), mulDenPred x.denPred y.denPred⟩
def sub (x y : Q) : Q := add x (neg y)
def mul (x y : Q) : Q :=
  ⟨Z.mul x.num y.num, mulDenPred x.denPred y.denPred⟩
def sq (x : Q) : Q := mul x x

theorem eq_of_eqBool {x y : Q} (h : eqBool x y = true) : eq x y := Z.eq_of_eqBool h
theorem le_of_leBool {x y : Q} (h : leBool x y = true) : le x y := Z.le_of_leBool h
theorem lt_of_ltBool {x y : Q} (h : ltBool x y = true) : lt x y := Z.lt_of_ltBool h

theorem den_pos (x : Q) : Z.lt Z.zero x.den := by
  change 0 + 0 < (x.denPred + 1) + 0
  exact Nat.zero_lt_succ x.denPred

theorem den_mul_eq (a b : Nat) :
    Z.eq (Z.ofNat (mulDenPred a b + 1)) (Z.mul (Z.ofNat (a + 1)) (Z.ofNat (b + 1))) := by
  rw [mulDenPred_succ a b]
  exact Z.ofNat_mul (a + 1) (b + 1)

theorem eq_refl (x : Q) : eq x x := Z.eq_refl _
theorem eq_symm {x y : Q} (h : eq x y) : eq y x := Z.eq_symm h

theorem eq_trans {x y z : Q} (h1 : eq x y) (h2 : eq y z) : eq x z := by
  unfold eq at *
  have h1z : Z.eq (Z.mul y.den (Z.mul x.num z.den)) (Z.mul y.den (Z.mul z.num x.den)) := by
    have lhs : Z.eq (Z.mul y.den (Z.mul x.num z.den)) (Z.mul (Z.mul x.num y.den) z.den) :=
      Z.eq_trans (Z.eq_symm (Z.mul_assoc y.den x.num z.den))
        (Z.eq_mul_right z.den (Z.mul_comm y.den x.num))
    have mid : Z.eq (Z.mul (Z.mul x.num y.den) z.den) (Z.mul (Z.mul y.num x.den) z.den) :=
      Z.eq_mul_right z.den h1
    have mid2 : Z.eq (Z.mul (Z.mul y.num x.den) z.den) (Z.mul (Z.mul y.num z.den) x.den) :=
      Z.eq_trans (Z.mul_assoc y.num x.den z.den)
        (Z.eq_trans (Z.eq_mul_left y.num (Z.mul_comm x.den z.den))
          (Z.eq_symm (Z.mul_assoc y.num z.den x.den)))
    have mid3 : Z.eq (Z.mul (Z.mul y.num z.den) x.den) (Z.mul (Z.mul z.num y.den) x.den) :=
      Z.eq_mul_right x.den h2
    have rhs : Z.eq (Z.mul (Z.mul z.num y.den) x.den) (Z.mul y.den (Z.mul z.num x.den)) :=
      Z.eq_trans (Z.eq_mul_right x.den (Z.mul_comm z.num y.den))
        (Z.mul_assoc y.den z.num x.den)
    exact Z.eq_trans lhs (Z.eq_trans mid (Z.eq_trans mid2 (Z.eq_trans mid3 rhs)))
  exact Z.cancel_mul_pos_left (den_pos y) h1z

theorem add_comm (x y : Q) : eq (add x y) (add y x) := by
  unfold eq add den
  have hden : mulDenPred x.denPred y.denPred = mulDenPred y.denPred x.denPred := by
    unfold mulDenPred
    rw [Nat.mul_comm x.denPred y.denPred, Nat.add_assoc (y.denPred * x.denPred) x.denPred y.denPred,
        Nat.add_comm x.denPred y.denPred, ← Nat.add_assoc]
  rw [hden]
  exact Z.eq_mul_right (Z.ofNat (mulDenPred y.denPred x.denPred + 1))
    (Z.add_comm (Z.mul x.num y.den) (Z.mul y.num x.den))

theorem mul_comm (x y : Q) : eq (mul x y) (mul y x) := by
  unfold eq mul den
  have hden : mulDenPred x.denPred y.denPred = mulDenPred y.denPred x.denPred := by
    unfold mulDenPred
    rw [Nat.mul_comm x.denPred y.denPred, Nat.add_assoc (y.denPred * x.denPred) x.denPred y.denPred,
        Nat.add_comm x.denPred y.denPred, ← Nat.add_assoc]
  rw [hden]
  exact Z.eq_mul_right (Z.ofNat (mulDenPred y.denPred x.denPred + 1)) (Z.mul_comm x.num y.num)

theorem mul_assoc (a b c : Q) : eq (mul (mul a b) c) (mul a (mul b c)) := by
  unfold eq mul den
  have hd : mulDenPred (mulDenPred a.denPred b.denPred) c.denPred + 1 =
            mulDenPred a.denPred (mulDenPred b.denPred c.denPred) + 1 := by
    rw [mulDenPred_succ (mulDenPred a.denPred b.denPred) c.denPred,
        mulDenPred_succ a.denPred b.denPred,
        mulDenPred_succ a.denPred (mulDenPred b.denPred c.denPred),
        mulDenPred_succ b.denPred c.denPred]
    exact nat_mul_assoc_local (a.denPred + 1) (b.denPred + 1) (c.denPred + 1)
  rw [hd]
  exact Z.eq_mul_right _ (Z.mul_assoc a.num b.num c.num)

theorem projective_scale_invariance (num : Z) (dPred sPred : Nat) :
    eq ⟨Z.mul (Z.ofNat (sPred + 1)) num, mulDenPred sPred dPred⟩ ⟨num, dPred⟩ := by
  unfold eq den
  have hd : Z.eq (Z.ofNat (mulDenPred sPred dPred + 1))
      (Z.mul (Z.ofNat (sPred + 1)) (Z.ofNat (dPred + 1))) := den_mul_eq sPred dPred
  have hr : Z.eq (Z.mul num (Z.ofNat (mulDenPred sPred dPred + 1)))
      (Z.mul (Z.mul (Z.ofNat (sPred + 1)) num) (Z.ofNat (dPred + 1))) :=
    Z.eq_trans (Z.eq_mul_left num hd)
      (Z.eq_trans (Z.eq_symm (Z.mul_assoc num (Z.ofNat (sPred + 1)) (Z.ofNat (dPred + 1))))
        (Z.eq_mul_right (Z.ofNat (dPred + 1)) (Z.mul_comm num (Z.ofNat (sPred + 1)))))
  exact Z.eq_symm hr

end Q

/-! ## Section 4: MLA Low-Rank KV Absorption & Decoupled Content-Positional Factorization -/

def dotListZ : List Z → List Z → Z
  | [], _ => Z.zero
  | _, [] => Z.zero
  | x :: xs, y :: ys => Z.add (Z.mul x y) (dotListZ xs ys)

def scaleListZ (c : Z) : List Z → List Z
  | [] => []
  | x :: xs => Z.mul x c :: scaleListZ c xs

def addListZ : List Z → List Z → List Z
  | [], _ => []
  | _, [] => []
  | x :: xs, y :: ys => Z.add x y :: addListZ xs ys

/-- Arbitrary-Dimension Rank-1 MLA Latent Absorption Theorem:
    For any query `q`, up-projection column `w_uk`, and compressed latent scalar `c`,
    `<q, w_uk * c> == (<w_uk, q>) * c` (`0` absorption defect across all dimensions `d`). -/
theorem mla_rank1_absorption_list_law (c : Z) :
    ∀ (q wuk : List Z),
      Z.eq (dotListZ q (scaleListZ c wuk)) (Z.mul (dotListZ wuk q) c)
  | [], [] => Z.eq_symm (Z.zero_mul c)
  | [], _ :: _ => Z.eq_symm (Z.zero_mul c)
  | _ :: _, [] => Z.eq_symm (Z.zero_mul c)
  | q0 :: qs, w0 :: ws => by
    unfold scaleListZ dotListZ
    have hHead : Z.eq (Z.mul q0 (Z.mul w0 c)) (Z.mul (Z.mul w0 q0) c) :=
      Z.eq_trans (Z.eq_symm (Z.mul_assoc q0 w0 c)) (Z.eq_mul_right c (Z.mul_comm q0 w0))
    have ih := mla_rank1_absorption_list_law c qs ws
    exact Z.eq_trans (Z.eq_add hHead ih)
      (Z.eq_symm (Z.add_mul (Z.mul w0 q0) (dotListZ ws qs) c))

/-- Bilinearity of `dotListZ` in the right argument (`<q, u + v> == <q, u> + <q, v>`). -/
theorem dotListZ_add_right :
    ∀ (q u v : List Z),
      u.length = v.length →
      Z.eq (dotListZ q (addListZ u v)) (Z.add (dotListZ q u) (dotListZ q v))
  | [], _, _, _ => Z.eq_symm (Z.add_zero Z.zero)
  | _ :: _, [], [], _ => Z.eq_symm (Z.add_zero Z.zero)
  | _ :: _, [], _ :: _, h => Nat.noConfusion h
  | _ :: _, _ :: _, [], h => Nat.noConfusion h
  | q0 :: qs, u0 :: us, v0 :: vs, h => by
    unfold addListZ dotListZ
    have ih := dotListZ_add_right qs us vs (Nat.succ.inj h)
    exact Z.eq_trans (Z.eq_add (Z.mul_add q0 u0 v0) ih)
      (Z.add4_swap (Z.mul q0 u0) (Z.mul q0 v0) (dotListZ qs us) (dotListZ qs vs))

/-- Arbitrary-Dimension Rank-2 MLA Latent Absorption Theorem:
    `<q, w1 * c1 + w2 * c2> == <w1, q> * c1 + <w2, q> * c2`. -/
theorem mla_rank2_absorption_list_law (c1 c2 : Z) (q w1 w2 : List Z) (hlen : w1.length = w2.length) :
    Z.eq (dotListZ q (addListZ (scaleListZ c1 w1) (scaleListZ c2 w2)))
         (Z.add (Z.mul (dotListZ w1 q) c1) (Z.mul (dotListZ w2 q) c2)) := by
  have hScaleLen : ∀ (c : Z) (xs : List Z), (scaleListZ c xs).length = xs.length := by
    intro c xs
    induction xs with
    | nil => rfl
    | cons _ tl ihtl => exact congrArg Nat.succ ihtl
  have hl : (scaleListZ c1 w1).length = (scaleListZ c2 w2).length := by
    rw [hScaleLen c1 w1, hScaleLen c2 w2, hlen]
  exact Z.eq_trans (dotListZ_add_right q (scaleListZ c1 w1) (scaleListZ c2 w2) hl)
    (Z.eq_add (mla_rank1_absorption_list_law c1 q w1) (mla_rank1_absorption_list_law c2 q w2))

def dotListQ : List Q → List Q → Q
  | [], _ => Q.zero
  | _, [] => Q.zero
  | x :: xs, y :: ys => Q.add (Q.mul x y) (dotListQ xs ys)

def scaleListQ (c : Q) : List Q → List Q
  | [] => []
  | x :: xs => Q.mul x c :: scaleListQ c xs

/-- Canonical Rank-1 MLA Witness (`q = [3/2, -1/4, 5/3, 1/2]`, `W_UK = [2, -1, 3/2, 4]^T`, `c = 7/5`):
    direct unabsorbed score and query-absorbed score both equal `217/20` with `0` defect! -/
def canonicalMlaQ : List Q :=
  [⟨Z.ofNat 3, 1⟩, ⟨Z.negOfNat 1, 3⟩, ⟨Z.ofNat 5, 2⟩, ⟨Z.one, 1⟩]

def canonicalMlaWuk : List Q :=
  [⟨Z.ofNat 2, 0⟩, ⟨Z.negOfNat 1, 0⟩, ⟨Z.ofNat 3, 1⟩, ⟨Z.ofNat 4, 0⟩]

def canonicalMlaLatent : Q := ⟨Z.ofNat 7, 4⟩

theorem mla_canonical_witness_217_20 :
    Q.eq (dotListQ canonicalMlaQ (scaleListQ canonicalMlaLatent canonicalMlaWuk)) ⟨Z.ofNat 217, 19⟩ ∧
    Q.eq (Q.mul (dotListQ canonicalMlaWuk canonicalMlaQ) canonicalMlaLatent) ⟨Z.ofNat 217, 19⟩ ∧
    Q.eq (dotListQ canonicalMlaQ (scaleListQ canonicalMlaLatent canonicalMlaWuk))
         (Q.mul (dotListQ canonicalMlaWuk canonicalMlaQ) canonicalMlaLatent) := by
  exact ⟨Q.eq_of_eqBool rfl, Q.eq_of_eqBool rfl, Q.eq_of_eqBool rfl⟩

/-! ## Section 5: Rational `SO(2)` Rotary Blocks, Commutator Obstruction, & Decoupled Subspaces -/

set_option genInjectivity false in
/-- `2 x 2` matrix `[[m00, m01], [m10, m11]]` over constructive `Z`. -/
structure Mat2 where
  m00 : Z
  m01 : Z
  m10 : Z
  m11 : Z

def mat2Mul (A B : Mat2) : Mat2 :=
  ⟨Z.add (Z.mul A.m00 B.m00) (Z.mul A.m01 B.m10),
   Z.add (Z.mul A.m00 B.m01) (Z.mul A.m01 B.m11),
   Z.add (Z.mul A.m10 B.m00) (Z.mul A.m11 B.m10),
   Z.add (Z.mul A.m10 B.m01) (Z.mul A.m11 B.m11)⟩

def mat2Sub (A B : Mat2) : Mat2 :=
  ⟨Z.sub A.m00 B.m00, Z.sub A.m01 B.m01, Z.sub A.m10 B.m10, Z.sub A.m11 B.m11⟩

def mat2Trans (A : Mat2) : Mat2 := ⟨A.m00, A.m10, A.m01, A.m11⟩

def mat2FrobSq (A : Mat2) : Z :=
  Z.add (Z.add (Z.sq A.m00) (Z.sq A.m01)) (Z.add (Z.sq A.m10) (Z.sq A.m11))

def mat2Vec (A : Mat2) (v0 v1 : Z) : Z × Z :=
  (Z.add (Z.mul A.m00 v0) (Z.mul A.m01 v1),
   Z.add (Z.mul A.m10 v0) (Z.mul A.m11 v1))

def mat2Eq (A B : Mat2) : Prop :=
  Z.eq A.m00 B.m00 ∧ Z.eq A.m01 B.m01 ∧ Z.eq A.m10 B.m10 ∧ Z.eq A.m11 B.m11

/-- Cleared rotary phase block `R(alpha, beta) = [[alpha, -beta], [beta, alpha]]`. -/
def rotaryBlock (alpha beta : Z) : Mat2 :=
  ⟨alpha, Z.neg beta, beta, alpha⟩

/-- Cayley numerator `(q^2 - p^2, 2 p q)` and positive denominator `q^2 + p^2` parameterizing all
    rational `SO(2, Q)` rotary phase matrices! -/
def cayleyAlpha (p q : Z) : Z := Z.sub (Z.sq q) (Z.sq p)
def cayleyBeta (p q : Z) : Z := Z.mul Z.two (Z.mul p q)
def cayleyDen (p q : Z) : Z := Z.add (Z.sq q) (Z.sq p)

/-- Cayley denominator `q^2 + p^2` is strictly positive whenever `q != 0`. -/
theorem cayley_den_strict_pos (p : Z) {q : Z} (hq : ¬ Z.eq q Z.zero) :
    Z.lt Z.zero (cayleyDen p q) :=
  Z.lt_of_eq_left (Z.eq_symm (Z.add_zero Z.zero))
    (Z.lt_add_of_lt_of_le (Z.sq_pos_of_ne_zero hq) (Z.sq_nonneg p))

/-- Exact Pythagorean Cayley Identity: `(q^2 - p^2)^2 + (2 p q)^2 == (q^2 + p^2)^2`, certifying
    exact `SO(2, Q)` orthogonality for every rational slope `t = p / q`! -/
theorem cayley_pythagorean_identity (p q : Z) :
    Z.eq (Z.add (Z.sq (cayleyAlpha p q)) (Z.sq (cayleyBeta p q)))
         (Z.sq (cayleyDen p q)) := by
  unfold cayleyAlpha cayleyBeta cayleyDen
  let A := Z.sq q
  let B := Z.sq p
  have hTwo : Z.eq (Z.sq (Z.mul Z.two (Z.mul p q)))
      (Z.add (Z.add (Z.mul A B) (Z.mul B A)) (Z.add (Z.mul A B) (Z.mul B A))) := by
    have p1 : Z.eq (Z.mul (Z.mul p q) (Z.mul p q)) (Z.mul A B) := by
      unfold A B Z.sq
      have s1 : Z.eq (Z.mul (Z.mul p q) (Z.mul p q)) (Z.mul p (Z.mul q (Z.mul p q))) :=
        Z.mul_assoc p q (Z.mul p q)
      have s2 : Z.eq (Z.mul q (Z.mul p q)) (Z.mul p (Z.mul q q)) :=
        Z.eq_trans (Z.eq_symm (Z.mul_assoc q p q))
          (Z.eq_trans (Z.eq_mul_right q (Z.mul_comm q p)) (Z.mul_assoc p q q))
      exact Z.eq_trans s1 (Z.eq_trans (Z.eq_mul_left p s2)
        (Z.eq_trans (Z.eq_symm (Z.mul_assoc p p (Z.mul q q))) (Z.mul_comm (Z.mul p p) (Z.mul q q))))
    have p2 : Z.eq (Z.mul A B) (Z.mul B A) := Z.mul_comm A B
    let X := Z.mul p q
    have twoX : Z.eq (Z.mul Z.two X) (Z.add X X) :=
      Z.eq_trans (Z.add_mul Z.one Z.one X) (Z.eq_add (Z.one_mul X) (Z.one_mul X))
    have sq2X : Z.eq (Z.sq (Z.mul Z.two X))
        (Z.add (Z.add (Z.mul X X) (Z.mul X X)) (Z.add (Z.mul X X) (Z.mul X X))) :=
      Z.eq_trans (Z.eq_mul twoX twoX)
        (Z.eq_trans (Z.add_mul X X (Z.add X X))
          (Z.eq_add (Z.mul_add X X X) (Z.mul_add X X X)))
    exact Z.eq_trans sq2X
      (Z.eq_add (Z.eq_add p1 (Z.eq_trans p1 p2)) (Z.eq_add p1 (Z.eq_trans p1 p2)))
  have hSubSq : Z.eq (Z.sq (Z.sub A B))
      (Z.add (Z.sub (Z.mul A A) (Z.mul A B)) (Z.sub (Z.mul B B) (Z.mul B A))) :=
    Z.eq_trans (Z.sub_mul A B (Z.sub A B))
      (Z.eq_add (Z.mul_sub A A B)
        (Z.eq_trans (Z.eq_neg (Z.mul_sub B A B))
          (Z.neg_sub (Z.mul B A) (Z.mul B B))))
  have hAddSq : Z.eq (Z.sq (Z.add A B))
      (Z.add (Z.add (Z.mul A A) (Z.mul A B)) (Z.add (Z.mul B B) (Z.mul B A))) :=
    Z.eq_trans (Z.add_mul A B (Z.add A B))
      (Z.eq_add (Z.mul_add A A B)
        (Z.eq_trans (Z.mul_add B A B) (Z.add_comm (Z.mul B A) (Z.mul B B))))
  have hCancelSub : ∀ (U V : Z), Z.eq (Z.add (Z.sub U V) (Z.add V V)) (Z.add U V) := by
    intro U V
    exact Z.eq_trans (Z.eq_symm (Z.add_assoc (Z.sub U V) V V))
      (Z.eq_add (Z.sub_add_cancel U V) (Z.eq_refl V))
  let P1 := Z.sub (Z.mul A A) (Z.mul A B)
  let P2 := Z.sub (Z.mul B B) (Z.mul B A)
  let M := Z.add (Z.mul A B) (Z.mul B A)
  have hRearrM : Z.eq (Z.add M M)
      (Z.add (Z.add (Z.mul A B) (Z.mul A B)) (Z.add (Z.mul B A) (Z.mul B A))) :=
    Z.add4_swap (Z.mul A B) (Z.mul B A) (Z.mul A B) (Z.mul B A)
  have hCombine : Z.eq (Z.add (Z.add P1 P2) (Z.add M M))
      (Z.add (Z.add (Z.mul A A) (Z.mul A B)) (Z.add (Z.mul B B) (Z.mul B A))) :=
    Z.eq_trans (Z.eq_add (Z.eq_refl _) hRearrM)
      (Z.eq_trans (Z.add4_swap P1 P2 (Z.add (Z.mul A B) (Z.mul A B)) (Z.add (Z.mul B A) (Z.mul B A)))
        (Z.eq_add (hCancelSub (Z.mul A A) (Z.mul A B)) (hCancelSub (Z.mul B B) (Z.mul B A))))
  exact Z.eq_trans (Z.eq_add hSubSq hTwo) (Z.eq_trans hCombine (Z.eq_symm hAddSq))

/-- Exact Rotary Orthogonality Identity: `R(alpha, beta)^T * R(alpha, beta) == (alpha^2 + beta^2) I_2`. -/
theorem rotary_orthogonality_gram_identity (alpha beta : Z) :
    mat2Eq (mat2Mul (mat2Trans (rotaryBlock alpha beta)) (rotaryBlock alpha beta))
           ⟨Z.add (Z.sq alpha) (Z.sq beta), Z.zero, Z.zero, Z.add (Z.sq alpha) (Z.sq beta)⟩ := by
  unfold mat2Eq mat2Mul mat2Trans rotaryBlock Z.sq
  refine ⟨Z.eq_refl _, ?_, ?_, ?_⟩
  · exact Z.eq_trans (Z.eq_add (Z.mul_neg_right alpha beta) (Z.mul_comm beta alpha))
      (Z.neg_add_cancel (Z.mul alpha beta))
  · exact Z.eq_trans (Z.eq_add (Z.mul_neg_left beta alpha) (Z.mul_comm alpha beta))
      (Z.neg_add_cancel (Z.mul beta alpha))
  · exact Z.eq_trans (Z.eq_add (Z.neg_mul_neg beta beta) (Z.eq_refl _))
      (Z.add_comm (Z.mul beta beta) (Z.mul alpha alpha))

/-- Exact Relative-Phase Group Composition Law:
    `R(a1, b1)^T * R(a2, b2) == R(a1 a2 + b1 b2, a1 b2 - b1 a2)`. -/
theorem rotary_relative_phase_composition (a1 b1 a2 b2 : Z) :
    mat2Eq (mat2Mul (mat2Trans (rotaryBlock a1 b1)) (rotaryBlock a2 b2))
           (rotaryBlock (Z.add (Z.mul a1 a2) (Z.mul b1 b2))
                        (Z.sub (Z.mul a1 b2) (Z.mul b1 a2))) := by
  unfold mat2Eq mat2Mul mat2Trans rotaryBlock
  refine ⟨Z.eq_refl _, ?_, ?_, ?_⟩
  · exact Z.eq_trans (Z.eq_add (Z.mul_neg_right a1 b2) (Z.eq_refl _))
      (Z.eq_trans (Z.add_comm (Z.neg (Z.mul a1 b2)) (Z.mul b1 a2))
        (Z.eq_symm (Z.neg_sub (Z.mul a1 b2) (Z.mul b1 a2))))
  · exact Z.eq_trans (Z.eq_add (Z.mul_neg_left b1 a2) (Z.eq_refl _))
      (Z.add_comm (Z.neg (Z.mul b1 a2)) (Z.mul a1 b2))
  · exact Z.eq_trans (Z.eq_add (Z.neg_mul_neg b1 b2) (Z.eq_refl _))
      (Z.add_comm (Z.mul b1 b2) (Z.mul a1 a2))

/-- Decoupled `0`-bpw Linear-RoPE Key-Bias Split Identity:
    `R_t(u + b_k) == R_t(u) + R_t(b_k)` identically with zero algebraic defect! -/
theorem linear_rope_kbias_exact_split (alpha beta u0 u1 b0 b1 : Z) :
    let lhs := mat2Vec (rotaryBlock alpha beta) (Z.add u0 b0) (Z.add u1 b1)
    let ru := mat2Vec (rotaryBlock alpha beta) u0 u1
    let rb := mat2Vec (rotaryBlock alpha beta) b0 b1
    Z.eq lhs.1 (Z.add ru.1 rb.1) ∧ Z.eq lhs.2 (Z.add ru.2 rb.2) := by
  unfold mat2Vec rotaryBlock
  exact ⟨Z.eq_trans (Z.eq_add (Z.mul_add alpha u0 b0) (Z.mul_add (Z.neg beta) u1 b1))
           (Z.add4_swap _ _ _ _),
         Z.eq_trans (Z.eq_add (Z.mul_add beta u0 b0) (Z.mul_add alpha u1 b1))
           (Z.add4_swap _ _ _ _)⟩

/-- Exact Closed-Form Rotary Commutator Theorem:
    For ANY `R(alpha, beta) = [[alpha, -beta], [beta, alpha]]` and ANY `W = [[a, b], [c, d]]`,
    `[R(alpha, beta), W] == [[ -beta * (b + c),  beta * (a - d) ],
                             [  beta * (a - d),  beta * (b + c) ]]`! -/
theorem rope_commutator_closed_form (alpha beta : Z) (W : Mat2) :
    mat2Eq (mat2Sub (mat2Mul (rotaryBlock alpha beta) W) (mat2Mul W (rotaryBlock alpha beta)))
           ⟨Z.neg (Z.mul beta (Z.add W.m01 W.m10)),
            Z.mul beta (Z.sub W.m00 W.m11),
            Z.mul beta (Z.sub W.m00 W.m11),
            Z.mul beta (Z.add W.m01 W.m10)⟩ := by
  unfold mat2Eq mat2Sub mat2Mul rotaryBlock
  have hSubCancelL : ∀ (X Y1 Y2 : Z), Z.eq (Z.sub (Z.add X Y1) (Z.add X Y2)) (Z.sub Y1 Y2) := by
    intro X Y1 Y2
    exact Z.eq_trans (Z.add4_swap X Y1 (Z.neg X) (Z.neg Y2))
      (Z.eq_trans (Z.eq_add (Z.add_neg_cancel X) (Z.eq_refl _)) (Z.zero_add _))
  have hSubCancelRL : ∀ (X Y1 Y2 : Z), Z.eq (Z.sub (Z.add Y1 X) (Z.add X Y2)) (Z.sub Y1 Y2) := by
    intro X Y1 Y2
    exact Z.eq_trans (Z.eq_sub (Z.add_comm Y1 X) (Z.eq_refl _)) (hSubCancelL X Y1 Y2)
  have hSubCancelLR : ∀ (X Y1 Y2 : Z), Z.eq (Z.sub (Z.add X Y1) (Z.add Y2 X)) (Z.sub Y1 Y2) := by
    intro X Y1 Y2
    exact Z.eq_trans (Z.eq_sub (Z.eq_refl _) (Z.add_comm Y2 X)) (hSubCancelL X Y1 Y2)
  have hSubCancelR : ∀ (X Y1 Y2 : Z), Z.eq (Z.sub (Z.add Y1 X) (Z.add Y2 X)) (Z.sub Y1 Y2) := by
    intro X Y1 Y2
    exact Z.eq_trans (Z.add4_swap Y1 X (Z.neg Y2) (Z.neg X))
      (Z.eq_trans (Z.eq_add (Z.eq_refl _) (Z.add_neg_cancel X)) (Z.add_zero _))
  refine ⟨?_, ?_, ?_, ?_⟩
  · have c0 : Z.eq (Z.mul alpha W.m00) (Z.mul W.m00 alpha) := Z.mul_comm alpha W.m00
    have s1 := Z.eq_trans (Z.eq_sub (Z.eq_add c0 (Z.mul_neg_left beta W.m10)) (Z.eq_refl _))
      (hSubCancelL (Z.mul W.m00 alpha) (Z.neg (Z.mul beta W.m10)) (Z.mul W.m01 beta))
    have s2 : Z.eq (Z.sub (Z.neg (Z.mul beta W.m10)) (Z.mul W.m01 beta))
        (Z.neg (Z.mul beta (Z.add W.m01 W.m10))) :=
      Z.eq_trans (Z.eq_sub (Z.eq_refl _) (Z.mul_comm W.m01 beta))
        (Z.eq_trans (Z.add_comm (Z.neg (Z.mul beta W.m10)) (Z.neg (Z.mul beta W.m01)))
          (Z.eq_trans (Z.eq_symm (Z.neg_add (Z.mul beta W.m01) (Z.mul beta W.m10)))
            (Z.eq_neg (Z.eq_symm (Z.mul_add beta W.m01 W.m10)))))
    exact Z.eq_trans s1 s2
  · have c1 : Z.eq (Z.mul alpha W.m01) (Z.mul W.m01 alpha) := Z.mul_comm alpha W.m01
    have s1 := Z.eq_trans (Z.eq_sub (Z.eq_add c1 (Z.mul_neg_left beta W.m11))
                                    (Z.eq_add (Z.mul_neg_right W.m00 beta) (Z.eq_refl _)))
      (hSubCancelLR (Z.mul W.m01 alpha) (Z.neg (Z.mul beta W.m11)) (Z.neg (Z.mul W.m00 beta)))
    have s2 : Z.eq (Z.sub (Z.neg (Z.mul beta W.m11)) (Z.neg (Z.mul W.m00 beta)))
        (Z.mul beta (Z.sub W.m00 W.m11)) :=
      Z.eq_trans (Z.eq_add (Z.eq_refl _) (Z.eq_trans (Z.neg_neg _) (Z.mul_comm W.m00 beta)))
        (Z.eq_trans (Z.add_comm (Z.neg (Z.mul beta W.m11)) (Z.mul beta W.m00))
          (Z.eq_symm (Z.mul_sub beta W.m00 W.m11)))
    exact Z.eq_trans s1 s2
  · have c2 : Z.eq (Z.mul alpha W.m10) (Z.mul W.m10 alpha) := Z.mul_comm alpha W.m10
    have s1 := Z.eq_trans (Z.eq_sub (Z.eq_add (Z.eq_refl _) c2) (Z.eq_refl _))
      (hSubCancelRL (Z.mul W.m10 alpha) (Z.mul beta W.m00) (Z.mul W.m11 beta))
    exact Z.eq_trans s1 (Z.eq_trans (Z.eq_sub (Z.eq_refl _) (Z.mul_comm W.m11 beta))
      (Z.eq_symm (Z.mul_sub beta W.m00 W.m11)))
  · have c3 : Z.eq (Z.mul alpha W.m11) (Z.mul W.m11 alpha) := Z.mul_comm alpha W.m11
    have s1 := Z.eq_trans (Z.eq_sub (Z.eq_add (Z.eq_refl _) c3)
                                    (Z.eq_add (Z.mul_neg_right W.m10 beta) (Z.eq_refl _)))
      (hSubCancelR (Z.mul W.m11 alpha) (Z.mul beta W.m01) (Z.neg (Z.mul W.m10 beta)))
    exact Z.eq_trans s1
      (Z.eq_trans (Z.eq_add (Z.eq_refl _) (Z.eq_trans (Z.neg_neg _) (Z.mul_comm W.m10 beta)))
        (Z.eq_symm (Z.mul_add beta W.m01 W.m10)))

/-- Exact Squared Frobenius Norm Identity of the RoPE-Projection Commutator:
    `||[R(alpha, beta), W]||_F^2 == 2 * beta^2 * ((a - d)^2 + (b + c)^2)`! -/
theorem rope_commutator_frob_sq_identity (alpha beta : Z) (W : Mat2) :
    Z.eq (mat2FrobSq (mat2Sub (mat2Mul (rotaryBlock alpha beta) W)
                              (mat2Mul W (rotaryBlock alpha beta))))
         (Z.mul (Z.mul Z.two (Z.sq beta))
                (Z.add (Z.sq (Z.sub W.m00 W.m11)) (Z.sq (Z.add W.m01 W.m10)))) := by
  have hc := rope_commutator_closed_form alpha beta W
  unfold mat2FrobSq
  let S := Z.add W.m01 W.m10
  let D := Z.sub W.m00 W.m11
  have sq_prod : ∀ (x y : Z), Z.eq (Z.sq (Z.mul x y)) (Z.mul (Z.sq x) (Z.sq y)) := by
    intro x y
    unfold Z.sq
    exact Z.eq_trans (Z.mul_assoc x y (Z.mul x y))
      (Z.eq_trans (Z.eq_mul_left x (Z.eq_trans (Z.eq_symm (Z.mul_assoc y x y))
        (Z.eq_trans (Z.eq_mul_right y (Z.mul_comm y x)) (Z.mul_assoc x y y))))
        (Z.eq_symm (Z.mul_assoc x x (Z.mul y y))))
  have q00 : Z.eq (Z.sq (mat2Sub (mat2Mul (rotaryBlock alpha beta) W) (mat2Mul W (rotaryBlock alpha beta))).m00)
      (Z.mul (Z.sq beta) (Z.sq S)) :=
    Z.eq_trans (Z.eq_mul hc.1 hc.1)
      (Z.eq_trans (Z.neg_mul_neg _ _) (sq_prod beta S))
  have q01 : Z.eq (Z.sq (mat2Sub (mat2Mul (rotaryBlock alpha beta) W) (mat2Mul W (rotaryBlock alpha beta))).m01)
      (Z.mul (Z.sq beta) (Z.sq D)) :=
    Z.eq_trans (Z.eq_mul hc.2.1 hc.2.1) (sq_prod beta D)
  have q10 : Z.eq (Z.sq (mat2Sub (mat2Mul (rotaryBlock alpha beta) W) (mat2Mul W (rotaryBlock alpha beta))).m10)
      (Z.mul (Z.sq beta) (Z.sq D)) :=
    Z.eq_trans (Z.eq_mul hc.2.2.1 hc.2.2.1) (sq_prod beta D)
  have q11 : Z.eq (Z.sq (mat2Sub (mat2Mul (rotaryBlock alpha beta) W) (mat2Mul W (rotaryBlock alpha beta))).m11)
      (Z.mul (Z.sq beta) (Z.sq S)) :=
    Z.eq_trans (Z.eq_mul hc.2.2.2 hc.2.2.2) (sq_prod beta S)
  let BS := Z.mul (Z.sq beta) (Z.sq S)
  let BD := Z.mul (Z.sq beta) (Z.sq D)
  have h1 : Z.eq (Z.add BS BD) (Z.mul (Z.sq beta) (Z.add (Z.sq D) (Z.sq S))) :=
    Z.eq_trans (Z.add_comm BS BD) (Z.eq_symm (Z.mul_add (Z.sq beta) (Z.sq D) (Z.sq S)))
  have h2 : Z.eq (Z.add BD BS) (Z.mul (Z.sq beta) (Z.add (Z.sq D) (Z.sq S))) :=
    Z.eq_symm (Z.mul_add (Z.sq beta) (Z.sq D) (Z.sq S))
  let Target := Z.mul (Z.sq beta) (Z.add (Z.sq D) (Z.sq S))
  have twoTarget : Z.eq (Z.add Target Target)
      (Z.mul (Z.mul Z.two (Z.sq beta)) (Z.add (Z.sq D) (Z.sq S))) :=
    Z.eq_trans (Z.eq_symm (Z.add_mul (Z.sq beta) (Z.sq beta) _))
      (Z.eq_mul_right _ (Z.eq_symm (Z.eq_trans (Z.add_mul Z.one Z.one (Z.sq beta))
        (Z.eq_add (Z.one_mul _) (Z.one_mul _)))))
  exact Z.eq_trans (Z.eq_add (Z.eq_add q00 q01) (Z.eq_add q10 q11))
    (Z.eq_trans (Z.eq_add h1 h2) twoTarget)

/-- Necessary & Sufficient Conformal Commutativity Theorem:
    For any nontrivial rotary block (`beta != 0`), `||[R(alpha, beta), W]||_F^2 == 0` holds
    IF AND ONLY IF `W.m00 == W.m11` AND `W.m01 + W.m10 == 0` (`W` is a conformal rotation-dilation)! -/
theorem rope_commutes_iff_conformal_similitude (alpha : Z) {beta : Z} (hbeta : ¬ Z.eq beta Z.zero) (W : Mat2) :
    Z.eq (mat2FrobSq (mat2Sub (mat2Mul (rotaryBlock alpha beta) W)
                              (mat2Mul W (rotaryBlock alpha beta)))) Z.zero ↔
    (Z.eq W.m00 W.m11 ∧ Z.eq (Z.add W.m01 W.m10) Z.zero) := by
  have hFrob := rope_commutator_frob_sq_identity alpha beta W
  have h2bPos : Z.lt Z.zero (Z.mul Z.two (Z.sq beta)) :=
    Z.mul_pos (Z.lt_of_ltBool rfl) (Z.sq_pos_of_ne_zero hbeta)
  constructor
  · intro hZero
    have hProd0 : Z.eq (Z.mul (Z.mul Z.two (Z.sq beta))
                              (Z.add (Z.sq (Z.sub W.m00 W.m11)) (Z.sq (Z.add W.m01 W.m10)))) Z.zero :=
      Z.eq_trans (Z.eq_symm hFrob) hZero
    cases Z.mul_eq_zero_imp hProd0 with
    | inl h2b0 => exact False.elim (Z.lt_irrefl_eq h2bPos (Z.eq_symm h2b0))
    | inr hSum0 =>
      have hBoth := Z.sum_two_nonneg_eq_zero_imp (Z.sq_nonneg _) (Z.sq_nonneg _) hSum0
      have hd0 : Z.eq (Z.sub W.m00 W.m11) Z.zero := Z.sq_eq_zero_imp hBoth.1
      have hs0 : Z.eq (Z.add W.m01 W.m10) Z.zero := Z.sq_eq_zero_imp hBoth.2
      have hDiagEq : Z.eq W.m00 W.m11 :=
        Z.eq_trans (Z.eq_symm (Z.sub_add_cancel W.m00 W.m11))
          (Z.eq_trans (Z.eq_add hd0 (Z.eq_refl W.m11)) (Z.zero_add W.m11))
      exact ⟨hDiagEq, hs0⟩
  · intro ⟨hDiag, hSkew⟩
    have hd0 : Z.eq (Z.sub W.m00 W.m11) Z.zero :=
      Z.eq_trans (Z.eq_sub hDiag (Z.eq_refl W.m11)) (Z.sub_self W.m11)
    have hSqSum0 : Z.eq (Z.add (Z.sq (Z.sub W.m00 W.m11)) (Z.sq (Z.add W.m01 W.m10))) Z.zero :=
      Z.eq_trans (Z.eq_add (Z.eq_trans (Z.eq_mul hd0 hd0) (Z.mul_zero Z.zero))
                           (Z.eq_trans (Z.eq_mul hSkew hSkew) (Z.mul_zero Z.zero)))
        (Z.add_zero Z.zero)
    exact Z.eq_trans hFrob
      (Z.eq_trans (Z.eq_mul_left (Z.mul Z.two (Z.sq beta)) hSqSum0)
        (Z.mul_zero _))

/-- Strict Non-Commutativity Obstruction on Anisotropic Diagonal Up-Projections:
    Whenever `beta != 0` and `a != d`, `||[R(alpha, beta), diag(a, d)]||_F^2 > 0`! -/
theorem rope_anisotropic_diag_strict_noncommutation (alpha : Z) {beta a d : Z}
    (hbeta : ¬ Z.eq beta Z.zero) (haniso : ¬ Z.eq a d) :
    let W : Mat2 := ⟨a, Z.zero, Z.zero, d⟩
    Z.lt Z.zero (mat2FrobSq (mat2Sub (mat2Mul (rotaryBlock alpha beta) W)
                                     (mat2Mul W (rotaryBlock alpha beta)))) := by
  intro W
  have hDiffNe : ¬ Z.eq (Z.sub a d) Z.zero := by
    intro h0
    apply haniso
    exact Z.eq_trans (Z.eq_symm (Z.sub_add_cancel a d))
      (Z.eq_trans (Z.eq_add h0 (Z.eq_refl d)) (Z.zero_add d))
  have hPos1 : Z.lt Z.zero (Z.mul Z.two (Z.sq beta)) :=
    Z.mul_pos (Z.lt_of_ltBool rfl) (Z.sq_pos_of_ne_zero hbeta)
  have hPos2 : Z.lt Z.zero (Z.add (Z.sq (Z.sub W.m00 W.m11)) (Z.sq (Z.add W.m01 W.m10))) :=
    Z.lt_of_eq_left (Z.eq_symm (Z.add_zero Z.zero))
      (Z.lt_add_of_lt_of_le (Z.sq_pos_of_ne_zero hDiffNe) (Z.sq_nonneg _))
  exact Z.lt_of_eq_right (Z.mul_pos hPos1 hPos2)
    (Z.eq_symm (rope_commutator_frob_sq_identity alpha beta W))

/-- Canonical RoPE x Anisotropic MLA Up-Projection Witness (`R_t = [[3/5, -4/5], [4/5, 3/5]]`,
    `W_2 = diag(2, 1)`): cleared by `5^2 = 25`, `||[5 R_t, W_2]||_F^2 = 32`, so exact rational
    squared commutator Frobenius norm equals `32 / 25 > 0`! -/
theorem rope_mla_canonical_witness_32_25 :
    let R5 := rotaryBlock (Z.ofNat 3) (Z.ofNat 4)
    let W2 : Mat2 := ⟨Z.ofNat 2, Z.zero, Z.zero, Z.one⟩
    let frobCleared := mat2FrobSq (mat2Sub (mat2Mul R5 W2) (mat2Mul W2 R5))
    Z.eq frobCleared (Z.ofNat 32) ∧
    Q.eq ⟨frobCleared, 24⟩ ⟨Z.ofNat 32, 24⟩ ∧
    Q.lt Q.zero ⟨frobCleared, 24⟩ := by
  exact ⟨Z.eq_of_eqBool rfl, Q.eq_of_eqBool rfl, Q.lt_of_ltBool rfl⟩

/-- Decoupled-RoPE Orthogonal Content + Positional Subspace Factorization Theorem:
    Splitting `k_t = (W_UK * c_t) ⊕ (R_t * k_pe)` and `q_s = q_nope ⊕ (R_s * q_pe)` separates
    content latent absorption `<W_UK^T q_nope, c_t>` from rotary relative phase `<R_s q_pe, R_t k_pe>`
    with identically `0` cross-subspace phase leakage across ALL positions `(s, t)` and ALL `W_UK`! -/
theorem decoupled_mla_rope_exact_factorization
    (c_t : Z) (q_nope w_uk : List Z) (a_s b_s a_t b_t qpe0 qpe1 kpe0 kpe1 : Z) :
    let k_content := scaleListZ c_t w_uk
    let rq := mat2Vec (rotaryBlock a_s b_s) qpe0 qpe1
    let rk := mat2Vec (rotaryBlock a_t b_t) kpe0 kpe1
    let directTotal := Z.add (dotListZ q_nope k_content)
                             (Z.add (Z.mul rq.1 rk.1) (Z.mul rq.2 rk.2))
    let absorbedTotal := Z.add (Z.mul (dotListZ w_uk q_nope) c_t)
                               (Z.add (Z.mul rq.1 rk.1) (Z.mul rq.2 rk.2))
    Z.eq directTotal absorbedTotal ∧ Z.eq (Z.sub directTotal absorbedTotal) Z.zero := by
  intro k_content rq rk directTotal absorbedTotal
  have hAbs := mla_rank1_absorption_list_law c_t q_nope w_uk
  have hEq : Z.eq directTotal absorbedTotal := Z.eq_add hAbs (Z.eq_refl _)
  exact ⟨hEq, Z.eq_trans (Z.eq_sub hEq (Z.eq_refl _)) (Z.sub_self _)⟩

/-! ## Section 6: Flash Online-Softmax Projective Semigroup, Independent-Gauge Monoid, & Drift -/

set_option genInjectivity false in
/-- Homogeneous projective online-softmax tile accumulator `(zDenPred, nNum)` representing
    positive denominator `Z = zDenPred + 1 > 0` and value-weighted numerator `N in Z`
    (output value `O = N / Z in Q`). -/
structure SoftmaxTile where
  zPred : Nat
  nNum : Z

def tileZ (T : SoftmaxTile) : Z := Z.ofNat (T.zPred + 1)
def tileOutputQ (T : SoftmaxTile) : Q := ⟨T.nNum, T.zPred⟩

/-- Exact gauge-aligned merge of two tiles already expressed in a common log-max chart:
    `(Z_1, N_1) (+) (Z_2, N_2) = (Z_1 + Z_2, N_1 + N_2)`. -/
def tileMerge (T1 T2 : SoftmaxTile) : SoftmaxTile :=
  ⟨T1.zPred + T2.zPred + 1, Z.add T1.nNum T2.nNum⟩

/-- Positive gauge rescaling of a tile by `alpha = aPred + 1 > 0`:
    `alpha * (Z, N) = (alpha * Z, alpha * N)`. -/
def tileScalePos (aPred : Nat) (T : SoftmaxTile) : SoftmaxTile :=
  ⟨Q.mulDenPred aPred T.zPred, Z.mul (Z.ofNat (aPred + 1)) T.nNum⟩

theorem tileZ_merge_eq (T1 T2 : SoftmaxTile) :
    Z.eq (tileZ (tileMerge T1 T2)) (Z.add (tileZ T1) (tileZ T2)) := by
  unfold tileZ tileMerge
  have hNat : (T1.zPred + T2.zPred + 1) + 1 = (T1.zPred + 1) + (T2.zPred + 1) := by
    rw [Nat.add_assoc (T1.zPred + T2.zPred) 1 1]
    exact (nat_add4_swap T1.zPred T2.zPred 1 1)
  rw [hNat]
  exact Z.eq_refl _

/-- Projective Gauge Invariance of Tile Output: scaling both `Z` and `N` by `alpha > 0`
    leaves `O = (alpha N) / (alpha Z) == N / Z` identically invariant! -/
theorem online_softmax_tile_gauge_invariance (aPred : Nat) (T : SoftmaxTile) :
    Q.eq (tileOutputQ (tileScalePos aPred T)) (tileOutputQ T) :=
  Q.projective_scale_invariance T.nNum T.zPred aPred

/-- Joint Two-Tile Rescaling Invariance (`O_split_exact == O_full` for any `alpha > 0`). -/
theorem online_softmax_joint_rescale_invariance (aPred : Nat) (T1 T2 : SoftmaxTile) :
    Q.eq (tileOutputQ (tileMerge (tileScalePos aPred T1) (tileScalePos aPred T2)))
         (tileOutputQ (tileMerge T1 T2)) := by
  unfold tileOutputQ tileMerge tileScalePos Q.eq Q.den
  let A := Z.ofNat (aPred + 1)
  have hNum : Z.eq (Z.add (Z.mul A T1.nNum) (Z.mul A T2.nNum))
                   (Z.mul A (Z.add T1.nNum T2.nNum)) :=
    Z.eq_symm (Z.mul_add A T1.nNum T2.nNum)
  have hDenNat : (Q.mulDenPred aPred T1.zPred + Q.mulDenPred aPred T2.zPred + 1) + 1 =
                 (aPred + 1) * ((T1.zPred + T2.zPred + 1) + 1) := by
    have s1 : (Q.mulDenPred aPred T1.zPred + Q.mulDenPred aPred T2.zPred + 1) + 1 =
              (Q.mulDenPred aPred T1.zPred + 1) + (Q.mulDenPred aPred T2.zPred + 1) := by
      rw [Nat.add_assoc (Q.mulDenPred aPred T1.zPred + Q.mulDenPred aPred T2.zPred) 1 1]
      exact nat_add4_swap (Q.mulDenPred aPred T1.zPred) (Q.mulDenPred aPred T2.zPred) 1 1
    have s2 : (T1.zPred + T2.zPred + 1) + 1 = (T1.zPred + 1) + (T2.zPred + 1) := by
      rw [Nat.add_assoc (T1.zPred + T2.zPred) 1 1]
      exact nat_add4_swap T1.zPred T2.zPred 1 1
    rw [s1, s2, Q.mulDenPred_succ aPred T1.zPred, Q.mulDenPred_succ aPred T2.zPred,
        ← Nat.mul_add (aPred + 1) (T1.zPred + 1) (T2.zPred + 1)]
  let Dsum := (T1.zPred + T2.zPred + 1) + 1
  let Nsum := Z.add T1.nNum T2.nNum
  have hDenZ : Z.eq (Z.ofNat ((Q.mulDenPred aPred T1.zPred + Q.mulDenPred aPred T2.zPred + 1) + 1))
                    (Z.mul A (Z.ofNat Dsum)) := by
    rw [hDenNat]
    exact Z.ofNat_mul (aPred + 1) Dsum
  have hL : Z.eq (Z.mul (Z.add (Z.mul A T1.nNum) (Z.mul A T2.nNum)) (Z.ofNat Dsum))
                 (Z.mul A (Z.mul Nsum (Z.ofNat Dsum))) :=
    Z.eq_trans (Z.eq_mul_right (Z.ofNat Dsum) hNum) (Z.mul_assoc A Nsum (Z.ofNat Dsum))
  have hR : Z.eq (Z.mul Nsum (Z.ofNat ((Q.mulDenPred aPred T1.zPred + Q.mulDenPred aPred T2.zPred + 1) + 1)))
                 (Z.mul A (Z.mul Nsum (Z.ofNat Dsum))) :=
    Z.eq_trans (Z.eq_mul_left Nsum hDenZ)
      (Z.eq_trans (Z.eq_symm (Z.mul_assoc Nsum A (Z.ofNat Dsum)))
        (Z.eq_trans (Z.eq_mul_right (Z.ofNat Dsum) (Z.mul_comm Nsum A))
          (Z.mul_assoc A Nsum (Z.ofNat Dsum))))
  exact Z.eq_trans hL (Z.eq_symm hR)

/-- Exact Common-Chart Commutative Semigroup Commutativity across Nonempty Tiles (`Z > 0`):
    `O(T1 (+) T2) == O(T2 (+) T1)`. -/
theorem online_softmax_semigroup_comm (T1 T2 : SoftmaxTile) :
    Q.eq (tileOutputQ (tileMerge T1 T2)) (tileOutputQ (tileMerge T2 T1)) := by
  unfold tileOutputQ tileMerge Q.eq Q.den
  have hz : T1.zPred + T2.zPred = T2.zPred + T1.zPred := Nat.add_comm T1.zPred T2.zPred
  rw [hz]
  exact Z.eq_mul_right _ (Z.add_comm T1.nNum T2.nNum)

/-- Exact Common-Chart Commutative Semigroup Associativity across Nonempty Tile Trees (`Z > 0`):
    `O((T1 (+) T2) (+) T3) == O(T1 (+) (T2 (+) T3))`. -/
theorem online_softmax_semigroup_assoc (T1 T2 T3 : SoftmaxTile) :
    Q.eq (tileOutputQ (tileMerge (tileMerge T1 T2) T3))
         (tileOutputQ (tileMerge T1 (tileMerge T2 T3))) := by
  unfold tileOutputQ tileMerge Q.eq Q.den
  have hz : (T1.zPred + T2.zPred + 1) + T3.zPred + 1 =
            T1.zPred + (T2.zPred + T3.zPred + 1) + 1 := by
    rw [Nat.add_assoc (T1.zPred + T2.zPred) 1 T3.zPred,
        Nat.add_comm 1 T3.zPred,
        ← Nat.add_assoc (T1.zPred + T2.zPred) T3.zPred 1,
        Nat.add_assoc T1.zPred T2.zPred T3.zPred,
        Nat.add_assoc T1.zPred (T2.zPred + T3.zPred) 1]
  rw [hz]
  exact Z.eq_mul_right _ (Z.add_assoc T1.nNum T2.nNum T3.nNum)

/-- Four-Tile Common-Chart Partition-Tree Invariance (`((T1 + T2) + (T3 + T4)) == (((T1 + T2) + T3) + T4)`). -/
theorem online_softmax_four_tile_tree_invariance (T1 T2 T3 T4 : SoftmaxTile) :
    Q.eq (tileOutputQ (tileMerge (tileMerge T1 T2) (tileMerge T3 T4)))
         (tileOutputQ (tileMerge (tileMerge (tileMerge T1 T2) T3) T4)) :=
  Q.eq_symm (online_softmax_semigroup_assoc (tileMerge T1 T2) T3 T4)

private def tileEq (T1 T2 : SoftmaxTile) : Prop :=
  T1.zPred = T2.zPred ∧ Z.eq T1.nNum T2.nNum

private theorem mulDenPred_comm_local (a b : Nat) : Q.mulDenPred a b = Q.mulDenPred b a := by
  unfold Q.mulDenPred
  rw [Nat.mul_comm a b, Nat.add_assoc (b * a) a b, Nat.add_comm a b, ← Nat.add_assoc]

private theorem mulDenPred_assoc_local (a b c : Nat) :
    Q.mulDenPred (Q.mulDenPred a b) c = Q.mulDenPred a (Q.mulDenPred b c) := by
  have hs : Q.mulDenPred (Q.mulDenPred a b) c + 1 = Q.mulDenPred a (Q.mulDenPred b c) + 1 := by
    rw [Q.mulDenPred_succ (Q.mulDenPred a b) c,
        Q.mulDenPred_succ a b,
        Q.mulDenPred_succ a (Q.mulDenPred b c),
        Q.mulDenPred_succ b c]
    exact nat_mul_assoc_local (a + 1) (b + 1) (c + 1)
  exact Nat.succ.inj hs

private theorem tileEq_trans_local {A B C : SoftmaxTile}
    (h1 : tileEq A B) (h2 : tileEq B C) : tileEq A C :=
  ⟨Eq.trans h1.1 h2.1, Z.eq_trans h1.2 h2.2⟩

private theorem tileOutputQ_eq_of_tileEq {T1 T2 : SoftmaxTile} (h : tileEq T1 T2) :
    Q.eq (tileOutputQ T1) (tileOutputQ T2) := by
  unfold tileOutputQ Q.eq Q.den
  rw [h.1]
  exact Z.eq_mul_right _ h.2

private theorem tileMerge_cong_local {A1 A2 B1 B2 : SoftmaxTile}
    (hA : tileEq A1 A2) (hB : tileEq B1 B2) : tileEq (tileMerge A1 B1) (tileMerge A2 B2) := by
  refine ⟨?_, Z.eq_add hA.2 hB.2⟩
  change A1.zPred + B1.zPred + 1 = A2.zPred + B2.zPred + 1
  rw [hA.1, hB.1]

private theorem tileScalePos_eq_scale_local {a b : Nat} (h : a = b) (T : SoftmaxTile) :
    tileEq (tileScalePos a T) (tileScalePos b T) := by
  rw [h]
  exact ⟨rfl, Z.eq_refl _⟩

private theorem tileScalePos_cong_local {a b : Nat} (hg : a = b) {T1 T2 : SoftmaxTile}
    (hT : tileEq T1 T2) : tileEq (tileScalePos a T1) (tileScalePos b T2) := by
  rw [hg]
  unfold tileEq tileScalePos
  rw [hT.1]
  exact ⟨rfl, Z.eq_mul_left (Z.ofNat (b + 1)) hT.2⟩

private theorem tileScalePos_comp_local (aPred bPred : Nat) (T : SoftmaxTile) :
    tileEq (tileScalePos aPred (tileScalePos bPred T)) (tileScalePos (Q.mulDenPred aPred bPred) T) :=
  ⟨(mulDenPred_assoc_local aPred bPred T.zPred).symm,
   Z.eq_trans
     (Z.eq_symm (Z.mul_assoc (Z.ofNat (aPred + 1)) (Z.ofNat (bPred + 1)) T.nNum))
     (Z.eq_mul_right T.nNum (Z.eq_symm (Q.den_mul_eq aPred bPred)))⟩

private theorem tileScalePos_merge_distrib_local (aPred : Nat) (T1 T2 : SoftmaxTile) :
    tileEq (tileScalePos aPred (tileMerge T1 T2))
           (tileMerge (tileScalePos aPred T1) (tileScalePos aPred T2)) := by
  refine ⟨?_, Z.mul_add (Z.ofNat (aPred + 1)) T1.nNum T2.nNum⟩
  have hs : Q.mulDenPred aPred (T1.zPred + T2.zPred + 1) + 1 =
            (Q.mulDenPred aPred T1.zPred + Q.mulDenPred aPred T2.zPred + 1) + 1 := by
    have s1 : (Q.mulDenPred aPred T1.zPred + Q.mulDenPred aPred T2.zPred + 1) + 1 =
              (Q.mulDenPred aPred T1.zPred + 1) + (Q.mulDenPred aPred T2.zPred + 1) := by
      rw [Nat.add_assoc (Q.mulDenPred aPred T1.zPred + Q.mulDenPred aPred T2.zPred) 1 1]
      exact nat_add4_swap (Q.mulDenPred aPred T1.zPred) (Q.mulDenPred aPred T2.zPred) 1 1
    have s2 : (T1.zPred + T2.zPred + 1) + 1 = (T1.zPred + 1) + (T2.zPred + 1) := by
      rw [Nat.add_assoc (T1.zPred + T2.zPred) 1 1]
      exact nat_add4_swap T1.zPred T2.zPred 1 1
    rw [Q.mulDenPred_succ aPred (T1.zPred + T2.zPred + 1), s1, s2,
        Q.mulDenPred_succ aPred T1.zPred, Q.mulDenPred_succ aPred T2.zPred,
        Nat.mul_add (aPred + 1) (T1.zPred + 1) (T2.zPred + 1)]
  exact Nat.succ.inj hs

set_option genInjectivity false in
/-- Nonempty online-softmax tile summary paired with its own independently chosen positive
    local gauge `g = gPred + 1 > 0` (`tile = g * tile_ref` relative to the global reference chart). -/
structure GaugedTile where
  gPred : Nat
  tile : SoftmaxTile

/-- Shared-gauge transition merge of two tiles expressed in *independently chosen* local gauges
    `g1 = G1.gPred + 1` and `g2 = G2.gPred + 1`: rescales `G1.tile` by `g2` and `G2.tile` by `g1`
    so both live in the common gauge `g1 * g2`, then adds them in that shared chart. -/
def gaugedMerge (G1 G2 : GaugedTile) : GaugedTile :=
  ⟨Q.mulDenPred G1.gPred G2.gPred,
   tileMerge (tileScalePos G2.gPred G1.tile) (tileScalePos G1.gPred G2.tile)⟩

private def gaugedEq (A B : GaugedTile) : Prop :=
  A.gPred = B.gPred ∧ tileEq A.tile B.tile

private theorem gaugedEq_refl_local (A : GaugedTile) : gaugedEq A A :=
  ⟨rfl, ⟨rfl, Z.eq_refl _⟩⟩

private theorem gaugedEq_trans_local {A B C : GaugedTile}
    (h1 : gaugedEq A B) (h2 : gaugedEq B C) : gaugedEq A C :=
  ⟨Eq.trans h1.1 h2.1, tileEq_trans_local h1.2 h2.2⟩

private theorem gaugedMerge_cong_local {A1 A2 B1 B2 : GaugedTile}
    (hA : gaugedEq A1 A2) (hB : gaugedEq B1 B2) :
    gaugedEq (gaugedMerge A1 B1) (gaugedMerge A2 B2) := by
  refine ⟨?_, tileMerge_cong_local (tileScalePos_cong_local hB.1 hA.2)
                                   (tileScalePos_cong_local hA.1 hB.2)⟩
  change Q.mulDenPred A1.gPred B1.gPred = Q.mulDenPred A2.gPred B2.gPred
  rw [hA.1, hB.1]

private theorem gaugedMerge_comm_exact_local (A B : GaugedTile) :
    gaugedEq (gaugedMerge A B) (gaugedMerge B A) := by
  refine ⟨mulDenPred_comm_local A.gPred B.gPred, ?_⟩
  unfold gaugedMerge tileEq tileMerge
  exact ⟨by rw [Nat.add_comm (tileScalePos B.gPred A.tile).zPred (tileScalePos A.gPred B.tile).zPred],
         Z.add_comm _ _⟩

/-- Independent-Gauge Online-Softmax Chart Transition Theorem:
    Two nonempty reference tiles `R1`, `R2` expressed in two *independently chosen* positive
    gauges `g1 = g1Pred + 1` and `g2 = g2Pred + 1` transition under `gaugedMerge` into one
    shared gauge `g1 * g2` and recover the exact reference output `O(R1 (+) R2)` in `Q`. -/
theorem online_softmax_gauged_independent_chart_merge
    (g1Pred g2Pred : Nat) (R1 R2 : SoftmaxTile) :
    Q.eq (tileOutputQ (gaugedMerge ⟨g1Pred, tileScalePos g1Pred R1⟩
                                   ⟨g2Pred, tileScalePos g2Pred R2⟩).tile)
         (tileOutputQ (tileMerge R1 R2)) := by
  let gCommon := Q.mulDenPred g1Pred g2Pred
  have h1 : tileEq (tileScalePos g2Pred (tileScalePos g1Pred R1)) (tileScalePos gCommon R1) :=
    tileEq_trans_local (tileScalePos_comp_local g2Pred g1Pred R1)
      (tileScalePos_eq_scale_local (mulDenPred_comm_local g2Pred g1Pred) R1)
  have h2 : tileEq (tileScalePos g1Pred (tileScalePos g2Pred R2)) (tileScalePos gCommon R2) :=
    tileScalePos_comp_local g1Pred g2Pred R2
  have hMerge : tileEq
      (gaugedMerge ⟨g1Pred, tileScalePos g1Pred R1⟩ ⟨g2Pred, tileScalePos g2Pred R2⟩).tile
      (tileMerge (tileScalePos gCommon R1) (tileScalePos gCommon R2)) :=
    tileMerge_cong_local h1 h2
  exact Q.eq_trans (tileOutputQ_eq_of_tileEq hMerge)
                   (online_softmax_joint_rescale_invariance gCommon R1 R2)

/-- Exact Commutativity of Independent-Gauge Tile Merging:
    merged gauges `g1 * g2 = g2 * g1` and rational outputs `O(G1 (+) G2) == O(G2 (+) G1)` agree. -/
theorem online_softmax_gauged_comm (G1 G2 : GaugedTile) :
    (gaugedMerge G1 G2).gPred = (gaugedMerge G2 G1).gPred ∧
    Q.eq (tileOutputQ (gaugedMerge G1 G2).tile) (tileOutputQ (gaugedMerge G2 G1).tile) :=
  ⟨mulDenPred_comm_local G1.gPred G2.gPred,
   online_softmax_semigroup_comm (tileScalePos G2.gPred G1.tile) (tileScalePos G1.gPred G2.tile)⟩

/-- Exact Associativity of Independent-Gauge Tile Merging:
    merged gauges `(g1 * g2) * g3 = g1 * (g2 * g3)` and rational outputs agree across reassociation. -/
theorem online_softmax_gauged_assoc (G1 G2 G3 : GaugedTile) :
    (gaugedMerge (gaugedMerge G1 G2) G3).gPred = (gaugedMerge G1 (gaugedMerge G2 G3)).gPred ∧
    Q.eq (tileOutputQ (gaugedMerge (gaugedMerge G1 G2) G3).tile)
         (tileOutputQ (gaugedMerge G1 (gaugedMerge G2 G3)).tile) := by
  let S1 := tileScalePos (Q.mulDenPred G2.gPred G3.gPred) G1.tile
  let S2 := tileScalePos (Q.mulDenPred G1.gPred G3.gPred) G2.tile
  let S3 := tileScalePos (Q.mulDenPred G1.gPred G2.gPred) G3.tile
  have hL1 : tileEq (tileScalePos G3.gPred (tileScalePos G2.gPred G1.tile)) S1 :=
    tileEq_trans_local (tileScalePos_comp_local G3.gPred G2.gPred G1.tile)
      (tileScalePos_eq_scale_local (mulDenPred_comm_local G3.gPred G2.gPred) G1.tile)
  have hL2 : tileEq (tileScalePos G3.gPred (tileScalePos G1.gPred G2.tile)) S2 :=
    tileEq_trans_local (tileScalePos_comp_local G3.gPred G1.gPred G2.tile)
      (tileScalePos_eq_scale_local (mulDenPred_comm_local G3.gPred G1.gPred) G2.tile)
  have hL : tileEq (gaugedMerge (gaugedMerge G1 G2) G3).tile (tileMerge (tileMerge S1 S2) S3) :=
    tileMerge_cong_local
      (tileEq_trans_local
        (tileScalePos_merge_distrib_local G3.gPred
          (tileScalePos G2.gPred G1.tile) (tileScalePos G1.gPred G2.tile))
        (tileMerge_cong_local hL1 hL2))
      ⟨rfl, Z.eq_refl _⟩
  have hR2 : tileEq (tileScalePos G1.gPred (tileScalePos G3.gPred G2.tile)) S2 :=
    tileScalePos_comp_local G1.gPred G3.gPred G2.tile
  have hR3 : tileEq (tileScalePos G1.gPred (tileScalePos G2.gPred G3.tile)) S3 :=
    tileScalePos_comp_local G1.gPred G2.gPred G3.tile
  have hR : tileEq (gaugedMerge G1 (gaugedMerge G2 G3)).tile (tileMerge S1 (tileMerge S2 S3)) :=
    tileMerge_cong_local
      ⟨rfl, Z.eq_refl _⟩
      (tileEq_trans_local
        (tileScalePos_merge_distrib_local G1.gPred
          (tileScalePos G3.gPred G2.tile) (tileScalePos G2.gPred G3.tile))
        (tileMerge_cong_local hR2 hR3))
  exact ⟨mulDenPred_assoc_local G1.gPred G2.gPred G3.gPred,
    Q.eq_trans (tileOutputQ_eq_of_tileEq hL)
      (Q.eq_trans (online_softmax_semigroup_assoc S1 S2 S3)
        (Q.eq_symm (tileOutputQ_eq_of_tileEq hR)))⟩

/-- Four-Tile Independent-Gauge Partition-Tree Invariance:
    Left-fold, right-fold, balanced, and reversed reductions of four independently gauged tiles
    all produce identical rational outputs in `Q`. -/
theorem online_softmax_gauged_four_tile_tree_invariance (G1 G2 G3 G4 : GaugedTile) :
    let balanced := gaugedMerge (gaugedMerge G1 G2) (gaugedMerge G3 G4)
    let leftFold := gaugedMerge (gaugedMerge (gaugedMerge G1 G2) G3) G4
    let rightFold := gaugedMerge G1 (gaugedMerge G2 (gaugedMerge G3 G4))
    let reversed := gaugedMerge (gaugedMerge (gaugedMerge G4 G3) G2) G1
    Q.eq (tileOutputQ leftFold.tile) (tileOutputQ balanced.tile) ∧
    Q.eq (tileOutputQ rightFold.tile) (tileOutputQ balanced.tile) ∧
    Q.eq (tileOutputQ reversed.tile) (tileOutputQ balanced.tile) := by
  intro balanced leftFold rightFold reversed
  have hLB : Q.eq (tileOutputQ leftFold.tile) (tileOutputQ balanced.tile) :=
    (online_softmax_gauged_assoc (gaugedMerge G1 G2) G3 G4).2
  have hBR : Q.eq (tileOutputQ balanced.tile) (tileOutputQ rightFold.tile) :=
    (online_softmax_gauged_assoc G1 G2 (gaugedMerge G3 G4)).2
  have hRB : Q.eq (tileOutputQ rightFold.tile) (tileOutputQ balanced.tile) :=
    Q.eq_symm hBR
  have hRevEq : gaugedEq reversed rightFold :=
    gaugedEq_trans_local
      (gaugedMerge_cong_local
        (gaugedEq_trans_local
          (gaugedMerge_cong_local (gaugedMerge_comm_exact_local G4 G3) (gaugedEq_refl_local G2))
          (gaugedMerge_comm_exact_local (gaugedMerge G3 G4) G2))
        (gaugedEq_refl_local G1))
      (gaugedMerge_comm_exact_local (gaugedMerge G2 (gaugedMerge G3 G4)) G1)
  have hRevB : Q.eq (tileOutputQ reversed.tile) (tileOutputQ balanced.tile) :=
    Q.eq_trans (tileOutputQ_eq_of_tileEq hRevEq.2) hRB
  exact ⟨hLB, hRB, hRevB⟩

set_option genInjectivity false in
/-- Online-softmax tile summary with an explicit `empty` identity (empty or all-masked tile)
    adjoined to nonempty gauged summaries carrying positive denominators `Z > 0`. -/
inductive SoftmaxSummary where
  | empty : SoftmaxSummary
  | nonempty : GaugedTile → SoftmaxSummary

/-- Commutative monoid merge on `SoftmaxSummary`: `empty` is the exact two-sided identity,
    and two nonempty summaries transition into one shared gauge via `gaugedMerge`. -/
def summaryMerge : SoftmaxSummary → SoftmaxSummary → SoftmaxSummary
  | SoftmaxSummary.empty, SoftmaxSummary.empty => SoftmaxSummary.empty
  | SoftmaxSummary.empty, SoftmaxSummary.nonempty G2 => SoftmaxSummary.nonempty G2
  | SoftmaxSummary.nonempty G1, SoftmaxSummary.empty => SoftmaxSummary.nonempty G1
  | SoftmaxSummary.nonempty G1, SoftmaxSummary.nonempty G2 =>
      SoftmaxSummary.nonempty (gaugedMerge G1 G2)

/-- Normalization guard: returns `Option.none` on `empty` (never dividing by `Z = 0` on
    empty/all-masked tiles) and `Option.some (N / Z)` on any nonempty summary (`Z > 0`). -/
def summaryOutputQ : SoftmaxSummary → Option Q
  | SoftmaxSummary.empty => Option.none
  | SoftmaxSummary.nonempty G => Option.some (tileOutputQ G.tile)

/-- Output equivalence on `SoftmaxSummary`. -/
def summaryOutputEq : SoftmaxSummary → SoftmaxSummary → Prop
  | SoftmaxSummary.empty, SoftmaxSummary.empty => True
  | SoftmaxSummary.empty, SoftmaxSummary.nonempty _ => False
  | SoftmaxSummary.nonempty _, SoftmaxSummary.empty => False
  | SoftmaxSummary.nonempty G1, SoftmaxSummary.nonempty G2 =>
      Q.eq (tileOutputQ G1.tile) (tileOutputQ G2.tile)

theorem online_softmax_summary_empty_guard :
    summaryOutputQ SoftmaxSummary.empty = Option.none := rfl

theorem online_softmax_summary_monoid_left_id (s : SoftmaxSummary) :
    summaryMerge SoftmaxSummary.empty s = s := by
  cases s with
  | empty => rfl
  | nonempty _ => rfl

theorem online_softmax_summary_monoid_right_id (s : SoftmaxSummary) :
    summaryMerge s SoftmaxSummary.empty = s := by
  cases s with
  | empty => rfl
  | nonempty _ => rfl

theorem online_softmax_summary_monoid_comm (s1 s2 : SoftmaxSummary) :
    summaryOutputEq (summaryMerge s1 s2) (summaryMerge s2 s1) := by
  cases s1 with
  | empty =>
    cases s2 with
    | empty => exact True.intro
    | nonempty G2 => exact Q.eq_refl (tileOutputQ G2.tile)
  | nonempty G1 =>
    cases s2 with
    | empty => exact Q.eq_refl (tileOutputQ G1.tile)
    | nonempty G2 => exact (online_softmax_gauged_comm G1 G2).2

theorem online_softmax_summary_monoid_assoc (s1 s2 s3 : SoftmaxSummary) :
    summaryOutputEq (summaryMerge (summaryMerge s1 s2) s3)
                    (summaryMerge s1 (summaryMerge s2 s3)) := by
  cases s1 with
  | empty =>
    cases s2 with
    | empty =>
      cases s3 with
      | empty => exact True.intro
      | nonempty G3 => exact Q.eq_refl (tileOutputQ G3.tile)
    | nonempty G2 =>
      cases s3 with
      | empty => exact Q.eq_refl (tileOutputQ G2.tile)
      | nonempty G3 => exact Q.eq_refl (tileOutputQ (gaugedMerge G2 G3).tile)
  | nonempty G1 =>
    cases s2 with
    | empty =>
      cases s3 with
      | empty => exact Q.eq_refl (tileOutputQ G1.tile)
      | nonempty G3 => exact Q.eq_refl (tileOutputQ (gaugedMerge G1 G3).tile)
    | nonempty G2 =>
      cases s3 with
      | empty => exact Q.eq_refl (tileOutputQ (gaugedMerge G1 G2).tile)
      | nonempty G3 => exact (online_softmax_gauged_assoc G1 G2 G3).2

/-- Exact Closed-Form Asymmetric Rescaling Drift Identity (cleared by `q * (Z_1 + Z_2) * (q Z_1 + p Z_2)`
    for rational shift factor `alpha = p / q`):
    `(q N_1 + p N_2)(Z_1 + Z_2) - (N_1 + N_2)(q Z_1 + p Z_2) == (q - p)(N_1 Z_2 - N_2 Z_1)`! -/
theorem online_softmax_asymmetric_drift_identity (p q N1 N2 Z1 Z2 : Z) :
    Z.eq (Z.sub (Z.mul (Z.add (Z.mul q N1) (Z.mul p N2)) (Z.add Z1 Z2))
                (Z.mul (Z.add N1 N2) (Z.add (Z.mul q Z1) (Z.mul p Z2))))
         (Z.mul (Z.sub q p) (Z.sub (Z.mul N1 Z2) (Z.mul N2 Z1))) := by
  have hL : Z.eq (Z.mul (Z.add (Z.mul q N1) (Z.mul p N2)) (Z.add Z1 Z2))
      (Z.add (Z.add (Z.mul (Z.mul q N1) Z1) (Z.mul (Z.mul q N1) Z2))
             (Z.add (Z.mul (Z.mul p N2) Z1) (Z.mul (Z.mul p N2) Z2))) :=
    Z.eq_trans (Z.add_mul (Z.mul q N1) (Z.mul p N2) (Z.add Z1 Z2))
      (Z.eq_add (Z.mul_add (Z.mul q N1) Z1 Z2) (Z.mul_add (Z.mul p N2) Z1 Z2))
  have hR1 : Z.eq (Z.mul (Z.add N1 N2) (Z.add (Z.mul q Z1) (Z.mul p Z2)))
      (Z.add (Z.add (Z.mul N1 (Z.mul q Z1)) (Z.mul N1 (Z.mul p Z2)))
             (Z.add (Z.mul N2 (Z.mul q Z1)) (Z.mul N2 (Z.mul p Z2)))) :=
    Z.eq_trans (Z.add_mul N1 N2 (Z.add (Z.mul q Z1) (Z.mul p Z2)))
      (Z.eq_add (Z.mul_add N1 (Z.mul q Z1) (Z.mul p Z2)) (Z.mul_add N2 (Z.mul q Z1) (Z.mul p Z2)))
  have swap3 : ∀ (a b c : Z), Z.eq (Z.mul a (Z.mul b c)) (Z.mul (Z.mul b a) c) := by
    intro a b c
    exact Z.eq_trans (Z.eq_symm (Z.mul_assoc a b c)) (Z.eq_mul_right c (Z.mul_comm a b))
  have hR2 : Z.eq (Z.mul (Z.add N1 N2) (Z.add (Z.mul q Z1) (Z.mul p Z2)))
      (Z.add (Z.add (Z.mul (Z.mul q N1) Z1) (Z.mul p (Z.mul N1 Z2)))
             (Z.add (Z.mul q (Z.mul N2 Z1)) (Z.mul (Z.mul p N2) Z2))) :=
    Z.eq_trans hR1
      (Z.eq_add (Z.eq_add (swap3 N1 q Z1)
                          (Z.eq_trans (swap3 N1 p Z2) (Z.mul_assoc p N1 Z2)))
                (Z.eq_add (Z.eq_trans (swap3 N2 q Z1) (Z.mul_assoc q N2 Z1))
                          (swap3 N2 p Z2)))
  have hL2 : Z.eq (Z.mul (Z.add (Z.mul q N1) (Z.mul p N2)) (Z.add Z1 Z2))
      (Z.add (Z.add (Z.mul (Z.mul q N1) Z1) (Z.mul q (Z.mul N1 Z2)))
             (Z.add (Z.mul p (Z.mul N2 Z1)) (Z.mul (Z.mul p N2) Z2))) :=
    Z.eq_trans hL
      (Z.eq_add (Z.eq_add (Z.eq_refl _) (Z.mul_assoc q N1 Z2))
                (Z.eq_add (Z.mul_assoc p N2 Z1) (Z.eq_refl _)))
  let A := Z.mul (Z.mul q N1) Z1
  let D := Z.mul (Z.mul p N2) Z2
  let X := Z.mul N1 Z2
  let Y := Z.mul N2 Z1
  have hSubPair : ∀ (U1 U2 V1 V2 : Z),
      Z.eq (Z.sub (Z.add U1 U2) (Z.add V1 V2)) (Z.add (Z.sub U1 V1) (Z.sub U2 V2)) := by
    intro U1 U2 V1 V2
    exact Z.add4_swap U1 U2 (Z.neg V1) (Z.neg V2)
  have hCancelL : Z.eq (Z.sub (Z.add A (Z.mul q X)) (Z.add A (Z.mul p X)))
                       (Z.mul (Z.sub q p) X) :=
    Z.eq_trans (hSubPair A (Z.mul q X) A (Z.mul p X))
      (Z.eq_trans (Z.eq_add (Z.sub_self A) (Z.eq_symm (Z.sub_mul q p X)))
        (Z.zero_add _))
  have hCancelR : Z.eq (Z.sub (Z.add (Z.mul p Y) D) (Z.add (Z.mul q Y) D))
                       (Z.neg (Z.mul (Z.sub q p) Y)) :=
    Z.eq_trans (hSubPair (Z.mul p Y) D (Z.mul q Y) D)
      (Z.eq_trans (Z.eq_add (Z.eq_refl _) (Z.sub_self D))
        (Z.eq_trans (Z.add_zero _)
          (Z.eq_trans (Z.eq_symm (Z.neg_sub (Z.mul q Y) (Z.mul p Y)))
            (Z.eq_neg (Z.eq_symm (Z.sub_mul q p Y))))))
  exact Z.eq_trans (Z.eq_sub hL2 hR2)
    (Z.eq_trans (hSubPair (Z.add A (Z.mul q X)) (Z.add (Z.mul p Y) D)
                          (Z.add A (Z.mul p X)) (Z.add (Z.mul q Y) D))
      (Z.eq_trans (Z.eq_add hCancelL hCancelR)
        (Z.eq_symm (Z.mul_sub (Z.sub q p) X Y))))

/-- Asymmetric Rescaling Drift Strict Non-Vanishing Theorem:
    Whenever `alpha = p / q != 1` (`p != q`) and the two tiles have distinct means (`N_1 Z_2 != N_2 Z_1`),
    asymmetric online-softmax rescaling strictly corrupts the attention output (`drift != 0`)! -/
theorem online_softmax_asymmetric_drift_nonzero {p q N1 N2 Z1 Z2 : Z}
    (hAlphaNe1 : ¬ Z.eq q p) (hMeanNe : ¬ Z.eq (Z.mul N1 Z2) (Z.mul N2 Z1)) :
    ¬ Z.eq (Z.sub (Z.mul (Z.add (Z.mul q N1) (Z.mul p N2)) (Z.add Z1 Z2))
                  (Z.mul (Z.add N1 N2) (Z.add (Z.mul q Z1) (Z.mul p Z2)))) Z.zero := by
  intro h0
  have hProd0 : Z.eq (Z.mul (Z.sub q p) (Z.sub (Z.mul N1 Z2) (Z.mul N2 Z1))) Z.zero :=
    Z.eq_trans (Z.eq_symm (online_softmax_asymmetric_drift_identity p q N1 N2 Z1 Z2)) h0
  cases Z.mul_eq_zero_imp hProd0 with
  | inl hqp0 =>
    apply hAlphaNe1
    exact Z.eq_trans (Z.eq_symm (Z.sub_add_cancel q p))
      (Z.eq_trans (Z.eq_add hqp0 (Z.eq_refl p)) (Z.zero_add p))
  | inr hm0 =>
    apply hMeanNe
    exact Z.eq_trans (Z.eq_symm (Z.sub_add_cancel (Z.mul N1 Z2) (Z.mul N2 Z1)))
      (Z.eq_trans (Z.eq_add hm0 (Z.eq_refl _)) (Z.zero_add _))

/-- Phase-Perturbation Tile-1 Weight-Share Amplification Law:
    When `0 < p < q` (`0 < alpha = p / q < 1`) and `Z_1, Z_2 > 0`, asymmetric rescaling shrinks
    the effective denominator `q Z_1 + p Z_2 < q (Z_1 + Z_2)`, strictly inflating tile-1's
    attention weight share (`q (Z_1 + Z_2) > q Z_1 + p Z_2`, ratio `32/21 > 1` on canonical witness)! -/
theorem online_softmax_phase_amplification_denominator_shrink
    {p q Z1 Z2 : Z} (hpq : Z.lt p q) (hZ2 : Z.lt Z.zero Z2) :
    Z.lt (Z.add (Z.mul q Z1) (Z.mul p Z2)) (Z.mul q (Z.add Z1 Z2)) := by
  have hSubPos : Z.lt Z.zero (Z.sub q p) := by
    change 0 + (q.n + p.p) < (q.p + p.n) + 0
    rw [Nat.zero_add, Nat.add_zero, Nat.add_comm q.n p.p]
    exact hpq
  have hDiffPos : Z.lt Z.zero (Z.mul (Z.sub q p) Z2) := Z.mul_pos hSubPos hZ2
  have hDiffEq : Z.eq (Z.mul (Z.sub q p) Z2) (Z.sub (Z.mul q Z2) (Z.mul p Z2)) :=
    Z.sub_mul q p Z2
  have hLtMul : Z.lt (Z.mul p Z2) (Z.mul q Z2) := by
    have hp2 : Z.lt Z.zero (Z.sub (Z.mul q Z2) (Z.mul p Z2)) := Z.lt_of_eq_right hDiffPos hDiffEq
    change 0 + ((Z.mul q Z2).n + (Z.mul p Z2).p) < ((Z.mul q Z2).p + (Z.mul p Z2).n) + 0 at hp2
    rw [Nat.zero_add, Nat.add_zero, Nat.add_comm (Z.mul q Z2).n (Z.mul p Z2).p] at hp2
    exact hp2
  exact Z.lt_of_lt_of_le
    (Z.lt_add_of_le_of_lt (Z.le_refl (Z.mul q Z1)) hLtMul)
    (Z.le_of_eq (Z.eq_symm (Z.mul_add q Z1 Z2)))

/-- Arbitrary-Length Softmax Backward Jacobian & Logit-Gradient Zero-Sum Conservation Law:
    For any list of `(w_i, dP_i)` pairs, let `Z = sum w_i` and `W_dP = sum (w_i * dP_i)`.
    In cleared form `Z * dS_i = w_i * (Z * dP_i - W_dP)` (where `D = W_dP / Z = <dO, O>`),
    the sum of cleared logit gradients `sum_i (w_i * (Z * dP_i - W_dP)) == 0` IDENTICALLY! -/
def sumWeightsZ : List (Z × Z) → Z
  | [] => Z.zero
  | wp :: wps => Z.add wp.1 (sumWeightsZ wps)

def sumWeightedGradZ : List (Z × Z) → Z
  | [] => Z.zero
  | wp :: wps => Z.add (Z.mul wp.1 wp.2) (sumWeightedGradZ wps)

def sumClearedLogitGradZ (zTot wdPTot : Z) : List (Z × Z) → Z
  | [] => Z.zero
  | wp :: wps =>
    Z.add (Z.mul wp.1 (Z.sub (Z.mul zTot wp.2) wdPTot))
          (sumClearedLogitGradZ zTot wdPTot wps)

theorem sumClearedLogitGradZ_linear_law (zTot wdPTot : Z) :
    ∀ (wps : List (Z × Z)),
      Z.eq (sumClearedLogitGradZ zTot wdPTot wps)
           (Z.sub (Z.mul zTot (sumWeightedGradZ wps))
                  (Z.mul (sumWeightsZ wps) wdPTot))
  | [] => by
    unfold sumClearedLogitGradZ sumWeightedGradZ sumWeightsZ
    exact Z.eq_symm (Z.eq_trans (Z.eq_sub (Z.mul_zero zTot) (Z.zero_mul wdPTot))
                                (Z.sub_self Z.zero))
  | wp :: wps => by
    unfold sumClearedLogitGradZ sumWeightedGradZ sumWeightsZ
    have hHead : Z.eq (Z.mul wp.1 (Z.sub (Z.mul zTot wp.2) wdPTot))
                      (Z.sub (Z.mul zTot (Z.mul wp.1 wp.2)) (Z.mul wp.1 wdPTot)) := by
      have m1 : Z.eq (Z.mul wp.1 (Z.mul zTot wp.2)) (Z.mul zTot (Z.mul wp.1 wp.2)) :=
        Z.eq_trans (Z.eq_symm (Z.mul_assoc wp.1 zTot wp.2))
          (Z.eq_trans (Z.eq_mul_right wp.2 (Z.mul_comm wp.1 zTot))
            (Z.mul_assoc zTot wp.1 wp.2))
      exact Z.eq_trans (Z.mul_sub wp.1 (Z.mul zTot wp.2) wdPTot)
        (Z.eq_sub m1 (Z.eq_refl _))
    have ih := sumClearedLogitGradZ_linear_law zTot wdPTot wps
    let A1 := Z.mul zTot (Z.mul wp.1 wp.2)
    let B1 := Z.mul wp.1 wdPTot
    let A2 := Z.mul zTot (sumWeightedGradZ wps)
    let B2 := Z.mul (sumWeightsZ wps) wdPTot
    have hSubSwap : Z.eq (Z.add (Z.sub A1 B1) (Z.sub A2 B2))
                         (Z.sub (Z.add A1 A2) (Z.add B1 B2)) :=
      Z.add4_swap A1 (Z.neg B1) A2 (Z.neg B2)
    exact Z.eq_trans (Z.eq_add hHead ih)
      (Z.eq_trans hSubSwap
        (Z.eq_sub (Z.eq_symm (Z.mul_add zTot (Z.mul wp.1 wp.2) (sumWeightedGradZ wps)))
                  (Z.eq_symm (Z.add_mul wp.1 (sumWeightsZ wps) wdPTot))))

/-- Exact Logit-Gradient Zero-Sum Conservation (`sum_i dS_i == 0` for ANY sequence length `n`!). -/
theorem online_softmax_arbitrary_len_grad_zero_sum (wps : List (Z × Z)) :
    Z.eq (sumClearedLogitGradZ (sumWeightsZ wps) (sumWeightedGradZ wps) wps) Z.zero := by
  let Ztot := sumWeightsZ wps
  let Wtot := sumWeightedGradZ wps
  exact Z.eq_trans (sumClearedLogitGradZ_linear_law Ztot Wtot wps) (Z.sub_self (Z.mul Ztot Wtot))

/-- Canonical Flash Online-Softmax & Jacobian Witness (`w1 = [2, 3], v1 = [5/2, -1]`,
    `w2 = [5, 6], v2 = [3, 4/3]`, `alpha = 1/2`, `dO = 7/4`):
    - `O_full = 25 / 16` (`Z_1 = 5, N_1 = 2; Z_2 = 11, N_2 = 23`),
    - asymmetric rescaling output `O_buggy = (2 + 23/2) / (5 + 11/2) = 27 / 21 = 9 / 7`,
    - exact drift `O_buggy - O_full = 9/7 - 25/16 = -31 / 112 != 0`,
    - exact tile-1 phase-amplification ratio `(Z_1 + Z_2) / (Z_1 + alpha Z_2) = 32 / 21 > 1`,
    - exact backward Jacobian `D = dO * O_full = (7/4) * (25/16) = 175 / 64`. -/
def canonicalTile1 : SoftmaxTile := ⟨4, Z.ofNat 2⟩
def canonicalTile2 : SoftmaxTile := ⟨10, Z.ofNat 23⟩

theorem online_softmax_canonical_witness_minus_31_112_and_D_175_64 :
    Q.eq (tileOutputQ (tileMerge canonicalTile1 canonicalTile2)) ⟨Z.ofNat 25, 15⟩ ∧
    Q.eq (tileOutputQ (tileMerge (tileScalePos 0 canonicalTile1) (tileScalePos 0 canonicalTile2)))
         ⟨Z.ofNat 25, 15⟩ ∧
    Q.eq (Q.sub ⟨Z.ofNat 27, 20⟩ ⟨Z.ofNat 25, 15⟩) ⟨Z.negOfNat 31, 111⟩ ∧
    Q.lt Q.one ⟨Z.ofNat 32, 20⟩ ∧
    Q.eq (Q.mul ⟨Z.ofNat 7, 3⟩ (tileOutputQ (tileMerge canonicalTile1 canonicalTile2)))
         ⟨Z.ofNat 175, 63⟩ := by
  exact ⟨Q.eq_of_eqBool rfl, Q.eq_of_eqBool rfl, Q.eq_of_eqBool rfl,
         Q.lt_of_ltBool rfl, Q.eq_of_eqBool rfl⟩

/-- End-to-End Master Braided MLA x RoPE x Flash Online-Softmax Interference & Decoupling Theorem:
    Unites (1) exact MLA latent absorption (`217/20`),
    (2) exact RoPE non-commutativity obstruction on anisotropic projections (`32/25 > 0`),
    (3) exact Decoupled-RoPE zero phase-absorption leakage & exact linear key-bias split,
    (4) exact asymmetric online-softmax drift (`-31/112`) vs Jacobian `D = 175/64` & `sum dS = 0`,
    (5) common-chart commutative semigroup laws on nonempty tiles (`Z > 0`), and
    (6) independent-gauge chart transition plus commutative monoid with `empty` identity and
        normalization guard (`summaryOutputQ empty = none`) over exact rationals `Q`. -/
theorem master_braided_mla_rope_flash_theorem :
    Q.eq (dotListQ canonicalMlaQ (scaleListQ canonicalMlaLatent canonicalMlaWuk)) ⟨Z.ofNat 217, 19⟩ ∧
    Q.eq ⟨mat2FrobSq (mat2Sub (mat2Mul (rotaryBlock (Z.ofNat 3) (Z.ofNat 4)) ⟨Z.ofNat 2, Z.zero, Z.zero, Z.one⟩)
                              (mat2Mul ⟨Z.ofNat 2, Z.zero, Z.zero, Z.one⟩ (rotaryBlock (Z.ofNat 3) (Z.ofNat 4)))), 24⟩
         ⟨Z.ofNat 32, 24⟩ ∧
    Q.eq (Q.sub ⟨Z.ofNat 27, 20⟩ (tileOutputQ (tileMerge canonicalTile1 canonicalTile2)))
         ⟨Z.negOfNat 31, 111⟩ ∧
    Q.eq (Q.mul ⟨Z.ofNat 7, 3⟩ (tileOutputQ (tileMerge canonicalTile1 canonicalTile2)))
         ⟨Z.ofNat 175, 63⟩ ∧
    (∀ (wps : List (Z × Z)),
      Z.eq (sumClearedLogitGradZ (sumWeightsZ wps) (sumWeightedGradZ wps) wps) Z.zero) ∧
    (∀ (T1 T2 T3 : SoftmaxTile),
      Q.eq (tileOutputQ (tileMerge T1 T2)) (tileOutputQ (tileMerge T2 T1)) ∧
      Q.eq (tileOutputQ (tileMerge (tileMerge T1 T2) T3))
           (tileOutputQ (tileMerge T1 (tileMerge T2 T3)))) ∧
    (summaryOutputQ SoftmaxSummary.empty = Option.none ∧
      (∀ (s : SoftmaxSummary),
        summaryMerge SoftmaxSummary.empty s = s ∧ summaryMerge s SoftmaxSummary.empty = s) ∧
      (∀ (g1 g2 : Nat) (R1 R2 : SoftmaxTile),
        Q.eq (tileOutputQ (gaugedMerge ⟨g1, tileScalePos g1 R1⟩ ⟨g2, tileScalePos g2 R2⟩).tile)
             (tileOutputQ (tileMerge R1 R2))) ∧
      (∀ (s1 s2 s3 : SoftmaxSummary),
        summaryOutputEq (summaryMerge s1 s2) (summaryMerge s2 s1) ∧
        summaryOutputEq (summaryMerge (summaryMerge s1 s2) s3)
                        (summaryMerge s1 (summaryMerge s2 s3)))) := by
  refine ⟨Q.eq_of_eqBool rfl, Q.eq_of_eqBool rfl, Q.eq_of_eqBool rfl, Q.eq_of_eqBool rfl,
          online_softmax_arbitrary_len_grad_zero_sum, ?_, ?_⟩
  · intro T1 T2 T3
    exact ⟨online_softmax_semigroup_comm T1 T2, online_softmax_semigroup_assoc T1 T2 T3⟩
  · refine ⟨online_softmax_summary_empty_guard, ?_, online_softmax_gauged_independent_chart_merge, ?_⟩
    · intro s
      exact ⟨online_softmax_summary_monoid_left_id s, online_softmax_summary_monoid_right_id s⟩
    · intro s1 s2 s3
      exact ⟨online_softmax_summary_monoid_comm s1 s2, online_softmax_summary_monoid_assoc s1 s2 s3⟩

end BraidedMlaRopeFlash
