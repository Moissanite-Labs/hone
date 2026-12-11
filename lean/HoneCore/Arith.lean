/-
  HoneCore.Arith
  Self-contained, axiom-free constructive Nat & Int ring/order primitives for
  Pure-Init Lean 4.36.0. Every theorem in this file depends on literally [] axioms
  (zero propext, zero Classical.choice, zero Quot.sound).
-/

namespace HoneCore.Arith

/-! ## Constructive Nat Helpers (zero axioms) -/

theorem nat_mul_assoc_af (a b c : Nat) : (a * b) * c = a * (b * c) := by
  induction c with
  | zero => rfl
  | succ c ih => rw [Nat.mul_succ, Nat.mul_succ, Nat.mul_add, ih]

theorem nat_add_mul_af (a b c : Nat) : (a + b) * c = a * c + b * c := by
  rw [Nat.mul_comm (a + b) c, Nat.mul_add c a b, Nat.mul_comm c a, Nat.mul_comm c b]

theorem nat_add_sub_cancel_af (a b : Nat) : a + b - b = a := by
  induction b with
  | zero => rfl
  | succ b ih => rw [Nat.add_succ, Nat.succ_sub_succ_eq_sub, ih]

theorem nat_add_mid_swap (k b l : Nat) : k + (b + l) = b + (k + l) := by
  rw [← Nat.add_assoc k b l, Nat.add_comm k b, Nat.add_assoc b k l]

theorem nat_add_four_swap (a k b l : Nat) : (a + k) + (b + l) = (a + b) + (k + l) := by
  rw [Nat.add_assoc a k (b + l), nat_add_mid_swap k b l, ← Nat.add_assoc a b (k + l)]

theorem nat_add_sub_of_le_af {a b : Nat} (h : a ≤ b) : a + (b - a) = b := by
  induction a generalizing b with
  | zero =>
      rw [Nat.zero_add]
      rfl
  | succ a ih =>
      cases b with
      | zero => exact False.elim (Nat.not_lt_zero a h)
      | succ b =>
          rw [Nat.succ_sub_succ_eq_sub, Nat.succ_add]
          exact congrArg Nat.succ (ih (Nat.le_of_succ_le_succ h))

theorem nat_sub_add_cancel_af {a b : Nat} (h : b ≤ a) : (a - b) + b = a := by
  rw [Nat.add_comm, nat_add_sub_of_le_af h]

theorem nat_lt_or_ge_af (a b : Nat) : a < b ∨ b ≤ a := by
  induction a generalizing b with
  | zero =>
      cases b with
      | zero => exact Or.inr (Nat.le_refl 0)
      | succ b => exact Or.inl (Nat.zero_lt_succ b)
  | succ a ih =>
      cases b with
      | zero => exact Or.inr (Nat.zero_le (a + 1))
      | succ b =>
          cases ih b with
          | inl h => exact Or.inl (Nat.succ_lt_succ h)
          | inr h => exact Or.inr (Nat.succ_le_succ h)

theorem nat_add_right_cancel_af {a b k : Nat} (h : a + k = b + k) : a = b := by
  induction k with
  | zero => exact h
  | succ k ih =>
      rw [Nat.add_succ, Nat.add_succ] at h
      exact ih (Nat.succ.inj h)

theorem nat_mul_le_mul_left_af (k : Nat) {a b : Nat} (h : a ≤ b) : k * a ≤ k * b := by
  induction k with
  | zero =>
      rw [Nat.zero_mul, Nat.zero_mul]
      exact Nat.le_refl 0
  | succ k ih =>
      rw [Nat.succ_mul, Nat.succ_mul]
      exact Nat.le_trans (Nat.add_le_add_right ih a) (Nat.add_le_add_left h (k * b))

theorem nat_mul_le_mul_right_af (k : Nat) {a b : Nat} (h : a ≤ b) : a * k ≤ b * k := by
  rw [Nat.mul_comm a k, Nat.mul_comm b k]
  exact nat_mul_le_mul_left_af k h

theorem nat_mul_lt_mul_right_af {p q d : Nat} (hpq : p < q) (hd : 0 < d) : p * d < q * d := by
  cases d with
  | zero => exact False.elim (Nat.lt_irrefl 0 hd)
  | succ k =>
      have h1 : p * k ≤ q * k := nat_mul_le_mul_right_af k (Nat.le_of_lt hpq)
      rw [Nat.mul_succ, Nat.mul_succ]
      exact Nat.lt_of_le_of_lt (Nat.add_le_add_right h1 p) (Nat.add_lt_add_left hpq (q * k))

theorem nat_lt_of_mul_lt_mul_left_af {q a b : Nat} (h : q * a < q * b) : a < b := by
  cases nat_lt_or_ge_af a b with
  | inl hlt => exact hlt
  | inr hge =>
      have hle : q * b ≤ q * a := nat_mul_le_mul_left_af q hge
      exact False.elim (Nat.lt_irrefl (q * a) (Nat.lt_of_lt_of_le h hle))

theorem nat_add_le_add_af {a b c d : Nat} (h1 : a ≤ b) (h2 : c ≤ d) : a + c ≤ b + d :=
  Nat.le_trans (Nat.add_le_add_right h1 c) (Nat.add_le_add_left h2 b)

theorem nat_pow_zero_af (n : Nat) : n ^ 0 = 1 := rfl
theorem nat_pow_succ_af (n k : Nat) : n ^ (k + 1) = n ^ k * n := rfl
theorem nat_two_mul_af (n : Nat) : 2 * n = n + n := by
  rw [Nat.succ_mul, Nat.one_mul]

theorem nat_sub_le_af (a b : Nat) : a - b ≤ a := by
  induction b generalizing a with
  | zero => exact Nat.le_refl a
  | succ b ih =>
      cases a with
      | zero => rw [Nat.zero_sub]; exact Nat.le_refl 0
      | succ a =>
          rw [Nat.succ_sub_succ_eq_sub]
          exact Nat.le_trans (ih a) (Nat.le_succ a)

theorem nat_le_of_add_le_add_left_af {k a b : Nat} (h : k + a ≤ k + b) : a ≤ b := by
  induction k with
  | zero =>
      rw [Nat.zero_add, Nat.zero_add] at h
      exact h
  | succ k ih =>
      rw [Nat.succ_add, Nat.succ_add] at h
      exact ih (Nat.le_of_succ_le_succ h)

/-! ## Constructive Int Ring & Order via Difference Representation D p n := Int.subNatNat p n -/

def D (p n : Nat) : Int := Int.subNatNat p n

theorem d_pos (p : Nat) : D p 0 = Int.ofNat p := by
  unfold D Int.subNatNat
  rw [Nat.zero_sub]
  rfl

theorem d_succ_succ (p n : Nat) : D (p + 1) (n + 1) = D p n := by
  unfold D Int.subNatNat
  rw [Nat.succ_sub_succ_eq_sub]
  cases h : n - p with
  | zero => rw [Nat.succ_sub_succ_eq_sub]
  | succ _ => rfl

theorem d_add_add (p n k : Nat) : D (p + k) (n + k) = D p n := by
  induction k with
  | zero => rfl
  | succ k ih => rw [Nat.add_succ p k, Nat.add_succ n k, d_succ_succ, ih]

theorem d_pos_shift (k n : Nat) : D (n + k) n = Int.ofNat k := by
  rw [Nat.add_comm n k]
  have h := d_add_add k 0 n
  rw [Nat.zero_add] at h
  rw [h, d_pos]

theorem d_neg_ofNat (n : Nat) : D 0 (n + 1) = Int.negSucc n := rfl

theorem d_neg_shift (p k : Nat) : D p (p + (k + 1)) = Int.negSucc k := by
  have h := d_add_add 0 (k + 1) p
  rw [Nat.zero_add, Nat.add_comm (k + 1) p] at h
  rw [h]
  rfl

theorem d_self_zero (p : Nat) : D p p = 0 := by
  have h := d_pos_shift 0 p
  rw [Nat.add_zero] at h
  exact h

theorem d_decomp (p n : Nat) :
    (∃ k : Nat, p = n + k ∧ D p n = Int.ofNat k) ∨
    (∃ k : Nat, n = p + (k + 1) ∧ D p n = Int.negSucc k) := by
  cases nat_lt_or_ge_af p n with
  | inl hlt =>
      have hsub : p + (n - p) = n := nat_add_sub_of_le_af (Nat.le_of_lt hlt)
      cases hnp : n - p with
      | zero =>
          rw [hnp, Nat.add_zero] at hsub
          rw [hsub] at hlt
          exact False.elim (Nat.lt_irrefl n hlt)
      | succ k =>
          rw [hnp] at hsub
          refine Or.inr ⟨k, hsub.symm, ?_⟩
          rw [← hsub]
          exact d_neg_shift p k
  | inr hle =>
      have hsub : n + (p - n) = p := nat_add_sub_of_le_af hle
      have hdk : D p n = Int.ofNat (p - n) := by
        have h := d_pos_shift (p - n) n
        rw [hsub] at h
        exact h
      exact Or.inl ⟨p - n, hsub.symm, hdk⟩

theorem d_eq_of_cross {a b c d : Nat} (h : a + d = c + b) : D a b = D c d := by
  have h1 : D (a + d) (b + d) = D a b := d_add_add a b d
  have h2 : D (c + b) (d + b) = D c d := d_add_add c d b
  rw [← h1, h, Nat.add_comm b d, h2]

theorem d_add_ofNat (a b : Nat) : Int.ofNat a + Int.ofNat b = D (a + b) 0 := by
  rw [d_pos]
  rfl

theorem pos_add_neg_d (a b : Nat) : Int.ofNat a + Int.negSucc b = D a (b + 1) := rfl
theorem neg_add_pos_d (a b : Nat) : Int.negSucc a + Int.ofNat b = D b (a + 1) := rfl

theorem neg_add_neg_d (a b : Nat) : Int.negSucc a + Int.negSucc b = D 0 ((a + 1) + (b + 1)) := by
  have h1 : (a + 1) + (b + 1) = (a + b + 1) + 1 := by
    rw [Nat.add_assoc a 1 (b + 1), Nat.add_comm 1 (b + 1), ← Nat.add_assoc a (b + 1) 1,
        ← Nat.add_assoc a b 1]
  rw [h1, d_neg_ofNat]
  rfl

theorem d_add (a b c d : Nat) : D a b + D c d = D (a + c) (b + d) := by
  cases d_decomp a b with
  | inl h1 =>
      rcases h1 with ⟨k, hk, hdk⟩
      cases d_decomp c d with
      | inl h2 =>
          rcases h2 with ⟨l, hl, hdl⟩
          rw [hdk, hdl, d_add_ofNat]
          apply d_eq_of_cross
          rw [hk, hl, Nat.add_zero, nat_add_four_swap b k d l, Nat.add_comm (k + l) (b + d)]
      | inr h2 =>
          rcases h2 with ⟨l, hl, hdl⟩
          rw [hdk, hdl, pos_add_neg_d]
          apply d_eq_of_cross
          rw [hk, hl, ← Nat.add_assoc k b (c + (l + 1)), Nat.add_comm k b,
              ← Nat.add_assoc (b + k) c (l + 1)]
  | inr h1 =>
      rcases h1 with ⟨k, hk, hdk⟩
      cases d_decomp c d with
      | inl h2 =>
          rcases h2 with ⟨l, hl, hdl⟩
          rw [hdk, hdl, neg_add_pos_d]
          apply d_eq_of_cross
          rw [hk, hl, Nat.add_comm l (a + (k + 1) + d), Nat.add_assoc (a + (k + 1)) d l,
              Nat.add_assoc a (k + 1) (d + l), Nat.add_comm (k + 1) (d + l),
              ← Nat.add_assoc a (d + l) (k + 1)]
      | inr h2 =>
          rcases h2 with ⟨l, hl, hdl⟩
          rw [hdk, hdl, neg_add_neg_d]
          apply d_eq_of_cross
          rw [hk, hl, Nat.zero_add, nat_add_four_swap a (k + 1) c (l + 1)]

theorem d_neg (a b : Nat) : -(D a b) = D b a := by
  cases d_decomp a b with
  | inl h =>
      rcases h with ⟨k, hk, hdk⟩
      rw [hdk]
      cases k with
      | zero =>
          rw [Nat.add_zero] at hk
          rw [hk, d_self_zero]
          rfl
      | succ k =>
          rw [hk, d_neg_shift b k]
          rfl
  | inr h =>
      rcases h with ⟨k, hk, hdk⟩
      rw [hdk, hk, d_pos_shift (k + 1) a]
      rfl

theorem pos_mul_pos_d (a b : Nat) : Int.ofNat a * Int.ofNat b = D (a * b) 0 := by
  rw [d_pos]
  rfl

theorem pos_mul_neg_d (a b : Nat) : Int.ofNat a * Int.negSucc b = D 0 (a * (b + 1)) := by
  cases a with
  | zero =>
      rw [Nat.zero_mul, d_pos]
      change Int.negOfNat (0 * (b + 1)) = Int.ofNat 0
      rw [Nat.zero_mul]
      rfl
  | succ a =>
      have hmul : (a + 1) * (b + 1) = (a * (b + 1) + b) + 1 := by
        rw [nat_add_mul_af a 1 (b + 1), Nat.one_mul, ← Nat.add_assoc]
      rw [hmul, d_neg_ofNat]
      change Int.negOfNat ((a + 1) * (b + 1)) = Int.negSucc (a * (b + 1) + b)
      rw [hmul]
      rfl

theorem neg_mul_pos_d (a b : Nat) : Int.negSucc a * Int.ofNat b = D 0 ((a + 1) * b) := by
  cases b with
  | zero =>
      rw [Nat.mul_zero, d_pos]
      rfl
  | succ b =>
      have hmul : (a + 1) * (b + 1) = ((a + 1) * b + a) + 1 := by
        rw [Nat.mul_succ, ← Nat.add_assoc]
      rw [hmul, d_neg_ofNat]
      change Int.negOfNat ((a + 1) * (b + 1)) = Int.negSucc ((a + 1) * b + a)
      rw [hmul]
      rfl

theorem neg_mul_neg_d (a b : Nat) : Int.negSucc a * Int.negSucc b = D ((a + 1) * (b + 1)) 0 := by
  rw [d_pos]
  rfl

theorem d_mul (a b c d : Nat) : D a b * D c d = D (a * c + b * d) (a * d + b * c) := by
  cases d_decomp a b with
  | inl h1 =>
      rcases h1 with ⟨k, hk, hdk⟩
      cases d_decomp c d with
      | inl h2 =>
          rcases h2 with ⟨l, hl, hdl⟩
          rw [hdk, hdl, pos_mul_pos_d]
          apply d_eq_of_cross
          rw [hk, hl, Nat.add_zero, nat_add_mul_af b k (d + l), Nat.mul_add b d l,
              Nat.mul_add k d l, nat_add_mul_af b k d]
          have hL : k * l + (b * d + k * d + (b * d + b * l)) =
                    (b * d + b * d) + (b * l + (k * d + k * l)) := by
            rw [Nat.add_comm (k * l),
                Nat.add_assoc (b * d + k * d) (b * d + b * l) (k * l),
                Nat.add_assoc (b * d) (k * d) ((b * d + b * l) + k * l),
                Nat.add_assoc (b * d) (b * l) (k * l),
                nat_add_mid_swap (k * d) (b * d) (b * l + k * l),
                ← Nat.add_assoc (b * d) (b * d) (k * d + (b * l + k * l)),
                nat_add_mid_swap (k * d) (b * l) (k * l)]
          have hR : (b * d + b * l + (k * d + k * l)) + b * d =
                    (b * d + b * d) + (b * l + (k * d + k * l)) := by
            rw [Nat.add_comm (b * d + b * l + (k * d + k * l)) (b * d),
                ← Nat.add_assoc (b * d) (b * d + b * l) (k * d + k * l),
                ← Nat.add_assoc (b * d) (b * d) (b * l),
                Nat.add_assoc (b * d + b * d) (b * l) (k * d + k * l)]
          rw [hL, hR]
      | inr h2 =>
          rcases h2 with ⟨l, hl, hdl⟩
          rw [hdk, hdl, pos_mul_neg_d]
          apply d_eq_of_cross
          rw [hk, hl, Nat.zero_add, nat_add_mul_af b k (c + (l + 1)), Nat.mul_add b c (l + 1),
              Nat.mul_add k c (l + 1), nat_add_mul_af b k c]
          rw [Nat.add_comm (b * c + b * (l + 1) + (k * c + k * (l + 1))) (b * c),
              ← Nat.add_assoc (b * c) (b * c + b * (l + 1)) (k * c + k * (l + 1)),
              ← Nat.add_assoc (b * c + (b * c + b * (l + 1))) (k * c) (k * (l + 1)),
              Nat.add_comm (b * c + (b * c + b * (l + 1))) (k * c),
              ← Nat.add_assoc (k * c) (b * c) (b * c + b * (l + 1)),
              Nat.add_comm (k * c) (b * c)]
  | inr h1 =>
      rcases h1 with ⟨k, hk, hdk⟩
      cases d_decomp c d with
      | inl h2 =>
          rcases h2 with ⟨l, hl, hdl⟩
          rw [hdk, hdl, neg_mul_pos_d]
          apply d_eq_of_cross
          rw [hk, hl, Nat.zero_add, Nat.mul_add a d l, nat_add_mul_af a (k + 1) (d + l),
              Nat.mul_add a d l, Nat.mul_add (k + 1) d l, nat_add_mul_af a (k + 1) d]
          rw [Nat.add_comm (a * d) (a * d + a * l + ((k + 1) * d + (k + 1) * l)),
              Nat.add_assoc (a * d + a * l) ((k + 1) * d + (k + 1) * l) (a * d),
              Nat.add_comm ((k + 1) * d + (k + 1) * l) (a * d),
              ← Nat.add_assoc (a * d) ((k + 1) * d) ((k + 1) * l),
              ← Nat.add_assoc (a * d + a * l) (a * d + (k + 1) * d) ((k + 1) * l)]
      | inr h2 =>
          rcases h2 with ⟨l, hl, hdl⟩
          rw [hdk, hdl, neg_mul_neg_d]
          apply d_eq_of_cross
          rw [hk, hl, Nat.add_zero, Nat.mul_add a c (l + 1), nat_add_mul_af a (k + 1) (c + (l + 1)),
              Nat.mul_add a c (l + 1), Nat.mul_add (k + 1) c (l + 1), nat_add_mul_af a (k + 1) c]
          have hL : (k + 1) * (l + 1) + (a * c + a * (l + 1) + (a * c + (k + 1) * c)) =
                    (a * c + a * c) + ((k + 1) * c + (a * (l + 1) + (k + 1) * (l + 1))) := by
            rw [Nat.add_comm ((k + 1) * (l + 1)),
                Nat.add_assoc (a * c + a * (l + 1)) (a * c + (k + 1) * c) ((k + 1) * (l + 1)),
                Nat.add_assoc (a * c) (a * (l + 1)) ((a * c + (k + 1) * c) + (k + 1) * (l + 1)),
                Nat.add_assoc (a * c) ((k + 1) * c) ((k + 1) * (l + 1)),
                nat_add_mid_swap (a * (l + 1)) (a * c) ((k + 1) * c + (k + 1) * (l + 1)),
                ← Nat.add_assoc (a * c) (a * c) (a * (l + 1) + ((k + 1) * c + (k + 1) * (l + 1))),
                nat_add_mid_swap (a * (l + 1)) ((k + 1) * c) ((k + 1) * (l + 1))]
          have hR : a * c + (a * c + a * (l + 1) + ((k + 1) * c + (k + 1) * (l + 1))) =
                    (a * c + a * c) + ((k + 1) * c + (a * (l + 1) + (k + 1) * (l + 1))) := by
            rw [← Nat.add_assoc (a * c) (a * c + a * (l + 1)) ((k + 1) * c + (k + 1) * (l + 1)),
                ← Nat.add_assoc (a * c) (a * c) (a * (l + 1)),
                Nat.add_assoc (a * c + a * c) (a * (l + 1)) ((k + 1) * c + (k + 1) * (l + 1)),
                nat_add_mid_swap (a * (l + 1)) ((k + 1) * c) ((k + 1) * (l + 1))]
          rw [hL, hR]
          exact (Nat.add_zero _).symm

theorem int_eq_D (x : Int) : ∃ p n : Nat, x = D p n := by
  cases x with
  | ofNat p => exact ⟨p, 0, (d_pos p).symm⟩
  | negSucc n => exact ⟨0, n + 1, rfl⟩

/-! ## Zero-Axiom Int Ring Laws -/

theorem zadd_comm (x y : Int) : x + y = y + x := by
  rcases int_eq_D x with ⟨a, b, rfl⟩
  rcases int_eq_D y with ⟨c, d, rfl⟩
  rw [d_add, d_add, Nat.add_comm a c, Nat.add_comm b d]

theorem zadd_assoc (x y z : Int) : (x + y) + z = x + (y + z) := by
  rcases int_eq_D x with ⟨a, b, rfl⟩
  rcases int_eq_D y with ⟨c, d, rfl⟩
  rcases int_eq_D z with ⟨e, f, rfl⟩
  rw [d_add, d_add, d_add, d_add, Nat.add_assoc a c e, Nat.add_assoc b d f]

theorem zzero_add (x : Int) : 0 + x = x := by
  rcases int_eq_D x with ⟨a, b, rfl⟩
  have hz : (0 : Int) = D 0 0 := rfl
  rw [hz, d_add, Nat.zero_add, Nat.zero_add]

theorem zadd_zero (x : Int) : x + 0 = x := by
  rw [zadd_comm, zzero_add]

theorem zadd_neg_self (x : Int) : x + (-x) = 0 := by
  rcases int_eq_D x with ⟨a, b, rfl⟩
  rw [d_neg, d_add, Nat.add_comm b a, d_self_zero]

theorem zneg_add_self (x : Int) : (-x) + x = 0 := by
  rw [zadd_comm, zadd_neg_self]

theorem zsub_eq_add_neg (x y : Int) : x - y = x + (-y) := rfl
theorem zsub_self (x : Int) : x - x = 0 := zadd_neg_self x
theorem zsub_zero (x : Int) : x - 0 = x := zadd_zero x

theorem zneg_neg (x : Int) : -(-x) = x := by
  rcases int_eq_D x with ⟨a, b, rfl⟩
  rw [d_neg, d_neg]

theorem zneg_add (x y : Int) : -(x + y) = (-x) + (-y) := by
  rcases int_eq_D x with ⟨a, b, rfl⟩
  rcases int_eq_D y with ⟨c, d, rfl⟩
  rw [d_add, d_neg, d_neg, d_neg, d_add]

theorem zadd_four_swap (a b c d : Int) : (a + b) + (c + d) = (a + c) + (b + d) := by
  rw [zadd_assoc a b (c + d), ← zadd_assoc b c d, zadd_comm b c,
      zadd_assoc c b d, ← zadd_assoc a c (b + d)]

theorem zadd_outer4 (a b c d : Int) : (a + b) + (c + d) = ((a + d) + b) + c := by
  rw [zadd_comm c d, zadd_four_swap a b d c, zadd_assoc (a + d) b c]

theorem zadd_outer_pair (a b c d : Int) : (a + b) + (c + d) = (a + d) + (b + c) := by
  rw [zadd_comm c d, zadd_four_swap a b d c]

theorem zadd_sum6 (a1 b1 c1 a2 b2 c2 : Int) :
    (a1 + b1 + c1) + (a2 + b2 + c2) = (a1 + a2) + (b1 + b2) + (c1 + c2) := by
  calc (a1 + b1 + c1) + (a2 + b2 + c2)
      = ((a1 + b1) + (a2 + b2)) + (c1 + c2) := zadd_four_swap (a1 + b1) c1 (a2 + b2) c2
    _ = ((a1 + a2) + (b1 + b2)) + (c1 + c2) := congrArg (· + (c1 + c2)) (zadd_four_swap a1 b1 a2 b2)

theorem zmul_comm (x y : Int) : x * y = y * x := by
  rcases int_eq_D x with ⟨a, b, rfl⟩
  rcases int_eq_D y with ⟨c, d, rfl⟩
  rw [d_mul, d_mul, Nat.mul_comm a c, Nat.mul_comm b d,
      Nat.mul_comm a d, Nat.mul_comm b c, Nat.add_comm (d * a) (c * b)]

theorem zmul_zero (x : Int) : x * 0 = 0 := by
  rcases int_eq_D x with ⟨a, b, rfl⟩
  have hz : (0 : Int) = D 0 0 := rfl
  rw [hz, d_mul, Nat.mul_zero, Nat.mul_zero, Nat.add_zero]

theorem zzero_mul (x : Int) : 0 * x = 0 := by
  rw [zmul_comm, zmul_zero]

theorem zmul_one (x : Int) : x * 1 = x := by
  rcases int_eq_D x with ⟨a, b, rfl⟩
  have h1 : (1 : Int) = D 1 0 := rfl
  rw [h1, d_mul, Nat.mul_one, Nat.mul_zero, Nat.mul_zero, Nat.mul_one,
      Nat.add_zero, Nat.zero_add]

theorem zone_mul (x : Int) : 1 * x = x := by
  rw [zmul_comm, zmul_one]

theorem zmul_neg (x y : Int) : x * (-y) = -(x * y) := by
  rcases int_eq_D x with ⟨a, b, rfl⟩
  rcases int_eq_D y with ⟨c, d, rfl⟩
  rw [d_neg, d_mul, d_mul, d_neg, Nat.add_comm (a * d) (b * c), Nat.add_comm (a * c) (b * d)]

theorem zneg_mul (x y : Int) : (-x) * y = -(x * y) := by
  rw [zmul_comm, zmul_neg, zmul_comm]

theorem zmul_add (x y z : Int) : x * (y + z) = x * y + x * z := by
  rcases int_eq_D x with ⟨a, b, rfl⟩
  rcases int_eq_D y with ⟨c, d, rfl⟩
  rcases int_eq_D z with ⟨e, f, rfl⟩
  rw [d_add, d_mul, d_mul, d_mul, d_add,
      Nat.mul_add a c e, Nat.mul_add b d f, Nat.mul_add a d f, Nat.mul_add b c e,
      nat_add_four_swap (a * c) (a * e) (b * d) (b * f),
      nat_add_four_swap (a * d) (a * f) (b * c) (b * e)]

theorem zadd_mul (x y z : Int) : (x + y) * z = x * z + y * z := by
  rw [zmul_comm, zmul_add, zmul_comm z x, zmul_comm z y]

theorem zmul_sub (x y z : Int) : x * (y - z) = x * y - x * z := by
  rw [zsub_eq_add_neg, zmul_add, zmul_neg, ← zsub_eq_add_neg]

theorem zsub_mul (x y z : Int) : (x - y) * z = x * z - y * z := by
  rw [zsub_eq_add_neg, zadd_mul, zneg_mul, ← zsub_eq_add_neg]

theorem zmul_assoc (x y z : Int) : (x * y) * z = x * (y * z) := by
  rcases int_eq_D x with ⟨a, b, rfl⟩
  rcases int_eq_D y with ⟨c, d, rfl⟩
  rcases int_eq_D z with ⟨e, f, rfl⟩
  rw [d_mul, d_mul, d_mul, d_mul,
      nat_add_mul_af (a * c) (b * d) e, nat_add_mul_af (a * d) (b * c) f,
      nat_add_mul_af (a * c) (b * d) f, nat_add_mul_af (a * d) (b * c) e,
      Nat.mul_add a (c * e) (d * f), Nat.mul_add b (c * f) (d * e),
      Nat.mul_add a (c * f) (d * e), Nat.mul_add b (c * e) (d * f),
      nat_mul_assoc_af a c e, nat_mul_assoc_af b d e, nat_mul_assoc_af a d f, nat_mul_assoc_af b c f,
      nat_mul_assoc_af a c f, nat_mul_assoc_af b d f, nat_mul_assoc_af a d e, nat_mul_assoc_af b c e,
      nat_add_four_swap (a * (c * e)) (b * (d * e)) (a * (d * f)) (b * (c * f)),
      Nat.add_comm (b * (d * e)) (b * (c * f)),
      nat_add_four_swap (a * (c * f)) (b * (d * f)) (a * (d * e)) (b * (c * e)),
      Nat.add_comm (b * (d * f)) (b * (c * e))]

theorem zmul_swap_pair (a b c d : Int) : (a * b) * (c * d) = (a * c) * (b * d) := by
  rw [zmul_assoc a b (c * d), ← zmul_assoc b c d, zmul_comm b c,
      zmul_assoc c b d, ← zmul_assoc a c (b * d)]

theorem ztwo_mul (x : Int) : 2 * x = x + x := by
  have h2 : (2 : Int) = 1 + 1 := rfl
  rw [h2, zadd_mul, zone_mul]

/-! ## Zero-Axiom Int Order Laws -/

theorem znonneg_elim : ∀ {z : Int}, Int.NonNeg z → ∃ k : Nat, z = Int.ofNat k
  | _, Int.NonNeg.mk k => ⟨k, rfl⟩

theorem znonneg_intro {z : Int} {k : Nat} (h : z = Int.ofNat k) : Int.NonNeg z := by
  rw [h]
  exact Int.NonNeg.mk k

theorem zle_elim {x y : Int} (h : x ≤ y) : ∃ k : Nat, y - x = Int.ofNat k :=
  znonneg_elim h

theorem zle_intro {x y : Int} {k : Nat} (h : y - x = Int.ofNat k) : x ≤ y :=
  znonneg_intro h

theorem zlt_elim {x y : Int} (h : x < y) : ∃ k : Nat, y - (x + 1) = Int.ofNat k :=
  znonneg_elim h

theorem zlt_intro {x y : Int} {k : Nat} (h : y - (x + 1) = Int.ofNat k) : x < y :=
  znonneg_intro h

theorem znonneg_ofNat (n : Nat) : (0 : Int) ≤ Int.ofNat n :=
  zle_intro (zsub_zero (Int.ofNat n))

theorem zle_of_nonneg_diff {x y : Int} (h : (0 : Int) ≤ y - x) : x ≤ y := by
  rcases zle_elim h with ⟨k, hk⟩
  rw [zsub_zero] at hk
  exact zle_intro hk

theorem znonneg_diff_of_le {x y : Int} (h : x ≤ y) : (0 : Int) ≤ y - x := by
  rcases zle_elim h with ⟨k, hk⟩
  exact zle_intro (by rw [zsub_zero, hk])

theorem znonneg_add {x y : Int} (hx : (0 : Int) ≤ x) (hy : (0 : Int) ≤ y) : (0 : Int) ≤ x + y := by
  rcases zle_elim hx with ⟨a, ha⟩
  rcases zle_elim hy with ⟨b, hb⟩
  rw [zsub_zero] at ha hb
  have hsum : x + y = Int.ofNat (a + b) := by
    rw [ha, hb]
    rfl
  rw [hsum]
  exact znonneg_ofNat (a + b)

theorem znonneg_mul {x y : Int} (hx : (0 : Int) ≤ x) (hy : (0 : Int) ≤ y) : (0 : Int) ≤ x * y := by
  rcases zle_elim hx with ⟨a, ha⟩
  rcases zle_elim hy with ⟨b, hb⟩
  rw [zsub_zero] at ha hb
  have hprod : x * y = Int.ofNat (a * b) := by
    rw [ha, hb]
    rfl
  rw [hprod]
  exact znonneg_ofNat (a * b)

theorem zpos_of_lt_zero {x : Int} (hx : (0 : Int) < x) : ∃ k : Nat, x = Int.ofNat (k + 1) := by
  rcases zlt_elim hx with ⟨k, hk⟩
  have h01 : (0 : Int) + 1 = 1 := zzero_add 1
  rw [h01] at hk
  have hx_eq : x = (x - 1) + 1 := by
    rw [zsub_eq_add_neg, zadd_assoc, zneg_add_self, zadd_zero]
  refine ⟨k, ?_⟩
  rw [hx_eq, hk]
  rfl

theorem zpos_mul {x y : Int} (hx : (0 : Int) < x) (hy : (0 : Int) < y) : (0 : Int) < x * y := by
  rcases zpos_of_lt_zero hx with ⟨a, ha⟩
  rcases zpos_of_lt_zero hy with ⟨b, hb⟩
  have hprod : x * y = Int.ofNat ((a + 1) * (b + 1)) := by
    rw [ha, hb]
    rfl
  have hsucc : (a + 1) * (b + 1) = (a * b + a + b) + 1 := by
    rw [Nat.mul_succ, nat_add_mul_af a 1 b, Nat.one_mul, ← Nat.add_assoc,
        Nat.add_assoc (a * b) b a, Nat.add_comm b a, ← Nat.add_assoc (a * b) a b]
  apply zlt_intro (k := a * b + a + b)
  have h01 : (0 : Int) + 1 = 1 := zzero_add 1
  rw [h01, hprod, hsucc]
  have hsplit : Int.ofNat ((a * b + a + b) + 1) = Int.ofNat (a * b + a + b) + 1 := rfl
  rw [hsplit, zsub_eq_add_neg, zadd_assoc, zadd_neg_self, zadd_zero]

theorem zle_of_lt {x y : Int} (h : x < y) : x ≤ y := by
  rcases zlt_elim h with ⟨k, hk⟩
  apply zle_intro (k := k + 1)
  have hd : y - x = (y - (x + 1)) + 1 := by
    rw [zsub_eq_add_neg, zsub_eq_add_neg, zneg_add, ← zadd_assoc y (-x) (-1),
        zadd_assoc (y + -x) (-1) 1, zneg_add_self, zadd_zero]
  rw [hd, hk]
  rfl

theorem zlt_of_lt_of_le {x y z : Int} (h1 : x < y) (h2 : y ≤ z) : x < z := by
  rcases zlt_elim h1 with ⟨a, ha⟩
  rcases zle_elim h2 with ⟨b, hb⟩
  apply zlt_intro (k := a + b)
  have hd : z - (x + 1) = (y - (x + 1)) + (z - y) := by
    rw [zsub_eq_add_neg, zsub_eq_add_neg, zsub_eq_add_neg,
        zadd_comm y (-(x + 1)), zadd_assoc (-(x + 1)) y (z + -y),
        zadd_comm z (-y), ← zadd_assoc y (-y) z, zadd_neg_self, zzero_add,
        zadd_comm (-(x + 1)) z]
  rw [hd, ha, hb]
  rfl

theorem zle_refl (x : Int) : x ≤ x := by
  apply zle_of_nonneg_diff
  rw [zsub_self]
  exact znonneg_ofNat 0

theorem zle_trans {x y z : Int} (h1 : x ≤ y) (h2 : y ≤ z) : x ≤ z := by
  apply zle_of_nonneg_diff
  have hd : z - x = (y - x) + (z - y) := by
    rw [zsub_eq_add_neg, zsub_eq_add_neg, zsub_eq_add_neg,
        zadd_comm y (-x), zadd_assoc (-x) y (z + -y),
        zadd_comm z (-y), ← zadd_assoc y (-y) z, zadd_neg_self, zzero_add, zadd_comm (-x) z]
  rw [hd]
  exact znonneg_add (znonneg_diff_of_le h1) (znonneg_diff_of_le h2)

theorem zle_add_both {a b c d : Int} (h1 : a ≤ b) (h2 : c ≤ d) : a + c ≤ b + d := by
  apply zle_of_nonneg_diff
  have hd : (b + d) - (a + c) = (b - a) + (d - c) := by
    rw [zsub_eq_add_neg, zsub_eq_add_neg, zsub_eq_add_neg, zneg_add,
        zadd_four_swap b d (-a) (-c)]
  rw [hd]
  exact znonneg_add (znonneg_diff_of_le h1) (znonneg_diff_of_le h2)

theorem zle_add_right {a b : Int} (h : a ≤ b) (c : Int) : a + c ≤ b + c :=
  zle_add_both h (zle_refl c)

theorem zle_add_left {a b : Int} (h : a ≤ b) (c : Int) : c + a ≤ c + b :=
  zle_add_both (zle_refl c) h

theorem zle_of_add_le_add_left {c a b : Int} (h : c + a ≤ c + b) : a ≤ b := by
  have h' := zle_add_left h (-c)
  rw [← zadd_assoc (-c) c a, ← zadd_assoc (-c) c b, zneg_add_self, zzero_add, zzero_add] at h'
  exact h'

theorem zneg_le_neg {a b : Int} (h : a ≤ b) : -b ≤ -a := by
  apply zle_of_nonneg_diff
  have hd : (-a) - (-b) = b - a := by
    rw [zsub_eq_add_neg, zneg_neg, zadd_comm (-a) b, ← zsub_eq_add_neg]
  rw [hd]
  exact znonneg_diff_of_le h

theorem zle_of_neg_le_neg {a b : Int} (h : -b ≤ -a) : a ≤ b := by
  have h' := zneg_le_neg h
  rw [zneg_neg, zneg_neg] at h'
  exact h'

theorem zle_mul_nonneg_left {a b c : Int} (hc : (0 : Int) ≤ c) (h : a ≤ b) : c * a ≤ c * b := by
  apply zle_of_nonneg_diff
  rw [← zmul_sub]
  exact znonneg_mul hc (znonneg_diff_of_le h)

theorem znonneg_of_two_mul_nonneg {x : Int} (h : (0 : Int) ≤ 2 * x) : (0 : Int) ≤ x := by
  cases x with
  | ofNat n => exact znonneg_ofNat n
  | negSucc n =>
      have hmul : (2 : Int) * Int.negSucc n = Int.negSucc (2 * n + 1) := by
        have hp := pos_mul_neg_d 2 n
        have h2 : 2 * (n + 1) = (2 * n + 1) + 1 := by
          rw [Nat.mul_succ, Nat.add_assoc (2 * n) 1 1]
        rw [h2, d_neg_ofNat] at hp
        exact hp
      rcases zle_elim h with ⟨k, hk⟩
      rw [zsub_zero, hmul] at hk
      cases hk

theorem zle_of_two_mul_le {a b : Int} (h : 2 * a ≤ 2 * b) : a ≤ b := by
  apply zle_of_nonneg_diff
  apply znonneg_of_two_mul_nonneg
  rw [zmul_sub]
  exact znonneg_diff_of_le h

theorem zsq_nonneg (x : Int) : (0 : Int) ≤ x * x := by
  cases x with
  | ofNat n => exact znonneg_ofNat (n * n)
  | negSucc n =>
      rw [neg_mul_neg_d, d_pos]
      exact znonneg_ofNat ((n + 1) * (n + 1))

theorem znonneg_of_pos_mul_nonneg {d x : Int} (hd : (0 : Int) < d) (h : (0 : Int) ≤ d * x) :
    (0 : Int) ≤ x := by
  rcases zpos_of_lt_zero hd with ⟨a, ha⟩
  cases x with
  | ofNat n => exact znonneg_ofNat n
  | negSucc n =>
      have hmul : d * Int.negSucc n = Int.negSucc (a * (n + 1) + n) := by
        rw [ha]
        have hp := pos_mul_neg_d (a + 1) n
        have hsucc : (a + 1) * (n + 1) = (a * (n + 1) + n) + 1 := by
          rw [nat_add_mul_af a 1 (n + 1), Nat.one_mul, ← Nat.add_assoc]
        rw [hsucc, d_neg_ofNat] at hp
        exact hp
      rcases zle_elim h with ⟨k, hk⟩
      rw [zsub_zero, hmul] at hk
      cases hk

theorem nat_le_of_mul_le_mul_right_pos_af {c a b : Nat} (hc : 0 < c) (h : a * c ≤ b * c) :
    a ≤ b := by
  cases nat_lt_or_ge_af b a with
  | inl hlt =>
      have hstrict : b * c < a * c := nat_mul_lt_mul_right_af hlt hc
      exact False.elim (Nat.lt_irrefl (b * c) (Nat.lt_of_lt_of_le hstrict h))
  | inr hle => exact hle

end HoneCore.Arith
