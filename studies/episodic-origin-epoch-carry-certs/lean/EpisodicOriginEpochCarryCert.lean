/-
  EpisodicOriginEpochCarryCert
  Pure-Init Lean 4.36.0 certificates for three exact episodic-memory cures:
  uniform Morozov/Cayley gain bounds against the origin singularity,
  Walsh-Hadamard isometry with epoch-stamped rejection, and geometric
  Schur-Cohn carry stability against chunk truncation. The first section
  is a self-contained axiom-free Nat/Int arithmetic library; every theorem
  in this file depends on literally [] axioms.
-/

namespace Episodic.Arith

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

end Episodic.Arith

namespace EpisodicCerts

open Episodic.Arith

/-! ## Square expansions and the two-term pair identity -/

theorem sq_add_expand (a b : Int) :
    (a + b) * (a + b) = ((a * a + a * b) + b * a) + b * b := by
  rw [zadd_mul, zmul_add, zmul_add, ← zadd_assoc (a * a + a * b) (b * a) (b * b)]

theorem zsub_sub_eq (x y z : Int) : x - (y - z) = (x - y) + z := by
  rw [zsub_eq_add_neg x (y - z), zsub_eq_add_neg y z, zneg_add, zneg_neg,
    ← zadd_assoc x (-y) z, zsub_eq_add_neg x y]

theorem sq_sub_expand (a b : Int) :
    (a - b) * (a - b) = ((a * a - a * b) - b * a) + b * b := by
  rw [zsub_mul, zmul_sub, zmul_sub, zsub_sub_eq]

theorem pair_cancel (x y : Int) : (x + y) + (x - y) = x + x := by
  rw [zsub_eq_add_neg x y, zadd_four_swap x y x (-y), zadd_neg_self y, zadd_zero]

theorem sum4_rearrange (w x y z : Int) :
    ((w + x) + y) + z = (w + z) + (x + y) := by
  rw [zadd_assoc (w + x) y z, zadd_outer_pair w x y z]

theorem pair_sq (a b : Int) :
    (a + b) * (a + b) + (a - b) * (a - b)
      = (a * a + b * b) + (a * a + b * b) := by
  have h1 : ((a * a + a * b) + b * a) + b * b
      = (a * a + b * b) + (a * b + b * a) :=
    sum4_rearrange (a * a) (a * b) (b * a) (b * b)
  have h2 : ((a * a - a * b) - b * a) + b * b
      = (a * a + b * b) - (a * b + b * a) := by
    have e1 : ((a * a - a * b) - b * a) + b * b
        = (a * a + b * b) + ((-(a * b)) + (-(b * a))) := by
      rw [zsub_eq_add_neg (a * a) (a * b), zsub_eq_add_neg (a * a + -(a * b)) (b * a),
        sum4_rearrange (a * a) (-(a * b)) (-(b * a)) (b * b)]
    rw [e1, zsub_eq_add_neg (a * a + b * b) (a * b + b * a), zneg_add]
  rw [sq_add_expand, sq_sub_expand, h1, h2, pair_cancel]

/-! ## AM-GM consequences: Cayley output bound -/

theorem amgm_two (a b : Int) : a * b + b * a ≤ a * a + b * b := by
  have h : (0 : Int) ≤ ((a * a - a * b) - b * a) + b * b := by
    have hs := zsq_nonneg (a - b)
    rw [sq_sub_expand] at hs
    exact hs
  have h2 : ((a * a - a * b) - b * a) + b * b
      = (a * a + b * b) - (a * b + b * a) := by
    have e1 : ((a * a - a * b) - b * a) + b * b
        = (a * a + b * b) + ((-(a * b)) + (-(b * a))) := by
      rw [zsub_eq_add_neg (a * a) (a * b), zsub_eq_add_neg (a * a + -(a * b)) (b * a),
        sum4_rearrange (a * a) (-(a * b)) (-(b * a)) (b * b)]
    rw [e1, zsub_eq_add_neg (a * a + b * b) (a * b + b * a), zneg_add]
  rw [h2] at h
  exact zle_of_nonneg_diff h

theorem cayley_bound (r t : Int) : r * t + r * t ≤ r * r + t * t := by
  have h := amgm_two t r
  rw [zmul_comm t r, zadd_comm (t * t) (r * r)] at h
  exact h

/-! ## Origin singularity: naive gain witness and Morozov bound -/

theorem naive_gain_ge_500 (r : Nat) (h : r ≤ 1) : 500 * (r + 1) ≤ 1000 := by
  have h1 : r + 1 ≤ 2 := nat_add_le_add_af h Nat.le.refl
  have h2 : 500 * (r + 1) ≤ 500 * 2 := nat_mul_le_mul_left_af 500 h1
  exact h2

theorem morozov_gain_sq_le (q t : Nat) : t * t ≤ q + t * t := by
  induction q with
  | zero =>
      rw [Nat.zero_add]
      exact Nat.le.refl
  | succ q ih =>
      have e : q + 1 + t * t = (q + t * t) + 1 := by
        rw [Nat.add_assoc q 1 (t * t), Nat.add_comm 1 (t * t),
          Nat.add_assoc q (t * t) 1]
      rw [e]
      exact Nat.le.step ih

/-! ## Walsh-Hadamard isometry via pair grouping -/

theorem four_pair_swap (p q u v : Int) :
    ((p + q) + (p + q)) + ((u + v) + (u + v))
      = ((p + u) + (p + u)) + ((q + v) + (q + v)) := by
  rw [zadd_four_swap (p + q) (p + q) (u + v) (u + v),
    zadd_four_swap p q u v, zadd_four_swap (p + u) (q + v) (p + u) (q + v)]

@[reducible] def sq2 (a b : Int) : Int := a * a + b * b

theorem fwht2_iso (x1 x2 : Int) :
    (x1 + x2) * (x1 + x2) + (x1 - x2) * (x1 - x2)
      = (x1 * x1 + x2 * x2) + (x1 * x1 + x2 * x2) :=
  pair_sq x1 x2

theorem fwht4_iso (x1 x2 x3 x4 : Int) :
    ((x1 + x2) + (x3 + x4)) * ((x1 + x2) + (x3 + x4)) + ((x1 + x2) - (x3 + x4)) * ((x1 + x2) - (x3 + x4)) + (((x1 - x2) + (x3 - x4)) * ((x1 - x2) + (x3 - x4)) + ((x1 - x2) - (x3 - x4)) * ((x1 - x2) - (x3 - x4)))
      = ((((x1 * x1 + x2 * x2) + (x3 * x3 + x4 * x4)) + ((x1 * x1 + x2 * x2) + (x3 * x3 + x4 * x4))) + (((x1 * x1 + x2 * x2) + (x3 * x3 + x4 * x4)) + ((x1 * x1 + x2 * x2) + (x3 * x3 + x4 * x4)))) := by
  rw [pair_sq (x1 + x2) (x3 + x4), pair_sq (x1 - x2) (x3 - x4),
    four_pair_swap, pair_sq x1 x2, pair_sq x3 x4, four_pair_swap]

theorem fwht8_iso (x1 x2 x3 x4 x5 x6 x7 x8 : Int) :
    (((((x1 + x2) + (x3 + x4)) + ((x5 + x6) + (x7 + x8))) * (((x1 + x2) + (x3 + x4)) + ((x5 + x6) + (x7 + x8))) + (((x1 + x2) + (x3 + x4)) - ((x5 + x6) + (x7 + x8))) * (((x1 + x2) + (x3 + x4)) - ((x5 + x6) + (x7 + x8)))) + ((((x1 + x2) - (x3 + x4)) + ((x5 + x6) - (x7 + x8))) * (((x1 + x2) - (x3 + x4)) + ((x5 + x6) - (x7 + x8))) + (((x1 + x2) - (x3 + x4)) - ((x5 + x6) - (x7 + x8))) * (((x1 + x2) - (x3 + x4)) - ((x5 + x6) - (x7 + x8))))) + (((((x1 - x2) + (x3 - x4)) + ((x5 - x6) + (x7 - x8))) * (((x1 - x2) + (x3 - x4)) + ((x5 - x6) + (x7 - x8))) + (((x1 - x2) + (x3 - x4)) - ((x5 - x6) + (x7 - x8))) * (((x1 - x2) + (x3 - x4)) - ((x5 - x6) + (x7 - x8)))) + ((((x1 - x2) - (x3 - x4)) + ((x5 - x6) - (x7 - x8))) * (((x1 - x2) - (x3 - x4)) + ((x5 - x6) - (x7 - x8))) + (((x1 - x2) - (x3 - x4)) - ((x5 - x6) - (x7 - x8))) * (((x1 - x2) - (x3 - x4)) - ((x5 - x6) - (x7 - x8)))))
      = (((((sq2 x1 x2 + sq2 x3 x4) + (sq2 x1 x2 + sq2 x3 x4)) + ((sq2 x5 x6 + sq2 x7 x8) + (sq2 x5 x6 + sq2 x7 x8))) + (((sq2 x1 x2 + sq2 x3 x4) + (sq2 x1 x2 + sq2 x3 x4)) + ((sq2 x5 x6 + sq2 x7 x8) + (sq2 x5 x6 + sq2 x7 x8)))) + ((((sq2 x1 x2 + sq2 x3 x4) + (sq2 x1 x2 + sq2 x3 x4)) + ((sq2 x5 x6 + sq2 x7 x8) + (sq2 x5 x6 + sq2 x7 x8))) + (((sq2 x1 x2 + sq2 x3 x4) + (sq2 x1 x2 + sq2 x3 x4)) + ((sq2 x5 x6 + sq2 x7 x8) + (sq2 x5 x6 + sq2 x7 x8))))) := by
  rw [pair_sq, pair_sq, pair_sq, pair_sq,
    four_pair_swap (((x1 + x2) + (x3 + x4)) * ((x1 + x2) + (x3 + x4))) (((x5 + x6) + (x7 + x8)) * ((x5 + x6) + (x7 + x8))) (((x1 + x2) - (x3 + x4)) * ((x1 + x2) - (x3 + x4))) (((x5 + x6) - (x7 + x8)) * ((x5 + x6) - (x7 + x8))),
    four_pair_swap (((x1 - x2) + (x3 - x4)) * ((x1 - x2) + (x3 - x4))) (((x5 - x6) + (x7 - x8)) * ((x5 - x6) + (x7 - x8))) (((x1 - x2) - (x3 - x4)) * ((x1 - x2) - (x3 - x4))) (((x5 - x6) - (x7 - x8)) * ((x5 - x6) - (x7 - x8))),
    zadd_four_swap ((((x1 + x2) + (x3 + x4)) * ((x1 + x2) + (x3 + x4))) + (((x1 + x2) - (x3 + x4)) * ((x1 + x2) - (x3 + x4)))) ((((x1 + x2) + (x3 + x4)) * ((x1 + x2) + (x3 + x4))) + (((x1 + x2) - (x3 + x4)) * ((x1 + x2) - (x3 + x4)))) ((((x5 + x6) + (x7 + x8)) * ((x5 + x6) + (x7 + x8))) + (((x5 + x6) - (x7 + x8)) * ((x5 + x6) - (x7 + x8)))) ((((x5 + x6) + (x7 + x8)) * ((x5 + x6) + (x7 + x8))) + (((x5 + x6) - (x7 + x8)) * ((x5 + x6) - (x7 + x8)))),
    zadd_four_swap ((((x1 - x2) + (x3 - x4)) * ((x1 - x2) + (x3 - x4))) + (((x1 - x2) - (x3 - x4)) * ((x1 - x2) - (x3 - x4)))) ((((x1 - x2) + (x3 - x4)) * ((x1 - x2) + (x3 - x4))) + (((x1 - x2) - (x3 - x4)) * ((x1 - x2) - (x3 - x4)))) ((((x5 - x6) + (x7 - x8)) * ((x5 - x6) + (x7 - x8))) + (((x5 - x6) - (x7 - x8)) * ((x5 - x6) - (x7 - x8)))) ((((x5 - x6) + (x7 - x8)) * ((x5 - x6) + (x7 - x8))) + (((x5 - x6) - (x7 - x8)) * ((x5 - x6) - (x7 - x8)))),
    four_pair_swap ((((x1 + x2) + (x3 + x4)) * ((x1 + x2) + (x3 + x4))) + (((x1 + x2) - (x3 + x4)) * ((x1 + x2) - (x3 + x4)))) ((((x5 + x6) + (x7 + x8)) * ((x5 + x6) + (x7 + x8))) + (((x5 + x6) - (x7 + x8)) * ((x5 + x6) - (x7 + x8)))) ((((x1 - x2) + (x3 - x4)) * ((x1 - x2) + (x3 - x4))) + (((x1 - x2) - (x3 - x4)) * ((x1 - x2) - (x3 - x4)))) ((((x5 - x6) + (x7 - x8)) * ((x5 - x6) + (x7 - x8))) + (((x5 - x6) - (x7 - x8)) * ((x5 - x6) - (x7 - x8)))),
    fwht4_iso x1 x2 x3 x4, fwht4_iso x5 x6 x7 x8,
    four_pair_swap (((x1 * x1 + x2 * x2) + (x3 * x3 + x4 * x4)) + ((x1 * x1 + x2 * x2) + (x3 * x3 + x4 * x4))) (((x1 * x1 + x2 * x2) + (x3 * x3 + x4 * x4)) + ((x1 * x1 + x2 * x2) + (x3 * x3 + x4 * x4))) (((x5 * x5 + x6 * x6) + (x7 * x7 + x8 * x8)) + ((x5 * x5 + x6 * x6) + (x7 * x7 + x8 * x8))) (((x5 * x5 + x6 * x6) + (x7 * x7 + x8 * x8)) + ((x5 * x5 + x6 * x6) + (x7 * x7 + x8 * x8)))]

theorem fwht2_orth : (1 : Int) * 1 + 1 * (-1) = 0 := rfl

theorem fwht4_orth : (1 : Int) * 1 + 1 * 1 + 1 * (-1) + (-1) * 1 = 0 := rfl

theorem noniso_witness : (2 : Int) * 2 ≠ 8 := by decide

/-! ## Epoch-stamped doorbell -/

def doorbell (ew er : Nat) : Bool := ew == er

theorem doorbell_sound (ew er : Nat) : doorbell ew er = true → ew = er := by
  induction ew generalizing er with
  | zero =>
      intro h
      cases er with
      | zero => rfl
      | succ er =>
          have h2 : ((0 : Nat) == Nat.succ er) = true := h
          cases h2
  | succ ew ih =>
      intro h
      cases er with
      | zero =>
          have h2 : ((Nat.succ ew == 0) = true) := h
          cases h2
      | succ er =>
          have h2 : (ew == er) = true := h
          have he : ew = er := ih er h2
          rw [he]

theorem doorbell_complete (ew er : Nat) : ew ≠ er → doorbell ew er = false := by
  intro hne
  cases hb : doorbell ew er with
  | false => rfl
  | true => exact False.elim (hne (doorbell_sound ew er hb))

/-! ## Schur-Cohn carry: geometric sum, exact carry, stability bound -/

def ipow (a : Int) : Nat → Int
  | 0 => 1
  | n + 1 => ipow a n * a

theorem ipow_succ (a : Int) (n : Nat) : ipow a (n + 1) = ipow a n * a := rfl

theorem ipow_zero (a : Int) : ipow a 0 = 1 := rfl

def gsum (lam : Int) : Nat → Int
  | 0 => 0
  | n + 1 => gsum lam n + ipow lam n

def hseq (lam u : Int) : Nat → Int
  | 0 => 0
  | n + 1 => lam * (hseq lam u n) + u

theorem gsum_succ (lam : Int) (n : Nat) :
    gsum lam (n + 1) = gsum lam n + ipow lam n := rfl

theorem hseq_succ (lam u : Int) (n : Nat) :
    hseq lam u (n + 1) = lam * (hseq lam u n) + u := rfl

theorem gsum_succ' (lam : Int) (n : Nat) :
    lam * (gsum lam n) + 1 = gsum lam (n + 1) := by
  induction n with
  | zero =>
      show lam * 0 + 1 = 0 + ipow lam 0
      rw [zmul_zero, show ipow lam 0 = 1 from rfl]
  | succ n ih =>
      rw [gsum_succ lam n, zmul_add, zadd_assoc (lam * gsum lam n) (lam * ipow lam n) 1,
        zadd_comm (lam * ipow lam n) 1, ← zadd_assoc (lam * gsum lam n) 1 (lam * ipow lam n),
        zmul_comm lam (ipow lam n), ih, gsum_succ lam (n + 1), ipow_succ]

theorem zsub_sub_eq2 (x y : Int) : (1 - x) + (x - y) = 1 - y := by
  rw [zsub_eq_add_neg 1 x, zsub_eq_add_neg x y, zsub_eq_add_neg 1 y,
    zadd_assoc 1 (-x) (x + -y), ← zadd_assoc (-x) x (-y), zneg_add_self, zzero_add]

theorem geom_identity (lam : Int) (n : Nat) :
    (1 - lam) * (gsum lam n) = 1 - ipow lam n := by
  induction n with
  | zero =>
      show (1 - lam) * 0 = 1 - 1
      rw [zmul_zero]
      exact (zsub_self 1).symm
  | succ n ih =>
      have e1 : (1 - lam) * ipow lam n = ipow lam n - ipow lam (n + 1) := by
        rw [zsub_mul, zone_mul, ipow_succ, zmul_comm lam (ipow lam n)]
      rw [gsum_succ, zmul_add, ih, e1, zsub_sub_eq2]

theorem pow_nonneg (lam : Int) (h : 0 ≤ lam) (n : Nat) : 0 ≤ ipow lam n := by
  induction n with
  | zero =>
      show (0 : Int) ≤ 1
      exact znonneg_ofNat 1
  | succ n ih =>
      rw [ipow_succ]
      exact znonneg_mul ih h

theorem geom_bound (lam : Int) (n : Nat) (h : 0 ≤ lam) :
    (1 - lam) * (gsum lam n) ≤ 1 := by
  have e : (1 : Int) - (1 - ipow lam n) = ipow lam n := by
    rw [zsub_eq_add_neg 1 (1 - ipow lam n), zsub_eq_add_neg 1 (ipow lam n), zneg_add,
      zneg_neg, ← zadd_assoc 1 (-1) (ipow lam n), zadd_neg_self, zzero_add]
  rw [geom_identity]
  apply zle_of_nonneg_diff
  rw [e]
  exact pow_nonneg lam h n

theorem hseq_eq (lam u : Int) (n : Nat) : hseq lam u n = u * (gsum lam n) := by
  induction n with
  | zero =>
      show (0 : Int) = u * 0
      rw [zmul_zero]
  | succ n ih =>
      have e1 : lam * (u * gsum lam n) = u * (lam * gsum lam n) := by
        rw [← zmul_assoc lam u (gsum lam n), zmul_comm lam u,
          zmul_assoc u lam (gsum lam n)]
      have e2 : u * (lam * gsum lam n) + u = u * (lam * gsum lam n + 1) := by
        rw [zmul_add, zmul_one]
      rw [hseq_succ, ih, e1, e2, gsum_succ']

theorem carry_stable (lam u : Int) (n : Nat) (hlam : 0 ≤ lam) (hu : 0 ≤ u) :
    (1 - lam) * (hseq lam u n) ≤ u := by
  have e : (1 - lam) * (u * gsum lam n) = u * ((1 - lam) * gsum lam n) := by
    rw [← zmul_assoc (1 - lam) u (gsum lam n), zmul_comm (1 - lam) u,
      zmul_assoc u (1 - lam) (gsum lam n)]
  rw [hseq_eq, e]
  have hle := zle_mul_nonneg_left hu (geom_bound lam n hlam)
  rw [zmul_one] at hle
  exact hle

/-! ## Rational cleared-denominator carry stability (arbitrary lambda = p / q) -/

def hseq_rat (p q u : Int) : Nat → Int
  | 0 => 0
  | n + 1 => p * hseq_rat p q u n + u * ipow q n

theorem hseq_rat_succ (p q u : Int) (n : Nat) :
    hseq_rat p q u (n + 1) = p * hseq_rat p q u n + u * ipow q n := rfl

theorem zsub_cancel_mid (a b c : Int) : (a - b) + (c - a) = c - b := by
  rw [zsub_eq_add_neg a b, zsub_eq_add_neg c a, zsub_eq_add_neg c b,
      zadd_comm (a + -b) (c + -a), zadd_assoc c (-a) (a + -b),
      ← zadd_assoc (-a) a (-b), zneg_add_self, zzero_add]

theorem hseq_rat_geom (p q u : Int) (n : Nat) :
    (q - p) * hseq_rat p q u n = u * (ipow q n - ipow p n) := by
  induction n with
  | zero =>
      show (q - p) * 0 = u * (1 - 1)
      rw [zmul_zero, zsub_self, zmul_zero]
  | succ n ih =>
      rw [hseq_rat_succ, zmul_add]
      have e1 : (q - p) * (p * hseq_rat p q u n) = p * ((q - p) * hseq_rat p q u n) := by
        rw [← zmul_assoc (q - p) p (hseq_rat p q u n), zmul_comm (q - p) p,
            zmul_assoc p (q - p) (hseq_rat p q u n)]
      have e2 : p * (u * (ipow q n - ipow p n)) = u * (ipow q n * p - ipow p (n + 1)) := by
        rw [← zmul_assoc p u (ipow q n - ipow p n), zmul_comm p u,
            zmul_assoc u p (ipow q n - ipow p n), zmul_sub,
            zmul_comm p (ipow q n), zmul_comm p (ipow p n), ipow_succ]
      have e3 : (q - p) * (u * ipow q n) = u * (ipow q (n + 1) - ipow q n * p) := by
        rw [← zmul_assoc (q - p) u (ipow q n), zmul_comm (q - p) u,
            zmul_assoc u (q - p) (ipow q n), zsub_mul,
            zmul_comm q (ipow q n), zmul_comm p (ipow q n), ipow_succ]
      rw [e1, ih, e2, e3, ← zmul_add, zsub_cancel_mid]

theorem carry_stable_rat (p q u : Int) (n : Nat) (hp : 0 ≤ p) (hu : 0 ≤ u) :
    (q - p) * hseq_rat p q u n ≤ u * ipow q n := by
  rw [hseq_rat_geom]
  have hsub : ipow q n - ipow p n ≤ ipow q n := by
    apply zle_of_nonneg_diff
    have hd : ipow q n - (ipow q n - ipow p n) = ipow p n := by
      rw [zsub_sub_eq, zsub_self, zzero_add]
    rw [hd]
    exact pow_nonneg p hp n
  exact zle_mul_nonneg_left hu hsub

theorem carry_stable_half (n : Nat) : hseq_rat 1 2 1 n ≤ ipow 2 n := by
  have h := carry_stable_rat 1 2 1 n (znonneg_ofNat 1) (znonneg_ofNat 1)
  have h21 : (2 : Int) - 1 = 1 := rfl
  rw [h21, zone_mul, zone_mul] at h
  exact h

/-! ## Rational continuous credit vs chunk truncation at horizons 32, 64, 128 -/

def contCreditNum (p : Int) (hh : Nat) (u0 : Int) : Int := u0 * ipow p hh

def contCreditDen (q : Int) (hh : Nat) : Int := ipow q hh

def truncCreditNum (p : Int) (hh l : Nat) (u0 : Int) : Int :=
  if l ≤ hh then 0 else u0 * ipow p hh

theorem pow_pos (a : Int) (ha : 0 < a) (n : Nat) : (0 : Int) < ipow a n := by
  induction n with
  | zero =>
      show (0 : Int) < 1
      exact zlt_intro rfl
  | succ n ih =>
      rw [ipow_succ]
      exact zpos_mul ih ha

theorem contCredit_pos (p q u0 : Int) (hh : Nat)
    (hp : 0 < p) (hq : 0 < q) (hu : 0 < u0) :
    0 < contCreditNum p hh u0 ∧ 0 < contCreditDen q hh :=
  ⟨zpos_mul hu (pow_pos p hp hh), pow_pos q hq hh⟩

theorem zne_zero_of_pos {x : Int} (hx : (0 : Int) < x) : x ≠ 0 := by
  intro h0
  rw [h0] at hx
  rcases zlt_elim hx with ⟨k, hk⟩
  have hnn := znonneg_ofNat k
  rw [← hk] at hnn
  exact (by decide : ¬ ((0 : Int) ≤ 0 - (0 + 1))) hnn

theorem trunc_witness (p q u0 : Int) (hh l : Nat) (hge : l ≤ hh)
    (hp : 0 < p) (hq : 0 < q) (hu : 0 < u0) :
    contCreditNum p hh u0 ≠ 0 ∧ 0 < contCreditDen q hh ∧ truncCreditNum p hh l u0 = 0 := by
  have hpos := contCredit_pos p q u0 hh hp hq hu
  refine ⟨zne_zero_of_pos hpos.1, hpos.2, ?_⟩
  unfold truncCreditNum
  cases hdec : Nat.decLe l hh with
  | isTrue _ => rfl
  | isFalse hf => exact False.elim (hf hge)

theorem trunc_witness_horizons :
    (contCreditNum 1 32 1 ≠ 0 ∧ 0 < contCreditDen 2 32 ∧ truncCreditNum 1 32 20 1 = 0) ∧
    (contCreditNum 1 64 1 ≠ 0 ∧ 0 < contCreditDen 2 64 ∧ truncCreditNum 1 64 20 1 = 0) ∧
    (contCreditNum 1 128 1 ≠ 0 ∧ 0 < contCreditDen 2 128 ∧ truncCreditNum 1 128 20 1 = 0) :=
  ⟨trunc_witness 1 2 1 32 20 (by decide) (zlt_intro rfl) (zlt_intro (k := 1) rfl) (zlt_intro rfl),
   trunc_witness 1 2 1 64 20 (by decide) (zlt_intro rfl) (zlt_intro (k := 1) rfl) (zlt_intro rfl),
   trunc_witness 1 2 1 128 20 (by decide) (zlt_intro rfl) (zlt_intro (k := 1) rfl) (zlt_intro rfl)⟩

end EpisodicCerts

#print axioms EpisodicCerts.sq_add_expand
#print axioms EpisodicCerts.zsub_sub_eq
#print axioms EpisodicCerts.sq_sub_expand
#print axioms EpisodicCerts.pair_cancel
#print axioms EpisodicCerts.sum4_rearrange
#print axioms EpisodicCerts.pair_sq
#print axioms EpisodicCerts.amgm_two
#print axioms EpisodicCerts.cayley_bound
#print axioms EpisodicCerts.naive_gain_ge_500
#print axioms EpisodicCerts.morozov_gain_sq_le
#print axioms EpisodicCerts.four_pair_swap
#print axioms EpisodicCerts.fwht2_iso
#print axioms EpisodicCerts.fwht4_iso
#print axioms EpisodicCerts.fwht8_iso
#print axioms EpisodicCerts.fwht2_orth
#print axioms EpisodicCerts.fwht4_orth
#print axioms EpisodicCerts.noniso_witness
#print axioms EpisodicCerts.doorbell_sound
#print axioms EpisodicCerts.doorbell_complete
#print axioms EpisodicCerts.ipow_succ
#print axioms EpisodicCerts.ipow_zero
#print axioms EpisodicCerts.gsum_succ
#print axioms EpisodicCerts.hseq_succ
#print axioms EpisodicCerts.gsum_succ'
#print axioms EpisodicCerts.zsub_sub_eq2
#print axioms EpisodicCerts.geom_identity
#print axioms EpisodicCerts.pow_nonneg
#print axioms EpisodicCerts.geom_bound
#print axioms EpisodicCerts.hseq_eq
#print axioms EpisodicCerts.carry_stable
#print axioms EpisodicCerts.hseq_rat_succ
#print axioms EpisodicCerts.zsub_cancel_mid
#print axioms EpisodicCerts.hseq_rat_geom
#print axioms EpisodicCerts.carry_stable_rat
#print axioms EpisodicCerts.carry_stable_half
#print axioms EpisodicCerts.pow_pos
#print axioms EpisodicCerts.contCredit_pos
#print axioms EpisodicCerts.zne_zero_of_pos
#print axioms EpisodicCerts.trunc_witness
#print axioms EpisodicCerts.trunc_witness_horizons
