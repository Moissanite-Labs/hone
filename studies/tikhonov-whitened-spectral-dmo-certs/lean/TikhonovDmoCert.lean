/-
  TikhonovDmoCert
  Pure-Init Lean 4.36.0 constructive certificates for Tikhonov-whitened
  spectral bounds (arXiv:2610.11226) and finite-mixture depth decomposition
  (arXiv:2612.14712). Every exported theorem depends on literally [] axioms:
  hand-proved constructive Nat and Int ring and order infrastructure only
  (no propext, no Classical.choice, no Quot.sound, no proof escapes).
  The Aux section is a self-contained constructive integer arithmetic base
  proved from Nat predecessors, in the same Pure-Init style as the
  repository core library; this package is standalone and imports nothing
  from that library.
-/

namespace TikhonovDmoCert

namespace Aux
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

end Aux

open Aux

/-! ## Private constructive helpers -/

private theorem zle_add_of_nonneg_right {a b : Int} (hb : (0 : Int) ≤ b) : a ≤ a + b := by
  apply zle_of_nonneg_diff
  have hd : (a + b) - a = b := by
    rw [zsub_eq_add_neg, zadd_comm a b, zadd_assoc, zadd_neg_self, zadd_zero]
  rw [hd]
  exact hb

private theorem zle_add_of_nonneg_left {a b : Int} (hb : (0 : Int) ≤ b) : a ≤ b + a := by
  rw [zadd_comm b a]
  exact zle_add_of_nonneg_right hb

private theorem zlt_add_of_nonneg_right {a b c : Int} (h : a < b) (hc : (0 : Int) ≤ c) :
    a < b + c :=
  zlt_of_lt_of_le h (zle_add_of_nonneg_right hc)

private theorem zpos_add_of_nonneg_of_pos {x y : Int} (hx : (0 : Int) ≤ x) (hy : (0 : Int) < y) :
    (0 : Int) < x + y :=
  zlt_of_lt_of_le hy (zle_add_of_nonneg_left hx)

private theorem one_sub_one_sub_eq (b : Int) : (1 : Int) - (1 - b) = b := by
  rw [zsub_eq_add_neg, zsub_eq_add_neg, zneg_add, zneg_neg, ← zadd_assoc, zadd_neg_self, zzero_add]

private theorem ofNat_succ_sub_one (k : Nat) : Int.ofNat (k + 1) - 1 = Int.ofNat k := by
  have h1 : Int.ofNat (k + 1) = Int.ofNat k + 1 := rfl
  rw [h1, zsub_eq_add_neg, zadd_assoc, zadd_neg_self, zadd_zero]

private theorem ofNat_pos_of_pos {m : Nat} (hm : 0 < m) : (0 : Int) < Int.ofNat m := by
  cases m with
  | zero => exact False.elim (Nat.lt_irrefl 0 hm)
  | succ k =>
      apply zlt_intro (k := k)
      rw [show ((0 : Int) + 1) = 1 from rfl, ofNat_succ_sub_one]

def ipow (x : Int) : Nat → Int
  | 0 => 1
  | k + 1 => ipow x k * x

private theorem ipow_zero (x : Int) : ipow x 0 = 1 := rfl

private theorem ipow_succ (x : Int) (k : Nat) : ipow x (k + 1) = ipow x k * x := rfl

private theorem ofNat_mul' (a b : Nat) : Int.ofNat (a * b) = Int.ofNat a * Int.ofNat b := by
  rw [pos_mul_pos_d, d_pos]

private theorem ipow_ofNat (m k : Nat) : ipow (Int.ofNat m) k = Int.ofNat (m ^ k) := by
  induction k with
  | zero => rfl
  | succ k ih =>
      rw [ipow_succ, ih, nat_pow_succ_af, ofNat_mul']

private theorem ipow_mul (x y : Int) (k : Nat) :
    ipow (x * y) k = ipow x k * ipow y k := by
  induction k with
  | zero =>
      rw [ipow_zero, ipow_zero, ipow_zero, zmul_one]
  | succ k ih =>
      rw [ipow_succ, ipow_succ, ipow_succ, ih]
      exact zmul_swap_pair (ipow x k) (ipow y k) x y

private theorem ipow_add_exp (x : Int) (m n : Nat) :
    ipow x (m + n) = ipow x m * ipow x n := by
  induction m with
  | zero =>
      rw [Nat.zero_add, ipow_zero, zone_mul]
  | succ m ih =>
      rw [Nat.succ_add, ipow_succ, ih, ipow_succ x m]
      have heq := zmul_swap_pair (ipow x m) (ipow x n) x 1
      rw [zmul_one, zmul_one (ipow x n)] at heq
      exact heq

private theorem ipow_nonneg {a : Int} (ha : (0 : Int) ≤ a) (k : Nat) : (0 : Int) ≤ ipow a k := by
  induction k with
  | zero =>
      rw [ipow_zero]
      exact znonneg_ofNat 1
  | succ k ih =>
      rw [ipow_succ]
      exact znonneg_mul ih ha

private theorem ipow_pos {a : Int} (ha : (0 : Int) < a) (k : Nat) : (0 : Int) < ipow a k := by
  induction k with
  | zero =>
      rw [ipow_zero]
      apply zlt_intro (k := 0)
      have h1 : ((0 : Int) + 1) = 1 := rfl
      rw [h1, zsub_self]
      rfl
  | succ k ih =>
      rw [ipow_succ]
      exact zpos_mul ih ha

private theorem int_sq_pos {b : Int} (hb : b ≠ 0) : (0 : Int) < b * b := by
  cases b with
  | ofNat n =>
      cases n with
      | zero => exact False.elim (hb rfl)
      | succ k =>
          have hh : (Int.ofNat (k + 1)) * (Int.ofNat (k + 1)) = Int.ofNat ((k + 1) * (k + 1)) := by
            rw [pos_mul_pos_d, d_pos]
          rw [hh]
          exact ofNat_pos_of_pos (Nat.mul_pos (Nat.succ_pos k) (Nat.succ_pos k))
  | negSucc n =>
      have hh : (Int.negSucc n) * (Int.negSucc n) = Int.ofNat ((n + 1) * (n + 1)) := by
        rw [neg_mul_neg_d, d_pos]
      rw [hh]
      exact ofNat_pos_of_pos (Nat.mul_pos (Nat.succ_pos n) (Nat.succ_pos n))

private theorem int_mul_nonpos_nonpos {x y : Int} (hx : x ≤ 0) (hy : y ≤ 0) :
    (0 : Int) ≤ x * y := by
  have heq : x * y = (-x) * (-y) := by
    rw [zmul_neg, zneg_mul, zneg_neg]
  rw [heq]
  apply znonneg_mul
  · have h := zneg_le_neg hx
    exact h
  · have h := zneg_le_neg hy
    exact h

private theorem int_trichotomy_nonneg (z : Int) : (0 : Int) ≤ z ∨ z < 0 := by
  cases z with
  | ofNat n => exact Or.inl (znonneg_ofNat n)
  | negSucc n =>
      apply Or.inr
      apply zlt_intro (k := n)
      have hstep : Int.negSucc n + 1 = D 0 n := by
        have hp : Int.negSucc n + Int.ofNat 1 = D 1 (n + 1) := neg_add_pos_d n 1
        have hd : D 1 (n + 1) = D 0 n := d_succ_succ 0 n
        rw [← hd]
        exact hp
      rw [zsub_eq_add_neg, zzero_add, hstep, d_neg, d_pos]

private theorem int_consecutive_nonneg (z : Int) : (0 : Int) ≤ z * (z + 1) := by
  rcases int_trichotomy_nonneg z with hz | hz
  · apply znonneg_mul hz
    have h01 : (0 : Int) ≤ 1 := znonneg_ofNat 1
    exact zle_add_both hz h01
  · apply int_mul_nonpos_nonpos (zle_of_lt hz)
    exact hz

private theorem int_sq_succ_gt (z : Int) : z < (z + 1) * (z + 1) := by
  have hexp : (z + 1) * (z + 1) = z * (z + 1) + (z + 1) := by
    rw [zadd_mul, zone_mul]
  rw [hexp]
  have hlt : z < z + 1 := zle_refl (z + 1)
  rw [zadd_comm (z * (z + 1)) (z + 1)]
  exact zlt_add_of_nonneg_right hlt (int_consecutive_nonneg z)

private theorem zmul_left_mono {a b c : Int} (hc : (0 : Int) ≤ c) (h : a ≤ b) : c * a ≤ c * b :=
  zle_mul_nonneg_left hc h

private theorem zmul_right_mono {a b c : Int} (hc : (0 : Int) ≤ c) (h : a ≤ b) : a * c ≤ b * c := by
  rw [zmul_comm a c, zmul_comm b c]
  exact zle_mul_nonneg_left hc h

/-! ## Ordered commutative ring structure and its Int instance -/

structure OrdCommRing (α : Type) where
  add : α → α → α
  mul : α → α → α
  zero : α
  one : α
  le : α → α → Prop
  lt : α → α → Prop
  add_comm_f : ∀ a b, add a b = add b a
  add_assoc_f : ∀ a b c, add (add a b) c = add a (add b c)
  zero_add_f : ∀ a, add zero a = a
  add_zero_f : ∀ a, add a zero = a
  zero_mul_f : ∀ a, mul zero a = zero
  mul_one_f : ∀ a, mul a one = a
  one_mul_f : ∀ a, mul one a = a
  mul_comm_f : ∀ a b, mul a b = mul b a
  mul_assoc_f : ∀ a b c, mul (mul a b) c = mul a (mul b c)
  left_distrib_f : ∀ a b c, mul a (add b c) = add (mul a b) (mul a c)
  le_refl_f : ∀ a, le a a
  le_trans_f : ∀ a b c, le a b → le b c → le a c
  add_le_add_left_f : ∀ a b c, le a b → le (add c a) (add c b)
  mul_le_mul_of_nonneg_left_f : ∀ a b c, le zero c → le a b → le (mul c a) (mul c b)
  lt_iff_f : ∀ a b, lt a b ↔ le (add a one) b

def intOrdCommRing : OrdCommRing Int where
  add := (· + ·)
  mul := (· * ·)
  zero := 0
  one := 1
  le := (· ≤ ·)
  lt := fun a b => a + 1 ≤ b
  add_comm_f := zadd_comm
  add_assoc_f := zadd_assoc
  zero_add_f := zzero_add
  add_zero_f := zadd_zero
  zero_mul_f := zzero_mul
  mul_one_f := zmul_one
  one_mul_f := zone_mul
  mul_comm_f := zmul_comm
  mul_assoc_f := zmul_assoc
  left_distrib_f := zmul_add
  le_refl_f := zle_refl
  le_trans_f := fun _ _ _ h1 h2 => zle_trans h1 h2
  add_le_add_left_f := fun _ _ c h => zle_add_left h c
  mul_le_mul_of_nonneg_left_f := fun _ _ _c hc h => zle_mul_nonneg_left hc h
  lt_iff_f := fun _ _ => Iff.rfl

theorem int_ordCommRing_nonvac : Nonempty (OrdCommRing Int) := ⟨intOrdCommRing⟩

theorem int_ordCommRing_one_pos : (0 : Int) < 1 := by
  apply zlt_intro (k := 0)
  rfl

/-! ## Part I: Tikhonov-whitened spectral bounds -/

def tikhQ (β qH n : Int) : Int := (1 - β) * qH + β * n

private theorem tikhQ_eq_add (β qH n : Int) : tikhQ β qH n = qH + β * (n - qH) := by
  show (1 - β) * qH + β * n = qH + β * (n - qH)
  calc (1 - β) * qH + β * n = (qH + -(β * qH)) + β * n := by
        rw [zsub_mul, zone_mul, zsub_eq_add_neg]
    _ = qH + (-(β * qH) + β * n) := zadd_assoc _ _ _
    _ = qH + (β * n + -(β * qH)) := by rw [zadd_comm (-(β * qH)) (β * n)]
    _ = qH + (β * n - β * qH) := by rw [zsub_eq_add_neg]
    _ = qH + β * (n - qH) := by rw [zmul_sub]

theorem tikhonov_lowner_lower {β qH n : Int} (h1b : (0 : Int) ≤ 1 - β) (hq : (0 : Int) ≤ qH) :
    β * n ≤ tikhQ β qH n := by
  show β * n ≤ (1 - β) * qH + β * n
  exact zle_add_of_nonneg_left (znonneg_mul h1b hq)

theorem tikhonov_lowner_upper_sharp {β qH n lamH : Int}
    (h1b : (0 : Int) ≤ 1 - β) (hqH : qH ≤ lamH * n) :
    tikhQ β qH n ≤ ((1 - β) * lamH + β) * n := by
  show (1 - β) * qH + β * n ≤ ((1 - β) * lamH + β) * n
  rw [zadd_mul, zmul_assoc ((1 : Int) - β) lamH n]
  exact zle_add_both (zmul_left_mono h1b hqH) (zle_refl _)

theorem tikhonov_lowner_upper {β qH n lamH : Int}
    (_hq : (0 : Int) ≤ qH) (hn : (0 : Int) ≤ n) (h1b : (0 : Int) ≤ 1 - β)
    (hlam : (0 : Int) ≤ lamH) (hβ : (0 : Int) ≤ β) (hqH : qH ≤ lamH * n) :
    tikhQ β qH n ≤ (lamH + β) * n := by
  have hsharp := tikhonov_lowner_upper_sharp h1b hqH
  have hfac : (1 - β) * lamH + β ≤ lamH + β := by
    apply zle_add_right _ β
    have hle1 : (1 : Int) - β ≤ 1 := by
      apply zle_of_nonneg_diff
      rw [one_sub_one_sub_eq]
      exact hβ
    have hm := zmul_right_mono hlam hle1
    rwa [zone_mul] at hm
  have hmul := zmul_right_mono hn hfac
  exact zle_trans hsharp hmul

theorem tikhonov_strict_pos {β qH n : Int}
    (h1b : (0 : Int) ≤ 1 - β) (hq : (0 : Int) ≤ qH) (hβ : (0 : Int) < β) (hn : (0 : Int) < n) :
    (0 : Int) < tikhQ β qH n := by
  show (0 : Int) < (1 - β) * qH + β * n
  exact zpos_add_of_nonneg_of_pos (znonneg_mul h1b hq) (zpos_mul hβ hn)

theorem tikhonov_monotone_H {β qH1 qH2 n : Int}
    (h1b : (0 : Int) ≤ 1 - β) (h : qH1 ≤ qH2) :
    tikhQ β qH1 n ≤ tikhQ β qH2 n := by
  show (1 - β) * qH1 + β * n ≤ (1 - β) * qH2 + β * n
  exact zle_add_both (zmul_left_mono h1b h) (zle_refl _)

theorem tikhonov_monotone_beta_sub_unit {β1 β2 qH n : Int}
    (hβ : β1 ≤ β2) (hqn : qH ≤ n) :
    tikhQ β1 qH n ≤ tikhQ β2 qH n := by
  rw [tikhQ_eq_add, tikhQ_eq_add]
  apply zle_add_both (zle_refl _)
  have hdiff : (0 : Int) ≤ β2 - β1 := znonneg_diff_of_le hβ
  have hX : (0 : Int) ≤ n - qH := znonneg_diff_of_le hqn
  have hm := zmul_left_mono hX hβ
  rwa [zmul_comm (n - qH) β1, zmul_comm (n - qH) β2] at hm

theorem tikhonov_inverse_envelope_upper {β qC n eDelta s u : Int}
    (hβ : (0 : Int) ≤ β) (hs : (0 : Int) ≤ s)
    (hβn : β * n ≤ qC) (he : eDelta ≤ s * n) (hq : qC ≤ u) :
    β * eDelta ≤ s * u := by
  have h1 : β * eDelta ≤ β * (s * n) := zmul_left_mono hβ he
  have heq : β * (s * n) = s * (β * n) := by
    rw [← zmul_assoc, zmul_comm β s, zmul_assoc]
  have h2 : s * (β * n) ≤ s * qC := zmul_left_mono hs hβn
  have h3 : s * qC ≤ s * u := zmul_left_mono hs hq
  rw [heq] at h1
  exact zle_trans (zle_trans h1 h2) h3

theorem tikhonov_inverse_envelope_lower {qC n eDelta μ U : Int}
    (hμ : (0 : Int) ≤ μ) (he : eDelta ≤ μ * qC) (hq : qC ≤ U * n) :
    eDelta ≤ μ * (U * n) :=
  zle_trans he (zmul_left_mono hμ hq)

theorem whitened_rayleigh_bound {β qH n lamH μ eDelta : Int}
    (hq : (0 : Int) ≤ qH) (hn : (0 : Int) ≤ n) (h1b : (0 : Int) ≤ 1 - β)
    (hlam : (0 : Int) ≤ lamH) (hβ : (0 : Int) ≤ β) (hμ : (0 : Int) ≤ μ)
    (hqH : qH ≤ lamH * n) (he : eDelta ≤ μ * tikhQ β qH n) :
    eDelta ≤ μ * (((1 - β) * lamH + β) * n) ∧ eDelta ≤ μ * ((lamH + β) * n) := by
  constructor
  · exact zle_trans he (zmul_left_mono hμ (tikhonov_lowner_upper_sharp h1b hqH))
  · exact zle_trans he (zmul_left_mono hμ (tikhonov_lowner_upper hq hn h1b hlam hβ hqH))

theorem whitened_rayleigh_on_kernel {β qH n μ eDelta : Int}
    (hq0 : qH = 0) (he : eDelta ≤ μ * tikhQ β qH n) :
    eDelta ≤ μ * β * n := by
  have hqC : tikhQ β qH n = β * n := by
    show (1 - β) * qH + β * n = β * n
    rw [hq0, zmul_zero, zzero_add]
  rw [hqC, ← zmul_assoc] at he
  exact he

theorem whitened_spectral_le_inv_beta_norm {β qC n eDelta s : Int}
    (hβ : (0 : Int) ≤ β) (hs : (0 : Int) ≤ s)
    (hβn : β * n ≤ qC) (he : eDelta ≤ s * n) :
    β * eDelta ≤ s * qC := by
  have h1 : β * eDelta ≤ β * (s * n) := zmul_left_mono hβ he
  have heq : β * (s * n) = s * (β * n) := by
    rw [← zmul_assoc, zmul_comm β s, zmul_assoc]
  have h2 : s * (β * n) ≤ s * qC := zmul_left_mono hs hβn
  rw [heq] at h1
  exact zle_trans h1 h2

theorem tikhonov_calibration_ood_cap {β eDelta frob trC L n : Int}
    (hβ : (0 : Int) ≤ β) (he : eDelta ≤ frob) (hf : β * frob ≤ trC) (hcal : trC ≤ L * n) :
    β * eDelta ≤ L * n := by
  have h1 : β * eDelta ≤ β * frob := zmul_left_mono hβ he
  exact zle_trans (zle_trans h1 hf) hcal

def trDeltaW (m11 γ : Int) : Int := γ * m11 * γ

theorem rank1_ood_witness_zero_cal_mse (_h γ : Int) : trDeltaW 0 γ = 0 := by
  show γ * 0 * γ = 0
  rw [zmul_zero, zzero_mul]

theorem rank1_ood_witness_unbounded (B : Int) : ∃ γ : Int, B < γ * γ :=
  ⟨B + 1, int_sq_succ_gt B⟩

theorem rank1_ood_witness_tikhonov_cap (β γ : Int) : trDeltaW β γ = β * (γ * γ) := by
  show γ * β * γ = β * (γ * γ)
  rw [zmul_comm γ β, zmul_assoc]

theorem large_spectrum_m_minus_counterexample :
    ∃ c11Num c11Den lamMinusNum lamMinusDen invNum lamPlusNum betaNum betaDen deltaSq : Int,
      c11Num = 101 ∧ c11Den = 2 ∧ betaNum = 1 ∧ betaDen = 2 ∧ deltaSq = 100 ∧
      lamMinusNum * c11Num = deltaSq * c11Den * lamMinusDen ∧
      invNum * betaNum = lamMinusNum * betaDen ∧
      invNum < deltaSq * lamMinusDen ∧
      c11Num * lamMinusNum = deltaSq * c11Den * lamMinusDen ∧
      lamPlusNum * c11Den = deltaSq * c11Num ∧
      deltaSq * betaNum ≤ lamPlusNum * betaDen := by
  refine ⟨101, 2, 200, 101, 400, 5050, 1, 2, 100, rfl, rfl, rfl, rfl, rfl,
    rfl, rfl, ?_, rfl, rfl, ?_⟩
  · apply zlt_intro (k := 9699)
    rfl
  · apply zle_intro (k := 10000)
    rfl



/-! ## Constructive integer Bernoulli infrastructure -/

private theorem sub_succ_eq (y x : Int) : y - (x + 1) = (y - x) - 1 := by
  calc y - (x + 1) = y + (-x + -1) := by rw [zsub_eq_add_neg, zneg_add]
    _ = (y + -x) + -1 := (zadd_assoc y (-x) (-1)).symm
    _ = (y - x) - 1 := by rw [zsub_eq_add_neg, zsub_eq_add_neg]

private theorem zlt_of_pos_diff {x y : Int} (h : (0 : Int) < y - x) : x < y := by
  rcases zpos_of_lt_zero h with ⟨k, hk⟩
  apply zlt_intro (k := k)
  rw [sub_succ_eq, hk, ofNat_succ_sub_one]

private theorem zlt_irrefl {x : Int} (h : x < x) : False := by
  rcases zlt_elim h with ⟨k, hk⟩
  rw [sub_succ_eq, zsub_self, zsub_eq_add_neg, zzero_add] at hk
  have hk2 : Int.negSucc 0 = Int.ofNat k := hk
  cases k with
  | zero => cases hk2
  | succ k => cases hk2

private theorem expandSq (a b c : Int) :
    (a + b) * (a + c * b) = a * (a + (c + 1) * b) + c * (b * b) := by
  have h1 : a * (a + (c + 1) * b) = a * a + (a * (c * b) + a * b) := by
    rw [zadd_mul, zone_mul, zmul_add, zmul_add a (c * b) b]
  have h2 : c * (b * b) = b * (c * b) := by
    calc c * (b * b) = (c * b) * b := (zmul_assoc c b b).symm
      _ = (b * c) * b := by rw [zmul_comm c b]
      _ = b * (c * b) := zmul_assoc b c b
  calc (a + b) * (a + c * b) = a * (a + c * b) + b * (a + c * b) := zadd_mul _ _ _
    _ = (a * a + a * (c * b)) + (b * a + b * (c * b)) := by
        rw [zmul_add a a (c * b), zmul_add b a (c * b)]
    _ = (a * a + (a * (c * b) + a * b)) + b * (c * b) := by
        rw [zmul_comm b a, zadd_assoc (a * a) (a * (c * b)) (a * b + b * (c * b)),
          ← zadd_assoc (a * (c * b)) (a * b) (b * (c * b)), ← zadd_assoc (a * a) (a * (c * b) + a * b) (b * (c * b))]
    _ = a * (a + (c + 1) * b) + c * (b * b) := by rw [h1, h2]

theorem bernoulli_step_identity (a b : Int) (m : Nat) :
    ipow (a + b) (m + 1 + 1) - ipow a (m + 1) * (a + Int.ofNat (m + 1 + 1) * b) =
    (a + b) * (ipow (a + b) (m + 1) - ipow a m * (a + Int.ofNat (m + 1) * b)) +
      Int.ofNat (m + 1) * ipow a m * (b * b) := by
  have hc2 : Int.ofNat (m + 1 + 1) = Int.ofNat (m + 1) + 1 := rfl
  have hkey2 : (a + b) * (a + Int.ofNat (m + 1) * b) =
      a * (a + Int.ofNat (m + 1 + 1) * b) + Int.ofNat (m + 1) * (b * b) := by
    rw [hc2]
    exact expandSq a b _
  have hkey2' : a * (a + Int.ofNat (m + 1 + 1) * b) =
      (a + b) * (a + Int.ofNat (m + 1) * b) - Int.ofNat (m + 1) * (b * b) := by
    rw [zsub_eq_add_neg, hkey2, zadd_assoc, zadd_neg_self, zadd_zero]
  have hkey1 : ipow a (m + 1) * (a + Int.ofNat (m + 1 + 1) * b) =
      ipow a m * (a * (a + Int.ofNat (m + 1 + 1) * b)) := by
    rw [ipow_succ, zmul_assoc]
  have hswap : (a + b) * (ipow a m * (a + Int.ofNat (m + 1) * b)) =
      ipow a m * ((a + b) * (a + Int.ofNat (m + 1) * b)) := by
    rw [← zmul_assoc, zmul_comm (a + b) (ipow a m), zmul_assoc]
  have hB : ipow a m * (Int.ofNat (m + 1) * (b * b)) =
      Int.ofNat (m + 1) * ipow a m * (b * b) := by
    rw [← zmul_assoc, zmul_comm (ipow a m) (Int.ofNat (m + 1))]
  rw [zsub_eq_add_neg, hkey1, hkey2', zmul_sub,
    zsub_eq_add_neg (ipow a m * ((a + b) * (a + Int.ofNat (m + 1) * b)))
      (ipow a m * (Int.ofNat (m + 1) * (b * b))),
    zneg_add, zneg_neg, ipow_succ (a + b) (m + 1), zmul_sub, hswap, hB,
    zsub_eq_add_neg ((a + b) * ipow (a + b) (m + 1)) (ipow a m * ((a + b) * (a + Int.ofNat (m + 1) * b))),
    zmul_comm (ipow (a + b) (m + 1)) (a + b), zadd_assoc]

theorem bernoulli_int_ge (a b : Int) (ha : (0 : Int) ≤ a) (hab : (0 : Int) ≤ a + b) (k : Nat) :
    ipow a k * (a + Int.ofNat (k + 1) * b) ≤ ipow (a + b) (k + 1) := by
  induction k with
  | zero =>
      have h1 : Int.ofNat (0 + 1) = (1 : Int) := rfl
      rw [h1, ipow_zero, zone_mul, zone_mul, ipow_succ, ipow_zero, zone_mul]
      exact zle_refl _
  | succ k ih =>
      show ipow a (k + 1) * (a + Int.ofNat (k + 1 + 1) * b) ≤ ipow (a + b) (k + 1 + 1)
      apply zle_of_nonneg_diff
      rw [bernoulli_step_identity]
      apply znonneg_add
      · exact znonneg_mul hab (znonneg_diff_of_le ih)
      · exact znonneg_mul (znonneg_mul (znonneg_ofNat _) (ipow_nonneg ha k)) (zsq_nonneg b)

theorem bernoulli_strict (a b : Int) (ha : (0 : Int) < a) (hab : (0 : Int) ≤ a + b)
    (hb : b ≠ 0) (m : Nat) :
    ipow a (m + 1) * (a + Int.ofNat (m + 1 + 1) * b) < ipow (a + b) (m + 1 + 1) := by
  apply zlt_of_pos_diff
  rw [bernoulli_step_identity]
  apply zpos_add_of_nonneg_of_pos
  · exact znonneg_mul hab (znonneg_diff_of_le (bernoulli_int_ge a b (zle_of_lt ha) hab m))
  · exact zpos_mul (zpos_mul (ofNat_pos_of_pos (Nat.succ_pos _)) (ipow_pos ha m)) (int_sq_pos hb)

theorem bernoulli_eq_iff (a b : Int) (ha : (0 : Int) < a) (hab : (0 : Int) ≤ a + b) (m : Nat) :
    ipow a (m + 1) * (a + Int.ofNat (m + 1 + 1) * b) = ipow (a + b) (m + 1 + 1) ↔ b = 0 := by
  constructor
  · intro heq
    by_cases hb : b = 0
    · exact hb
    · exfalso
      have hlt := bernoulli_strict a b ha hab hb m
      rw [← heq] at hlt
      exact zlt_irrefl hlt
  · intro hb0
    rw [hb0, zmul_zero, zadd_zero, ipow_succ a (m + 1)]


/-! ## Part II: dual-loop joint covariance dominance -/

def qJoint2 (q1 q2 a n : Int) : Int := q1 + q2 + 2 * a * n

def quadDiag2 (a b x y : Int) : Int := a * x * x + b * y * y

def minZ (x y : Int) : Int := if x ≤ y then x else y

def maxZ (x y : Int) : Int := if x ≤ y then y else x

def minN (x y : Nat) : Nat := if x ≤ y then x else y

def sumNat : List Nat → Nat
  | [] => 0
  | x :: xs => x + sumNat xs

def nthD : List Nat → Nat → Nat
  | [], _ => 0
  | x :: _, 0 => x
  | _ :: xs, k + 1 => nthD xs k

def sumW : List Nat → List Nat → Nat
  | [], _ => 0
  | _, [] => 0
  | w :: ws, q :: qs => w * q + sumW ws qs

private theorem int_le_total' (x y : Int) : x ≤ y ∨ y ≤ x := by
  rcases int_trichotomy_nonneg (y - x) with h | h
  · exact Or.inl (zle_of_nonneg_diff h)
  · apply Or.inr
    apply zle_of_nonneg_diff
    have heq : x - y = -(y - x) := by
      rw [zsub_eq_add_neg, zsub_eq_add_neg, zneg_add, zneg_neg, zadd_comm]
    rw [heq]
    exact zneg_le_neg (zle_of_lt h)

private theorem zlt_of_not_le {x y : Int} (h : ¬ x ≤ y) : y < x := by
  apply zlt_of_pos_diff
  have hle : y ≤ x := by
    rcases int_le_total' x y with hxy | hyx
    · exact False.elim (h hxy)
    · exact hyx
  have hge : (0 : Int) ≤ x - y := znonneg_diff_of_le hle
  rcases zle_elim hge with ⟨k, hk⟩
  rw [zsub_zero] at hk
  cases k with
  | zero =>
      exfalso
      apply h
      apply zle_of_nonneg_diff
      have heq : y - x = -(x - y) := by
        rw [zsub_eq_add_neg, zsub_eq_add_neg, zneg_add, zneg_neg, zadd_comm]
      rw [heq, hk]
      exact zle_refl 0
  | succ k =>
      apply zlt_intro (k := k)
      have h1 : ((0 : Int) + 1) = 1 := rfl
      rw [h1, hk]
      exact ofNat_succ_sub_one k

private theorem nat_le_add_right' (a b : Nat) : a ≤ a + b := by
  induction b with
  | zero =>
      rw [Nat.add_zero]
      exact Nat.le_refl a
  | succ b ih =>
      rw [Nat.add_succ]
      exact Nat.le_trans (Nat.le_succ a) (Nat.succ_le_succ ih)

private theorem nat_le_add_left' (a b : Nat) : a ≤ b + a := by
  rw [Nat.add_comm]
  exact nat_le_add_right' a b

theorem dual_loop_dominates_pass1 {q1 q2 a n : Int}
    (ha : (0 : Int) ≤ a) (hn : (0 : Int) ≤ n) (hq2 : (0 : Int) ≤ q2) :
    q1 + a * n ≤ qJoint2 q1 q2 a n := by
  have h2a : 2 * a * n = a * n + a * n := by rw [ztwo_mul, zadd_mul]
  have step1 : q1 + a * n ≤ (q1 + q2) + a * n := by
    rw [zadd_assoc]
    exact zle_add_left (zle_add_of_nonneg_left hq2) q1
  have step2 : (q1 + q2) + a * n ≤ (q1 + q2) + (a * n + a * n) :=
    zle_add_left (zle_add_of_nonneg_right (znonneg_mul ha hn)) (q1 + q2)
  show q1 + a * n ≤ (q1 + q2) + 2 * a * n
  rw [h2a]
  exact zle_trans step1 step2

theorem dual_loop_dominates_pass2 {q1 q2 a n : Int}
    (ha : (0 : Int) ≤ a) (hn : (0 : Int) ≤ n) (hq1 : (0 : Int) ≤ q1) :
    q2 + a * n ≤ qJoint2 q1 q2 a n := by
  have h2a : 2 * a * n = a * n + a * n := by rw [ztwo_mul, zadd_mul]
  have step1 : q2 + a * n ≤ (q1 + q2) + a * n := by
    rw [zadd_comm q1 q2, zadd_assoc]
    exact zle_add_left (zle_add_of_nonneg_left hq1) q2
  have step2 : (q1 + q2) + a * n ≤ (q1 + q2) + (a * n + a * n) :=
    zle_add_left (zle_add_of_nonneg_right (znonneg_mul ha hn)) (q1 + q2)
  show q2 + a * n ≤ (q1 + q2) + 2 * a * n
  rw [h2a]
  exact zle_trans step1 step2

theorem dual_loop_convex_combo_bounds {p q S q1 q2 : Int}
    (hp : (0 : Int) ≤ p) (hq : (0 : Int) ≤ q) (hS : p + q = S) :
    S * minZ q1 q2 ≤ p * q1 + q * q2 ∧ p * q1 + q * q2 ≤ S * maxZ q1 q2 := by
  have hmin_le1 : minZ q1 q2 ≤ q1 := by
    unfold minZ
    by_cases h : q1 ≤ q2
    · rw [ite_eq_left h]
      exact zle_refl _
    · rw [ite_eq_right h]
      exact zle_of_lt (zlt_of_not_le h)
  have hmin_le2 : minZ q1 q2 ≤ q2 := by
    unfold minZ
    by_cases h : q1 ≤ q2
    · rw [ite_eq_left h]
      exact h
    · rw [ite_eq_right h]
      exact zle_refl _
  have hle_max1 : q1 ≤ maxZ q1 q2 := by
    unfold maxZ
    by_cases h : q1 ≤ q2
    · rw [ite_eq_left h]
      exact h
    · rw [ite_eq_right h]
      exact zle_refl _
  have hle_max2 : q2 ≤ maxZ q1 q2 := by
    unfold maxZ
    by_cases h : q1 ≤ q2
    · rw [ite_eq_left h]
      exact zle_refl _
    · rw [ite_eq_right h]
      exact zle_of_lt (zlt_of_not_le h)
  constructor
  · rw [← hS, zadd_mul]
    exact zle_add_both (zmul_left_mono hp hmin_le1) (zmul_left_mono hq hmin_le2)
  · rw [← hS, zadd_mul]
    exact zle_add_both (zmul_left_mono hp hle_max1) (zmul_left_mono hq hle_max2)

theorem dual_loop_midpoint_minimax_optimal {p q S : Nat} (hS : p + q = S) :
    2 * minN p q ≤ S ∧ (2 * minN p q = S ↔ p = q) := by
  by_cases h : p ≤ q
  · have hmin : minN p q = p := ite_eq_left h
    constructor
    · rw [hmin, nat_two_mul_af, ← hS]
      exact nat_add_le_add_af (Nat.le_refl p) h
    · constructor
      · intro heq
        rw [hmin, nat_two_mul_af, ← hS] at heq
        rw [Nat.add_comm p q] at heq
        exact nat_add_right_cancel_af heq
      · intro hpq
        subst hpq
        rw [hmin, ← hS, nat_two_mul_af]
  · have hqp : q ≤ p := by
      rcases nat_lt_or_ge_af p q with hlt | hge
      · exact False.elim (h (Nat.le_trans (Nat.le_succ p) hlt))
      · exact hge
    have hmin : minN p q = q := ite_eq_right h
    constructor
    · rw [hmin, nat_two_mul_af, ← hS]
      exact nat_add_le_add_af hqp (Nat.le_refl q)
    · constructor
      · intro heq
        rw [hmin, nat_two_mul_af, ← hS] at heq
        rw [Nat.add_comm p q, Nat.add_comm q p] at heq
        exact (nat_add_right_cancel_af heq).symm
      · intro hpq
        subst hpq
        rw [hmin, ← hS, nat_two_mul_af]

theorem dual_loop_orthogonal_counterexample_unreg {h1 h2 γ : Int} (hh2 : (0 : Int) < h2) :
    quadDiag2 h1 0 0 γ = 0 ∧ quadDiag2 0 h2 0 γ = h2 * γ * γ ∧
    (∀ B : Int, ∃ γ' : Int, B < quadDiag2 0 h2 0 γ') := by
  have hval : ∀ t : Int, quadDiag2 0 h2 0 t = h2 * t * t := by
    intro t
    show 0 * 0 * 0 + h2 * t * t = h2 * t * t
    rw [zzero_mul, zzero_mul, zzero_add]
  refine ⟨?_, hval γ, ?_⟩
  · show h1 * 0 * 0 + 0 * γ * γ = 0
    rw [zmul_zero, zzero_mul, zzero_mul, zzero_add]
  · intro B
    refine ⟨B + 1, ?_⟩
    rw [hval, zmul_assoc]
    have hge : (B + 1) * (B + 1) ≤ h2 * ((B + 1) * (B + 1)) := by
      have h1le : (1 : Int) ≤ h2 := hh2
      have hm := zmul_left_mono (zsq_nonneg (B + 1)) h1le
      rw [zmul_one, zmul_comm ((B + 1) * (B + 1)) h2] at hm
      exact hm
    exact zlt_of_lt_of_le (int_sq_succ_gt B) hge

private theorem sub_add_one (z : Int) : z - 1 + 1 = z := by
  rw [zsub_eq_add_neg, zadd_assoc, show (-1 : Int) + 1 = 0 by rw [zadd_comm, zadd_neg_self], zadd_zero]

theorem dual_loop_orthogonal_counterexample_reg {a K : Int} (ha : (0 : Int) < a) :
    ∃ h2 : Int, (0 : Int) < h2 ∧ K * a < quadDiag2 0 h2 0 1 ∧
      quadDiag2 0 h2 0 1 ≤ qJoint2 0 (quadDiag2 0 h2 0 1) a 1 := by
  have hval : ∀ h2 : Int, quadDiag2 0 h2 0 1 = h2 := by
    intro h2
    show 0 * 0 * 0 + h2 * 1 * 1 = h2
    rw [zzero_mul, zzero_mul, zzero_add, zmul_one, zmul_one]
  refine ⟨(K * a) * (K * a) + 1, ?_, ?_, ?_⟩
  · exact zpos_add_of_nonneg_of_pos (zsq_nonneg _) int_ordCommRing_one_pos
  · rw [hval]
    apply zlt_of_pos_diff
    have heq : ((K * a) * (K * a) + 1) - K * a = (K * a - 1) * (K * a) + 1 := by
      calc ((K * a) * (K * a) + 1) - K * a = ((K * a) * (K * a) + -(K * a)) + 1 := by
            rw [zsub_eq_add_neg, zadd_assoc, zadd_comm (1 : Int) (-(K * a)), ← zadd_assoc]
        _ = (K * a - 1) * (K * a) + 1 := by
            rw [zsub_mul, zone_mul, zsub_eq_add_neg]
    rw [heq]
    apply zpos_add_of_nonneg_of_pos
    · have hc := int_consecutive_nonneg (K * a - 1)
      rwa [sub_add_one] at hc
    · exact int_ordCommRing_one_pos
  · rw [hval]
    show (K * a) * (K * a) + 1 ≤ 0 + ((K * a) * (K * a) + 1) + 2 * a * 1
    rw [zzero_add]
    apply zle_add_of_nonneg_right
    have h2a : (0 : Int) ≤ 2 * a := by
      rw [ztwo_mul]
      exact znonneg_add (zle_of_lt ha) (zle_of_lt ha)
    exact znonneg_mul h2a (znonneg_ofNat 1)

theorem multipass_weighted_joint_dominance (k : Nat) (ws qs : List Nat) :
    nthD ws k * nthD qs k ≤ sumW ws qs := by
  induction k generalizing ws qs with
  | zero =>
      cases ws with
      | nil =>
          show (0 : Nat) * nthD qs 0 ≤ 0
          rw [Nat.zero_mul]
          exact Nat.le_refl 0
      | cons x xs =>
          cases qs with
          | nil =>
              show x * 0 ≤ 0
              rw [Nat.mul_zero]
              exact Nat.le_refl 0
          | cons q qs =>
              show x * q ≤ x * q + sumW xs qs
              exact nat_le_add_right' _ _
  | succ k ih =>
      cases ws with
      | nil =>
          show (0 : Nat) * nthD qs (k + 1) ≤ 0
          rw [Nat.zero_mul]
          exact Nat.le_refl 0
      | cons x xs =>
          cases qs with
          | nil =>
              show x * 0 ≤ 0
              rw [Nat.mul_zero]
              exact Nat.le_refl 0
          | cons q qs =>
              show nthD xs k * nthD qs k ≤ x * q + sumW xs qs
              exact Nat.le_trans (ih xs qs) (nat_le_add_left' _ _)

theorem multipass_uniform_minimax (m : Nat) (ws : List Nat) (h : ∀ x ∈ ws, m ≤ x) :
    ws.length * m ≤ sumNat ws := by
  induction ws with
  | nil =>
      show (0 : Nat) * m ≤ 0
      rw [Nat.zero_mul]
      exact Nat.le_refl 0
  | cons x xs ih =>
      have htail : ∀ y ∈ xs, m ≤ y := by
        intro y hy
        exact h y (List.Mem.tail x hy)
      have hih := ih htail
      have hxmem : x ∈ x :: xs := List.mem_cons_self
      have hx : m ≤ x := h x hxmem
      show (xs.length + 1) * m ≤ x + sumNat xs
      rw [nat_add_mul_af, Nat.one_mul]
      calc xs.length * m + m ≤ sumNat xs + m := nat_add_le_add_af hih (Nat.le_refl m)
        _ ≤ sumNat xs + x := nat_add_le_add_af (Nat.le_refl _) hx
        _ = x + sumNat xs := Nat.add_comm _ _

/-! ## Part III: Exact finite-mixture depth decomposition (DMO Jensen gap) -/

def prodNat : List Nat → Nat
  | [] => 1
  | x :: xs => x * prodNat xs

def allPos : List Nat → Prop
  | [] => True
  | x :: xs => 0 < x ∧ allPos xs

def allEqTo (v : Nat) : List Nat → Prop
  | [] => True
  | x :: xs => x = v ∧ allEqTo v xs

def allEq : List Nat → Prop
  | [] => True
  | x :: xs => allEqTo x xs

def totalWeight : List (Nat × Nat) → Nat
  | [] => 0
  | (w, _) :: ps => w + totalWeight ps

def weightedSum : List (Nat × Nat) → Nat
  | [] => 0
  | (w, p) :: ps => w * p + weightedSum ps

def weightedProd : List (Nat × Nat) → Nat
  | [] => 1
  | (w, p) :: ps => p ^ w * weightedProd ps

def klNum (S : Nat) : List (Nat × Nat) → Nat
  | [] => 1
  | (w, _) :: ps => S ^ w * klNum S ps

def klDen (W : Nat) : List (Nat × Nat) → Nat
  | [] => 1
  | (w, p) :: ps => (W * p) ^ w * klDen W ps

def expandWeighted : List (Nat × Nat) → List Nat
  | [] => []
  | (w, p) :: ps => List.replicate w p ++ expandWeighted ps

def allWeightsPos : List (Nat × Nat) → Prop
  | [] => True
  | (w, _) :: ps => 0 < w ∧ allWeightsPos ps

def allPairsPos : List (Nat × Nat) → Prop
  | [] => True
  | (w, p) :: ps => 0 < w ∧ 0 < p ∧ allPairsPos ps

def allLikelihoodsEqTo (v : Nat) : List (Nat × Nat) → Prop
  | [] => True
  | (_, p) :: ps => p = v ∧ allLikelihoodsEqTo v ps

def allLikelihoodsEq : List (Nat × Nat) → Prop
  | [] => True
  | (_, p) :: ps => allLikelihoodsEqTo p ps

def posteriorNum (w p : Nat) : Nat := w * p

private theorem ofNat_add' (a b : Nat) : Int.ofNat (a + b) = Int.ofNat a + Int.ofNat b := by
  rw [d_add_ofNat, d_pos]

private theorem nat_le_of_ofNat_le {a b : Nat} (h : Int.ofNat a ≤ Int.ofNat b) : a ≤ b := by
  rcases zle_elim h with ⟨k, hk⟩
  have heq : Int.ofNat b = Int.ofNat (a + k) := by
    calc Int.ofNat b = Int.ofNat a + (Int.ofNat b - Int.ofNat a) := by
          rw [zsub_eq_add_neg, zadd_comm (Int.ofNat b) (-Int.ofNat a),
            ← zadd_assoc, zadd_neg_self, zzero_add]
      _ = Int.ofNat a + Int.ofNat k := by rw [hk]
      _ = Int.ofNat (a + k) := (ofNat_add' a k).symm
  have hb : b = a + k := Int.ofNat.inj heq
  rw [hb]
  exact nat_le_add_right' a k

private theorem nat_lt_of_ofNat_lt {a b : Nat} (h : Int.ofNat a < Int.ofNat b) : a < b := by
  rcases zlt_elim h with ⟨k, hk⟩
  have h1 : Int.ofNat a + 1 = Int.ofNat (a + 1) := (ofNat_add' a 1).symm
  have heq : Int.ofNat b = Int.ofNat ((a + 1) + k) := by
    calc Int.ofNat b = Int.ofNat (a + 1) + (Int.ofNat b - Int.ofNat (a + 1)) := by
          rw [zsub_eq_add_neg, zadd_comm (Int.ofNat b) (-Int.ofNat (a + 1)),
            ← zadd_assoc, zadd_neg_self, zzero_add]
      _ = Int.ofNat (a + 1) + Int.ofNat k := by rw [← h1, hk]
      _ = Int.ofNat ((a + 1) + k) := (ofNat_add' (a + 1) k).symm
  have hb : b = (a + 1) + k := Int.ofNat.inj heq
  rw [hb]
  exact nat_le_add_right' (a + 1) k

private theorem nat_pow_mul_af (a b k : Nat) : (a * b) ^ k = a ^ k * b ^ k := by
  induction k with
  | zero =>
      rw [nat_pow_zero_af, nat_pow_zero_af, nat_pow_zero_af, Nat.mul_one]
  | succ k ih =>
      rw [nat_pow_succ_af, nat_pow_succ_af, nat_pow_succ_af, ih]
      calc (a ^ k * b ^ k) * (a * b) = a ^ k * (b ^ k * (a * b)) := nat_mul_assoc_af _ _ _
        _ = a ^ k * ((b ^ k * a) * b) := by rw [← nat_mul_assoc_af (b ^ k) a b]
        _ = a ^ k * ((a * b ^ k) * b) := by rw [Nat.mul_comm (b ^ k) a]
        _ = a ^ k * (a * (b ^ k * b)) := by rw [nat_mul_assoc_af a (b ^ k) b]
        _ = (a ^ k * a) * (b ^ k * b) := (nat_mul_assoc_af (a ^ k) a (b ^ k * b)).symm

private theorem nat_pow_add_af (a m n : Nat) : a ^ (m + n) = a ^ m * a ^ n := by
  induction n with
  | zero =>
      rw [Nat.add_zero, nat_pow_zero_af, Nat.mul_one]
  | succ n ih =>
      rw [Nat.add_succ, nat_pow_succ_af, nat_pow_succ_af, ih, nat_mul_assoc_af]

private theorem nat_pow_pos_af {a : Nat} (ha : 0 < a) (k : Nat) : 0 < a ^ k := by
  induction k with
  | zero => exact Nat.succ_pos 0
  | succ k ih =>
      rw [nat_pow_succ_af]
      exact Nat.mul_pos ih ha

private theorem nat_le_of_mul_le_mul_left_pos_af {c a b : Nat} (hc : 0 < c) (h : c * a ≤ c * b) :
    a ≤ b := by
  rw [Nat.mul_comm c a, Nat.mul_comm c b] at h
  exact nat_le_of_mul_le_mul_right_pos_af hc h

private theorem nat_eq_of_mul_eq_mul_left_pos_af {c a b : Nat} (hc : 0 < c) (h : c * a = c * b) :
    a = b := by
  have h1 : a ≤ b := nat_le_of_mul_le_mul_left_pos_af hc (by rw [h]; exact Nat.le_refl _)
  have h2 : b ≤ a := nat_le_of_mul_le_mul_left_pos_af hc (by rw [h]; exact Nat.le_refl _)
  exact Nat.le_antisymm h1 h2

private theorem nat_mul_lt_mul_left_af {c a b : Nat} (hc : 0 < c) (h : a < b) : c * a < c * b := by
  rw [Nat.mul_comm c a, Nat.mul_comm c b]
  exact nat_mul_lt_mul_right_af h hc

private theorem nat_pow_one_af (a : Nat) : a ^ 1 = a := by
  rw [nat_pow_succ_af, nat_pow_zero_af, Nat.one_mul]

private theorem bernoulli_amgm_step_setup (m x S : Nat) :
    Int.ofNat ((m + 2) * S) + (Int.ofNat ((m + 1) * x) - Int.ofNat S) =
      Int.ofNat ((m + 1) * (x + S)) ∧
    Int.ofNat ((m + 2) * S) + Int.ofNat (m + 2) * (Int.ofNat ((m + 1) * x) - Int.ofNat S) =
      Int.ofNat ((m + 2) * ((m + 1) * x)) := by
  have ha_split : Int.ofNat ((m + 2) * S) = Int.ofNat ((m + 1) * S) + Int.ofNat S := by
    have hnat : (m + 2) * S = (m + 1) * S + S := by
      rw [Nat.succ_mul]
    rw [hnat, ofNat_add']
  constructor
  · rw [ha_split, zsub_eq_add_neg, zadd_assoc,
      zadd_comm (Int.ofNat S) (Int.ofNat ((m + 1) * x) + -Int.ofNat S),
      zadd_assoc, zadd_comm (-Int.ofNat S) (Int.ofNat S), zadd_neg_self, zadd_zero,
      ← ofNat_add', Nat.add_comm ((m + 1) * S) ((m + 1) * x), ← Nat.mul_add]
  · rw [zmul_sub, ← ofNat_mul' (m + 2) S, ← ofNat_mul' (m + 2) ((m + 1) * x),
      zsub_eq_add_neg, zadd_comm (Int.ofNat ((m + 2) * ((m + 1) * x))) (-Int.ofNat ((m + 2) * S)),
      ← zadd_assoc, zadd_neg_self, zzero_add]

private theorem amgm_bernoulli_step_lhs_eq (m x S : Nat) :
    ipow (Int.ofNat ((m + 2) * S)) (m + 1) * Int.ofNat ((m + 2) * ((m + 1) * x)) =
      Int.ofNat ((m + 1) * ((m + 2) ^ (m + 2) * x * S ^ (m + 1))) := by
  rw [ipow_ofNat, ← ofNat_mul']
  congr 1
  rw [nat_pow_mul_af (m + 2) S (m + 1)]
  calc ((m + 2) ^ (m + 1) * S ^ (m + 1)) * ((m + 2) * ((m + 1) * x))
      = (m + 2) ^ (m + 1) * (S ^ (m + 1) * ((m + 2) * ((m + 1) * x))) := nat_mul_assoc_af _ _ _
    _ = (m + 2) ^ (m + 1) * ((m + 2) * (S ^ (m + 1) * ((m + 1) * x))) := by
        rw [← nat_mul_assoc_af (S ^ (m + 1)) (m + 2) ((m + 1) * x),
          Nat.mul_comm (S ^ (m + 1)) (m + 2), nat_mul_assoc_af (m + 2)]
    _ = ((m + 2) ^ (m + 1) * (m + 2)) * (S ^ (m + 1) * ((m + 1) * x)) := (nat_mul_assoc_af _ _ _).symm
    _ = (m + 2) ^ (m + 2) * ((m + 1) * (x * S ^ (m + 1))) := by
        rw [← nat_pow_succ_af (m + 2) (m + 1), Nat.mul_comm (S ^ (m + 1)) ((m + 1) * x),
          nat_mul_assoc_af (m + 1) x (S ^ (m + 1))]
    _ = (m + 1) * ((m + 2) ^ (m + 2) * x * S ^ (m + 1)) := by
        rw [← nat_mul_assoc_af ((m + 2) ^ (m + 2)) (m + 1) (x * S ^ (m + 1)),
          Nat.mul_comm ((m + 2) ^ (m + 2)) (m + 1),
          nat_mul_assoc_af (m + 1) ((m + 2) ^ (m + 2)) (x * S ^ (m + 1)),
          ← nat_mul_assoc_af ((m + 2) ^ (m + 2)) x (S ^ (m + 1))]

private theorem amgm_bernoulli_step_rhs_eq (m x S : Nat) :
    ipow (Int.ofNat ((m + 1) * (x + S))) (m + 2) =
      Int.ofNat ((m + 1) * ((m + 1) ^ (m + 1) * (x + S) ^ (m + 2))) := by
  rw [ipow_ofNat]
  congr 1
  rw [nat_pow_mul_af (m + 1) (x + S) (m + 2), nat_pow_succ_af (m + 1) (m + 1),
    Nat.mul_comm ((m + 1) ^ (m + 1)) (m + 1), nat_mul_assoc_af]

private theorem amgm_bernoulli_step_nat (m x S : Nat) :
    (m + 2) ^ (m + 2) * x * S ^ (m + 1) ≤ (m + 1) ^ (m + 1) * (x + S) ^ (m + 2) := by
  have hsetup := bernoulli_amgm_step_setup m x S
  have hbern := bernoulli_int_ge (Int.ofNat ((m + 2) * S))
    (Int.ofNat ((m + 1) * x) - Int.ofNat S)
    (znonneg_ofNat _) (by rw [hsetup.1]; exact znonneg_ofNat _) (m + 1)
  rw [hsetup.1, hsetup.2, amgm_bernoulli_step_lhs_eq, amgm_bernoulli_step_rhs_eq] at hbern
  exact nat_le_of_mul_le_mul_left_pos_af (Nat.succ_pos m) (nat_le_of_ofNat_le hbern)

private theorem amgm_bernoulli_step_eq_imp (m x S : Nat) (hS : 0 < S)
    (heq : (m + 2) ^ (m + 2) * x * S ^ (m + 1) = (m + 1) ^ (m + 1) * (x + S) ^ (m + 2)) :
    (m + 1) * x = S := by
  have hsetup := bernoulli_amgm_step_setup m x S
  have ha_pos : (0 : Int) < Int.ofNat ((m + 2) * S) :=
    ofNat_pos_of_pos (Nat.mul_pos (Nat.succ_pos (m + 1)) hS)
  have hab_nn : (0 : Int) ≤ Int.ofNat ((m + 2) * S) + (Int.ofNat ((m + 1) * x) - Int.ofNat S) := by
    rw [hsetup.1]; exact znonneg_ofNat _
  have hbe : ipow (Int.ofNat ((m + 2) * S)) (m + 1) *
      (Int.ofNat ((m + 2) * S) + Int.ofNat (m + 2) * (Int.ofNat ((m + 1) * x) - Int.ofNat S)) =
      ipow (Int.ofNat ((m + 2) * S) + (Int.ofNat ((m + 1) * x) - Int.ofNat S)) (m + 2) := by
    rw [hsetup.1, hsetup.2, amgm_bernoulli_step_lhs_eq, amgm_bernoulli_step_rhs_eq, heq]
  have hb0 : Int.ofNat ((m + 1) * x) - Int.ofNat S = 0 :=
    (bernoulli_eq_iff (Int.ofNat ((m + 2) * S))
      (Int.ofNat ((m + 1) * x) - Int.ofNat S) ha_pos hab_nn m).mp hbe
  have hof : Int.ofNat ((m + 1) * x) = Int.ofNat S := by
    calc Int.ofNat ((m + 1) * x) = (Int.ofNat ((m + 1) * x) - Int.ofNat S) + Int.ofNat S := by
          rw [zsub_eq_add_neg, zadd_assoc, zneg_add_self, zadd_zero]
      _ = 0 + Int.ofNat S := by rw [hb0]
      _ = Int.ofNat S := zzero_add _
  exact Int.ofNat.inj hof

private theorem sumNat_pos_of_allPos : ∀ {xs : List Nat}, xs ≠ [] → allPos xs → 0 < sumNat xs
  | [], hne, _ => False.elim (hne rfl)
  | x :: xs, _, ⟨hx, _⟩ => by
      show 0 < x + sumNat xs
      exact Nat.lt_of_lt_of_le hx (nat_le_add_right' x (sumNat xs))

private theorem sumNat_allEqTo (v : Nat) : ∀ xs : List Nat, allEqTo v xs → sumNat xs = xs.length * v
  | [], _ => by
      show 0 = 0 * v
      rw [Nat.zero_mul]
  | x :: xs, ⟨hxv, hxs⟩ => by
      have ih := sumNat_allEqTo v xs hxs
      show x + sumNat xs = (xs.length + 1) * v
      rw [hxv, ih, nat_add_mul_af, Nat.one_mul, Nat.add_comm]

private theorem prodNat_allEqTo (v : Nat) : ∀ xs : List Nat, allEqTo v xs → prodNat xs = v ^ xs.length
  | [], _ => rfl
  | x :: xs, ⟨hxv, hxs⟩ => by
      have ih := prodNat_allEqTo v xs hxs
      show x * prodNat xs = v ^ (xs.length + 1)
      rw [hxv, ih, nat_pow_succ_af, Nat.mul_comm]

theorem amgm_nat : ∀ xs : List Nat, xs.length ^ xs.length * prodNat xs ≤ (sumNat xs) ^ xs.length
  | [] => Nat.le_refl 1
  | [x] => by
      show 1 ^ 1 * (x * 1) ≤ (x + 0) ^ 1
      rw [nat_pow_one_af, nat_pow_one_af, Nat.one_mul, Nat.mul_one, Nat.add_zero]
      exact Nat.le_refl x
  | x :: y :: zs => by
      have ih : (zs.length + 1) ^ (zs.length + 1) * prodNat (y :: zs) ≤
          (sumNat (y :: zs)) ^ (zs.length + 1) := amgm_nat (y :: zs)
      let ys := y :: zs
      let m := zs.length
      show (m + 2) ^ (m + 2) * (x * prodNat ys) ≤ (x + sumNat ys) ^ (m + 2)
      have hstep1 : (m + 1) ^ (m + 1) * ((m + 2) ^ (m + 2) * (x * prodNat ys)) ≤
          (m + 2) ^ (m + 2) * x * (sumNat ys) ^ (m + 1) := by
        have hre : (m + 1) ^ (m + 1) * ((m + 2) ^ (m + 2) * (x * prodNat ys)) =
            ((m + 2) ^ (m + 2) * x) * ((m + 1) ^ (m + 1) * prodNat ys) := by
          calc (m + 1) ^ (m + 1) * ((m + 2) ^ (m + 2) * (x * prodNat ys))
              = ((m + 1) ^ (m + 1) * ((m + 2) ^ (m + 2) * x)) * prodNat ys := by
                  rw [← nat_mul_assoc_af ((m + 2) ^ (m + 2)) x (prodNat ys),
                    ← nat_mul_assoc_af ((m + 1) ^ (m + 1))]
            _ = (((m + 2) ^ (m + 2) * x) * (m + 1) ^ (m + 1)) * prodNat ys := by
                  rw [Nat.mul_comm ((m + 1) ^ (m + 1))]
            _ = ((m + 2) ^ (m + 2) * x) * ((m + 1) ^ (m + 1) * prodNat ys) := nat_mul_assoc_af _ _ _
        rw [hre]
        exact nat_mul_le_mul_left_af ((m + 2) ^ (m + 2) * x) ih
      have hstep2 := amgm_bernoulli_step_nat m x (sumNat ys)
      have hcomb := Nat.le_trans hstep1 hstep2
      exact nat_le_of_mul_le_mul_left_pos_af (nat_pow_pos_af (Nat.succ_pos m) (m + 1)) hcomb

theorem amgm_eq_iff_all_eq : ∀ xs : List Nat, allPos xs →
    (xs.length ^ xs.length * prodNat xs = (sumNat xs) ^ xs.length ↔ allEq xs)
  | [], _ => ⟨fun _ => trivial, fun _ => rfl⟩
  | [x], _ => by
      constructor
      · intro _; exact trivial
      · intro _
        show 1 ^ 1 * (x * 1) = (x + 0) ^ 1
        rw [nat_pow_one_af, nat_pow_one_af, Nat.one_mul, Nat.mul_one, Nat.add_zero]
  | x :: y :: zs, ⟨hx, hy, hzs⟩ => by
      let ys := y :: zs
      let m := zs.length
      have hpos_ys : allPos ys := ⟨hy, hzs⟩
      have ih : ((m + 1) ^ (m + 1) * prodNat ys = (sumNat ys) ^ (m + 1) ↔ allEq ys) :=
        amgm_eq_iff_all_eq ys hpos_ys
      constructor
      · intro heq
        have heq' : (m + 2) ^ (m + 2) * (x * prodNat ys) = (x + sumNat ys) ^ (m + 2) := heq
        have hA : (m + 1) ^ (m + 1) * ((m + 2) ^ (m + 2) * (x * prodNat ys)) =
            ((m + 2) ^ (m + 2) * x) * ((m + 1) ^ (m + 1) * prodNat ys) := by
          calc (m + 1) ^ (m + 1) * ((m + 2) ^ (m + 2) * (x * prodNat ys))
              = ((m + 1) ^ (m + 1) * ((m + 2) ^ (m + 2) * x)) * prodNat ys := by
                  rw [← nat_mul_assoc_af ((m + 2) ^ (m + 2)) x (prodNat ys),
                    ← nat_mul_assoc_af ((m + 1) ^ (m + 1))]
            _ = (((m + 2) ^ (m + 2) * x) * (m + 1) ^ (m + 1)) * prodNat ys := by
                  rw [Nat.mul_comm ((m + 1) ^ (m + 1))]
            _ = ((m + 2) ^ (m + 2) * x) * ((m + 1) ^ (m + 1) * prodNat ys) := nat_mul_assoc_af _ _ _
        have hle1 : ((m + 2) ^ (m + 2) * x) * ((m + 1) ^ (m + 1) * prodNat ys) ≤
            (m + 2) ^ (m + 2) * x * (sumNat ys) ^ (m + 1) :=
          nat_mul_le_mul_left_af ((m + 2) ^ (m + 2) * x) (amgm_nat ys)
        have hle2 := amgm_bernoulli_step_nat m x (sumNat ys)
        have heqAC : ((m + 2) ^ (m + 2) * x) * ((m + 1) ^ (m + 1) * prodNat ys) =
            (m + 1) ^ (m + 1) * (x + sumNat ys) ^ (m + 2) := by
          rw [← hA]
          exact congrArg ((m + 1) ^ (m + 1) * ·) heq'
        have heqAB : ((m + 2) ^ (m + 2) * x) * ((m + 1) ^ (m + 1) * prodNat ys) =
            (m + 2) ^ (m + 2) * x * (sumNat ys) ^ (m + 1) :=
          Nat.le_antisymm hle1 (by rw [heqAC]; exact hle2)
        have heqBC : (m + 2) ^ (m + 2) * x * (sumNat ys) ^ (m + 1) =
            (m + 1) ^ (m + 1) * (x + sumNat ys) ^ (m + 2) := by
          rw [← heqAB, heqAC]
        have hfac_pos : 0 < (m + 2) ^ (m + 2) * x :=
          Nat.mul_pos (nat_pow_pos_af (Nat.succ_pos (m + 1)) (m + 2)) hx
        have hys_eq : (m + 1) ^ (m + 1) * prodNat ys = (sumNat ys) ^ (m + 1) :=
          nat_eq_of_mul_eq_mul_left_pos_af hfac_pos heqAB
        have hall_ys : allEq ys := ih.mp hys_eq
        have hS_pos : 0 < sumNat ys :=
          show 0 < sumNat (y :: zs) from sumNat_pos_of_allPos (fun h => by cases h) hpos_ys
        have hnx : (m + 1) * x = sumNat ys := amgm_bernoulli_step_eq_imp m x (sumNat ys) hS_pos heqBC
        have hS_eq : sumNat ys = (m + 1) * y := sumNat_allEqTo y ys ⟨rfl, hall_ys⟩
        have hxy : x = y := nat_eq_of_mul_eq_mul_left_pos_af (Nat.succ_pos m) (by rw [hnx, hS_eq])
        show y = x ∧ allEqTo x zs
        rw [hxy]
        exact ⟨rfl, hall_ys⟩
      · intro hall
        have hall' : allEqTo x (x :: ys) := ⟨rfl, hall⟩
        have hsum := sumNat_allEqTo x (x :: ys) hall'
        have hprod := prodNat_allEqTo x (x :: ys) hall'
        rw [hsum, hprod, nat_pow_mul_af]

theorem amgm_strict_of_distinct (xs : List Nat) (hpos : allPos xs) (hneq : ¬ allEq xs) :
    xs.length ^ xs.length * prodNat xs < (sumNat xs) ^ xs.length := by
  have hle := amgm_nat xs
  cases nat_lt_or_ge_af (xs.length ^ xs.length * prodNat xs) ((sumNat xs) ^ xs.length) with
  | inl hlt => exact hlt
  | inr hge =>
      have heq := Nat.le_antisymm hle hge
      exact False.elim (hneq ((amgm_eq_iff_all_eq xs hpos).mp heq))

/-! ### Exact algebraic DMO identities and weighted AM-GM -/

theorem posterior_sum_eq_mix (ps : List (Nat × Nat)) :
    sumNat (ps.map (fun wp => posteriorNum wp.1 wp.2)) = weightedSum ps := by
  induction ps with
  | nil => rfl
  | cons wp rest ih =>
      cases wp with
      | mk w p =>
          show posteriorNum w p + sumNat (rest.map (fun x => posteriorNum x.1 x.2)) =
            w * p + weightedSum rest
          rw [ih]
          rfl

theorem posterior_ratio_identity (w p W S : Nat) :
    (w * S) * (W * p) = (W * posteriorNum w p) * S := by
  unfold posteriorNum
  calc (w * S) * (W * p) = w * (S * (W * p)) := nat_mul_assoc_af w S (W * p)
    _ = w * ((W * p) * S) := by rw [Nat.mul_comm S (W * p)]
    _ = (w * (W * p)) * S := (nat_mul_assoc_af w (W * p) S).symm
    _ = ((W * w) * p) * S := by
        rw [← nat_mul_assoc_af w W p, Nat.mul_comm w W]
    _ = (W * (w * p)) * S := by rw [nat_mul_assoc_af W w p]

theorem posterior_cross_ratio_identity (w1 p1 w2 p2 : Nat) :
    (posteriorNum w1 p1 * w2) * p2 = (posteriorNum w2 p2 * w1) * p1 := by
  unfold posteriorNum
  calc ((w1 * p1) * w2) * p2 = (w1 * p1) * (w2 * p2) := nat_mul_assoc_af _ _ _
    _ = (w2 * p2) * (w1 * p1) := Nat.mul_comm _ _
    _ = ((w2 * p2) * w1) * p1 := (nat_mul_assoc_af _ _ _).symm

theorem kl_product_jensen_identity (S W : Nat) (ps : List (Nat × Nat)) :
    klNum S ps = S ^ totalWeight ps ∧
    klDen W ps = W ^ totalWeight ps * weightedProd ps := by
  induction ps with
  | nil =>
      constructor
      · rfl
      · show 1 = W ^ 0 * 1
        rw [nat_pow_zero_af, Nat.one_mul]
  | cons wp rest ih =>
      cases wp with
      | mk w p =>
          constructor
          · show S ^ w * klNum S rest = S ^ (w + totalWeight rest)
            rw [ih.1, nat_pow_add_af]
          · show (W * p) ^ w * klDen W rest = W ^ (w + totalWeight rest) * (p ^ w * weightedProd rest)
            rw [ih.2, nat_pow_mul_af W p w, nat_pow_add_af W w (totalWeight rest)]
            calc (W ^ w * p ^ w) * (W ^ totalWeight rest * weightedProd rest)
                = W ^ w * (p ^ w * (W ^ totalWeight rest * weightedProd rest)) := nat_mul_assoc_af _ _ _
              _ = W ^ w * ((p ^ w * W ^ totalWeight rest) * weightedProd rest) := by
                  rw [← nat_mul_assoc_af (p ^ w)]
              _ = W ^ w * ((W ^ totalWeight rest * p ^ w) * weightedProd rest) := by
                  rw [Nat.mul_comm (p ^ w) (W ^ totalWeight rest)]
              _ = W ^ w * (W ^ totalWeight rest * (p ^ w * weightedProd rest)) := by
                  rw [nat_mul_assoc_af (W ^ totalWeight rest)]
              _ = (W ^ w * W ^ totalWeight rest) * (p ^ w * weightedProd rest) := (nat_mul_assoc_af _ _ _).symm

private theorem list_len_append (xs ys : List Nat) : (xs ++ ys).length = xs.length + ys.length := by
  induction xs with
  | nil =>
      show ys.length = 0 + ys.length
      rw [Nat.zero_add]
  | cons x xs ih =>
      show (xs ++ ys).length + 1 = (xs.length + 1) + ys.length
      rw [ih, Nat.add_assoc, Nat.add_comm ys.length 1, ← Nat.add_assoc]

private theorem sumNat_append (xs ys : List Nat) : sumNat (xs ++ ys) = sumNat xs + sumNat ys := by
  induction xs with
  | nil =>
      show sumNat ys = 0 + sumNat ys
      rw [Nat.zero_add]
  | cons x xs ih =>
      show x + sumNat (xs ++ ys) = (x + sumNat xs) + sumNat ys
      rw [ih, Nat.add_assoc]

private theorem prodNat_append (xs ys : List Nat) : prodNat (xs ++ ys) = prodNat xs * prodNat ys := by
  induction xs with
  | nil =>
      show prodNat ys = 1 * prodNat ys
      rw [Nat.one_mul]
  | cons x xs ih =>
      show x * prodNat (xs ++ ys) = (x * prodNat xs) * prodNat ys
      rw [ih, nat_mul_assoc_af]

private theorem len_replicate (w p : Nat) : (List.replicate w p).length = w := by
  induction w with
  | zero => rfl
  | succ w ih =>
      show (List.replicate w p).length + 1 = w + 1
      rw [ih]

private theorem sumNat_replicate (w p : Nat) : sumNat (List.replicate w p) = w * p := by
  induction w with
  | zero =>
      show 0 = 0 * p
      rw [Nat.zero_mul]
  | succ w ih =>
      show p + sumNat (List.replicate w p) = (w + 1) * p
      rw [ih, Nat.succ_mul, Nat.add_comm]

private theorem prodNat_replicate (w p : Nat) : prodNat (List.replicate w p) = p ^ w := by
  induction w with
  | zero => rfl
  | succ w ih =>
      show p * prodNat (List.replicate w p) = p ^ (w + 1)
      rw [ih, nat_pow_succ_af, Nat.mul_comm]

private theorem expandWeighted_len (ps : List (Nat × Nat)) :
    (expandWeighted ps).length = totalWeight ps := by
  induction ps with
  | nil => rfl
  | cons wp rest ih =>
      cases wp with
      | mk w p =>
          show (List.replicate w p ++ expandWeighted rest).length = w + totalWeight rest
          rw [list_len_append, len_replicate, ih]

private theorem expandWeighted_sum (ps : List (Nat × Nat)) :
    sumNat (expandWeighted ps) = weightedSum ps := by
  induction ps with
  | nil => rfl
  | cons wp rest ih =>
      cases wp with
      | mk w p =>
          show sumNat (List.replicate w p ++ expandWeighted rest) = w * p + weightedSum rest
          rw [sumNat_append, sumNat_replicate, ih]

private theorem expandWeighted_prod (ps : List (Nat × Nat)) :
    prodNat (expandWeighted ps) = weightedProd ps := by
  induction ps with
  | nil => rfl
  | cons wp rest ih =>
      cases wp with
      | mk w p =>
          show prodNat (List.replicate w p ++ expandWeighted rest) = p ^ w * weightedProd rest
          rw [prodNat_append, prodNat_replicate, ih]

private theorem allPos_append {xs ys : List Nat} (hx : allPos xs) (hy : allPos ys) :
    allPos (xs ++ ys) := by
  induction xs with
  | nil => exact hy
  | cons x xs ih => exact ⟨hx.1, ih hx.2⟩

private theorem allPos_replicate {p : Nat} (hp : 0 < p) : ∀ w : Nat, allPos (List.replicate w p)
  | 0 => trivial
  | w + 1 => ⟨hp, allPos_replicate hp w⟩

private theorem allPos_expandWeighted {ps : List (Nat × Nat)} (h : allPairsPos ps) :
    allPos (expandWeighted ps) := by
  induction ps with
  | nil => trivial
  | cons wp rest ih =>
      cases wp with
      | mk w p => exact allPos_append (allPos_replicate h.2.1 w) (ih h.2.2)

private theorem allEqTo_append (v : Nat) (xs ys : List Nat) :
    allEqTo v (xs ++ ys) ↔ allEqTo v xs ∧ allEqTo v ys := by
  induction xs with
  | nil => exact ⟨fun h => ⟨trivial, h⟩, fun h => h.2⟩
  | cons x xs ih =>
      constructor
      · intro h
        have h2 := (ih).mp h.2
        exact ⟨⟨h.1, h2.1⟩, h2.2⟩
      · intro h
        exact ⟨h.1.1, (ih).mpr ⟨h.1.2, h.2⟩⟩

private theorem allEqTo_replicate_const (v p : Nat) (hpv : p = v) :
    ∀ w : Nat, allEqTo v (List.replicate w p)
  | 0 => trivial
  | w + 1 => ⟨hpv, allEqTo_replicate_const v p hpv w⟩

private theorem allEqTo_replicate_of_pos (v p : Nat) : ∀ {w : Nat}, 0 < w →
    (allEqTo v (List.replicate w p) ↔ p = v)
  | 0, hw => False.elim (Nat.lt_irrefl 0 hw)
  | w + 1, _ => ⟨fun h => h.1, fun hpv => ⟨hpv, allEqTo_replicate_const v p hpv w⟩⟩

private theorem allEqTo_expandWeighted (v : Nat) : ∀ {ps : List (Nat × Nat)}, allWeightsPos ps →
    (allEqTo v (expandWeighted ps) ↔ allLikelihoodsEqTo v ps)
  | [], _ => ⟨fun _ => trivial, fun _ => trivial⟩
  | (w, p) :: rest, ⟨hw, hrest⟩ => by
      show allEqTo v (List.replicate w p ++ expandWeighted rest) ↔ p = v ∧ allLikelihoodsEqTo v rest
      have happ := allEqTo_append v (List.replicate w p) (expandWeighted rest)
      have hrep := allEqTo_replicate_of_pos v p hw
      have hrec := allEqTo_expandWeighted v hrest
      exact ⟨fun h =>
        let h1 := happ.mp h
        ⟨hrep.mp h1.1, hrec.mp h1.2⟩,
        fun h => happ.mpr ⟨hrep.mpr h.1, hrec.mpr h.2⟩⟩

private theorem allWeightsPos_of_allPairsPos : ∀ {ps : List (Nat × Nat)}, allPairsPos ps → allWeightsPos ps
  | [], _ => trivial
  | (_, _) :: _rest, ⟨hw, _, hrest⟩ => ⟨hw, allWeightsPos_of_allPairsPos hrest⟩

private theorem allEq_expandWeighted : ∀ {ps : List (Nat × Nat)}, allWeightsPos ps →
    (allEq (expandWeighted ps) ↔ allLikelihoodsEq ps)
  | [], _ => ⟨fun _ => trivial, fun _ => trivial⟩
  | (0, _) :: _, ⟨hw, _⟩ => False.elim (Nat.lt_irrefl 0 hw)
  | (w + 1, p) :: rest, ⟨_, hrest⟩ => by
      show allEqTo p (List.replicate w p ++ expandWeighted rest) ↔ allLikelihoodsEqTo p rest
      have happ := allEqTo_append p (List.replicate w p) (expandWeighted rest)
      have hrec := allEqTo_expandWeighted p hrest
      exact ⟨fun h => hrec.mp (happ.mp h).2,
        fun h => happ.mpr ⟨allEqTo_replicate_const p p rfl w, hrec.mpr h⟩⟩

theorem dmo_weighted_jensen_nonneg (ps : List (Nat × Nat)) :
    totalWeight ps ^ totalWeight ps * weightedProd ps ≤ (weightedSum ps) ^ totalWeight ps := by
  have h := amgm_nat (expandWeighted ps)
  rw [expandWeighted_len, expandWeighted_prod, expandWeighted_sum] at h
  exact h

theorem dmo_weighted_jensen_eq_iff_const (ps : List (Nat × Nat)) (hpos : allPairsPos ps) :
    (totalWeight ps ^ totalWeight ps * weightedProd ps = (weightedSum ps) ^ totalWeight ps ↔
      allLikelihoodsEq ps) := by
  have h := amgm_eq_iff_all_eq (expandWeighted ps) (allPos_expandWeighted hpos)
  rw [expandWeighted_len, expandWeighted_prod, expandWeighted_sum] at h
  have h2 := allEq_expandWeighted (allWeightsPos_of_allPairsPos hpos)
  exact ⟨fun heq => h2.mp (h.mp heq), fun hall => h.mpr (h2.mpr hall)⟩

theorem dmo_weighted_jensen_strict_of_specialization (ps : List (Nat × Nat))
    (hpos : allPairsPos ps) (hspec : ¬ allLikelihoodsEq ps) :
    totalWeight ps ^ totalWeight ps * weightedProd ps < (weightedSum ps) ^ totalWeight ps := by
  have hle := dmo_weighted_jensen_nonneg ps
  cases nat_lt_or_ge_af (totalWeight ps ^ totalWeight ps * weightedProd ps)
      ((weightedSum ps) ^ totalWeight ps) with
  | inl hlt => exact hlt
  | inr hge =>
      have heq := Nat.le_antisymm hle hge
      exact False.elim (hspec ((dmo_weighted_jensen_eq_iff_const ps hpos).mp heq))

theorem dmo_two_depth_exact_gap_sq (p1 p2 : Int) :
    (p1 + p2) * (p1 + p2) = 4 * (p1 * p2) + (p1 - p2) * (p1 - p2) := by
  have h1 : (p1 + p2) * (p1 + p2) = (p1 * p1 + p2 * p2) + 2 * (p1 * p2) := by
    calc (p1 + p2) * (p1 + p2) = (p1 * p1 + p1 * p2) + (p2 * p1 + p2 * p2) := by
          rw [zadd_mul, zmul_add, zmul_add]
      _ = (p1 * p1 + p2 * p2) + (p1 * p2 + p1 * p2) := by
          rw [zmul_comm p2 p1, zadd_outer_pair (p1 * p1) (p1 * p2) (p1 * p2) (p2 * p2)]
      _ = (p1 * p1 + p2 * p2) + 2 * (p1 * p2) := by rw [ztwo_mul]
  have h2 : (p1 - p2) * (p1 - p2) = (p1 * p1 + p2 * p2) - 2 * (p1 * p2) := by
    calc (p1 - p2) * (p1 - p2) = (p1 * p1 + -(p1 * p2)) + (-(p1 * p2) + p2 * p2) := by
          rw [zsub_mul, zmul_sub, zmul_sub, zmul_comm p2 p1, zsub_eq_add_neg, zsub_eq_add_neg,
            zsub_eq_add_neg, zneg_add, zneg_neg]
      _ = (p1 * p1 + p2 * p2) + (-(p1 * p2) + -(p1 * p2)) :=
          zadd_outer_pair (p1 * p1) (-(p1 * p2)) (-(p1 * p2)) (p2 * p2)
      _ = (p1 * p1 + p2 * p2) - 2 * (p1 * p2) := by
          rw [← zneg_add, ← ztwo_mul, zsub_eq_add_neg]
  have h4 : 4 * (p1 * p2) = 2 * (p1 * p2) + 2 * (p1 * p2) := by
    have hf : (4 : Int) = 2 + 2 := rfl
    rw [hf, zadd_mul]
  rw [h1, h2, h4, zsub_eq_add_neg, zadd_comm (2 * (p1 * p2) + 2 * (p1 * p2)) _,
    zadd_assoc (p1 * p1 + p2 * p2) (-(2 * (p1 * p2))),
    ← zadd_assoc (-(2 * (p1 * p2))) (2 * (p1 * p2)) (2 * (p1 * p2)),
    zneg_add_self, zzero_add]

theorem dmo_two_depth_strict_gap {p1 p2 : Int} (hne : p1 ≠ p2) :
    4 * (p1 * p2) < (p1 + p2) * (p1 + p2) := by
  have hdiff_ne : p1 - p2 ≠ 0 := by
    intro h0
    apply hne
    calc p1 = (p1 - p2) + p2 := by
          rw [zsub_eq_add_neg, zadd_assoc, zneg_add_self, zadd_zero]
      _ = 0 + p2 := by rw [h0]
      _ = p2 := zzero_add p2
  rw [dmo_two_depth_exact_gap_sq]
  exact zlt_of_pos_diff (by
    rw [zsub_eq_add_neg, zadd_comm (4 * (p1 * p2)) _, zadd_assoc, zadd_neg_self, zadd_zero]
    exact int_sq_pos hdiff_ne)

theorem dmo_sharp_collapse_witness :
    let ps : List (Nat × Nat) := [(1, 9), (1, 1)]
    totalWeight ps = 2 ∧
    weightedSum ps = 10 ∧
    totalWeight ps ^ totalWeight ps * weightedProd ps = 36 ∧
    (weightedSum ps) ^ totalWeight ps = 100 ∧
    36 * 25 = 100 * 9 ∧
    totalWeight ps ^ totalWeight ps * weightedProd ps < (weightedSum ps) ^ totalWeight ps := by
  refine ⟨rfl, rfl, rfl, rfl, rfl, ?_⟩
  show 36 < 100
  exact nat_le_add_right' 37 63

theorem dmo_unbounded_specialization_penalty (R : Nat) :
    ∃ M : Nat, 0 < M ∧
      let ps : List (Nat × Nat) := [(1, M), (1, 1)]
      R * (totalWeight ps ^ totalWeight ps * weightedProd ps) < (weightedSum ps) ^ totalWeight ps := by
  refine ⟨4 * R + 1, Nat.succ_pos _, ?_⟩
  show R * (2 ^ 2 * ((4 * R + 1) ^ 1 * (1 ^ 1 * 1))) < ((1 * (4 * R + 1) + (1 * 1 + 0))) ^ 2
  have hL : R * (2 ^ 2 * ((4 * R + 1) ^ 1 * (1 ^ 1 * 1))) = 4 * R * (4 * R + 1) := by
    rw [nat_pow_one_af, nat_pow_one_af, Nat.mul_one, show (2 ^ 2 : Nat) = 4 from rfl,
      ← nat_mul_assoc_af R 4 (4 * R + 1), Nat.mul_comm R 4]
  have hR : ((1 * (4 * R + 1) + (1 * 1 + 0))) ^ 2 = (4 * R + 2) * (4 * R + 2) := by
    rw [Nat.one_mul, Nat.one_mul, Nat.add_zero, nat_pow_succ_af, nat_pow_one_af]
  rw [hL, hR]
  have h1 : 4 * R * (4 * R + 1) < (4 * R + 2) * (4 * R + 1) :=
    nat_mul_lt_mul_right_af (Nat.lt_of_lt_of_le (Nat.lt_succ_self (4 * R)) (Nat.le_succ (4 * R + 1)))
      (Nat.succ_pos _)
  have h2 : (4 * R + 2) * (4 * R + 1) ≤ (4 * R + 2) * (4 * R + 2) :=
    nat_mul_le_mul_left_af (4 * R + 2) (Nat.le_succ (4 * R + 1))
  exact Nat.lt_of_lt_of_le h1 h2

theorem coupled_tikhonov_dmo_certificate
    {β qH n lamH μ eDelta : Int}
    (hq : (0 : Int) ≤ qH) (hn : (0 : Int) ≤ n) (h1b : (0 : Int) ≤ 1 - β)
    (hlam : (0 : Int) ≤ lamH) (hβ : (0 : Int) ≤ β) (hμ : (0 : Int) ≤ μ)
    (hqH : qH ≤ lamH * n) (he : eDelta ≤ μ * tikhQ β qH n)
    (k : Nat) (ws qs : List Nat) (ps : List (Nat × Nat))
    (hpos : allPairsPos ps) (hspec : ¬ allLikelihoodsEq ps) :
    β * n ≤ tikhQ β qH n ∧
    eDelta ≤ μ * (((1 - β) * lamH + β) * n) ∧
    nthD ws k * nthD qs k ≤ sumW ws qs ∧
    totalWeight ps ^ totalWeight ps * weightedProd ps < (weightedSum ps) ^ totalWeight ps :=
  ⟨tikhonov_lowner_lower h1b hq,
   (whitened_rayleigh_bound hq hn h1b hlam hβ hμ hqH he).1,
   multipass_weighted_joint_dominance k ws qs,
   dmo_weighted_jensen_strict_of_specialization ps hpos hspec⟩

end TikhonovDmoCert
