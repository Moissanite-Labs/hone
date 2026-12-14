/-
  HoneX24CausalCert — Pure-Init Lean 4.36.0 Formal Certificates
  for the 24-Byte Strictly-Causal Budget Controller (src/honex_24b.h).

  Dependencies: Pure Init only (zero Mathlib, zero external packages).
  Axiom budget: axioms ⊆ {propext} (zero omega, zero Classical.choice,
  zero Quot.sound, zero sorry/axiom/admit/unsafe/native_decide).
-/

namespace HoneX24CausalCert

/-! ## 1. Fixed-Point Constants and 24-Byte Layout Specification -/

def scale32 : Int := 4294967296           -- 2^32
def scale16 : Int := 65536                -- 2^16
def mMaxQ32 : Int := 1099511627776        -- 256 * 2^32 (= 2^40)
def tauFloorQ32 : Int := 1073741824       -- 0.25 * 2^32 (= 2^30)
def driftMaxQ32 : Int := 4294967296       -- 1.0 * 2^32 (= 2^32)

def int64Min : Int := -9223372036854775808 -- -2^63
def int64Max : Int := 9223372036854775807  -- 2^63 - 1
def u64Mod : Nat := 18446744073709551616   -- 2^64
def i64Half : Nat := 9223372036854775808   -- 2^63

def slotBits : Nat := 64
def numSlots : Nat := 3
def stateBits : Nat := numSlots * slotBits
def stateBytes : Nat := stateBits / 8
def slidingW2048Bytes : Nat := 2048 * 4

def InInt64 (x : Int) : Prop :=
  int64Min ≤ x ∧ x ≤ int64Max

/-! ## Constructive Order & Ring Helpers (axioms ⊆ {propext}) -/

private theorem ite_true_eq {c : Prop} [Decidable c] {a b : α} (h : c) :
    (if c then a else b) = a := by
  split
  · rfl
  · contradiction

private theorem ite_false_eq {c : Prop} [Decidable c] {a b : α} (h : ¬c) :
    (if c then a else b) = b := by
  split
  · contradiction
  · rfl

private theorem int_neg_nonpos_of_nonneg {a : Int} (h : 0 ≤ a) : -a ≤ 0 := by
  have h1 := Int.neg_le_neg h
  rw [Int.neg_zero] at h1
  exact h1

private theorem int_add_le_add_left {a b : Int} (c : Int) (h : a ≤ b) : c + a ≤ c + b :=
  Int.add_le_add (Int.le_refl c) h

private theorem int_add_le_add_right {a b : Int} (c : Int) (h : a ≤ b) : a + c ≤ b + c :=
  Int.add_le_add h (Int.le_refl c)

private theorem int_sub_le_sub_right {a b : Int} (c : Int) (h : a ≤ b) : a - c ≤ b - c :=
  Int.sub_le_sub h (Int.le_refl c)

private theorem int_sub_le_sub_left {a b : Int} (c : Int) (h : a ≤ b) : c - b ≤ c - a :=
  Int.sub_le_sub (Int.le_refl c) h

private theorem int_sub_nonneg_of_le {a b : Int} (h : a ≤ b) : 0 ≤ b - a := by
  have h1 := int_sub_le_sub_right a h
  rw [Int.sub_self] at h1
  exact h1

private theorem int_le_of_sub_nonneg {a b : Int} (h : 0 ≤ b - a) : a ≤ b := by
  have h1 := int_add_le_add_right a h
  rw [Int.zero_add, Int.sub_add_cancel] at h1
  exact h1

private theorem int_sub_lt_of_pos {a d : Int} (hd : 0 < d) : a - d < a := by
  have h1 : 0 + (a - d) < d + (a - d) := Int.add_lt_add_right hd (a - d)
  rw [Int.zero_add, Int.add_comm d (a - d), Int.sub_add_cancel] at h1
  exact h1

private theorem int_sub_le_of_le_add {a b c : Int} (h : a ≤ b + c) : a - b ≤ c := by
  have h1 := int_sub_le_sub_right b h
  rw [Int.add_comm b c, Int.add_sub_cancel] at h1
  exact h1

private theorem int_le_sub_of_add_le {a b c : Int} (h : a + b ≤ c) : a ≤ c - b := by
  have h1 := int_sub_le_sub_right b h
  rw [Int.add_sub_cancel] at h1
  exact h1

private theorem int_neg_le_of_neg_le {a b : Int} (h : -a ≤ b) : -b ≤ a := by
  have h1 := Int.neg_le_neg h
  rw [Int.neg_neg] at h1
  exact h1

private theorem int_le_neg_of_le_neg {a b : Int} (h : a ≤ -b) : b ≤ -a := by
  have h1 := Int.neg_le_neg h
  rw [Int.neg_neg] at h1
  exact h1

private theorem int_sub_add_sub (a b c d : Int) : (a - b) + (c - d) = (a + c) - (b + d) := by
  rw [Int.sub_eq_add_neg, Int.sub_eq_add_neg, Int.sub_eq_add_neg, Int.neg_add]
  rw [Int.add_assoc a (-b) (c + -d), Int.add_comm (-b) (c + -d), Int.add_assoc c (-d) (-b)]
  rw [Int.add_comm (-d) (-b), ← Int.add_assoc a c (-b + -d)]

private theorem int_add_telescoping_le {d0 d1 d2 x1 x2 : Int}
    (h1 : x1 ≤ d1 - d0) (h2 : x2 ≤ d2 - d1) :
    x1 + x2 ≤ d2 - d0 := by
  have hsum := Int.add_le_add h1 h2
  have hcancel : (d1 - d0) + (d2 - d1) = d2 - d0 := by
    rw [Int.sub_eq_add_neg, Int.sub_eq_add_neg, Int.sub_eq_add_neg]
    rw [Int.add_comm d1 (-d0), Int.add_assoc (-d0) d1 (d2 + -d1)]
    rw [Int.add_comm d2 (-d1), ← Int.add_assoc d1 (-d1) d2, Int.add_right_neg, Int.zero_add]
    rw [Int.add_comm (-d0) d2]
  rw [hcancel] at hsum
  exact hsum

private theorem int_add_telescoping_eq {d0 d1 d2 x1 x2 : Int}
    (h1 : d1 - d0 = x1) (h2 : d2 - d1 = x2) :
    d2 - d0 = x1 + x2 := by
  have hcancel : (d1 - d0) + (d2 - d1) = d2 - d0 := by
    rw [Int.sub_eq_add_neg, Int.sub_eq_add_neg, Int.sub_eq_add_neg]
    rw [Int.add_comm d1 (-d0), Int.add_assoc (-d0) d1 (d2 + -d1)]
    rw [Int.add_comm d2 (-d1), ← Int.add_assoc d1 (-d1) d2, Int.add_right_neg, Int.zero_add]
    rw [Int.add_comm (-d0) d2]
  rw [← hcancel, h1, h2]

/-! ## 2. Exact 24-Byte Bit-Width Packing & Lossless Round-Trip Theorems -/

def pack192 (a b c : Nat) : Nat :=
  a + u64Mod * (b + u64Mod * c)

def unpack192 (w : Nat) : Nat × Nat × Nat :=
  (w % u64Mod, (w / u64Mod) % u64Mod, w / (u64Mod * u64Mod))

def encodeI64 (x : Int) : Nat :=
  if 0 ≤ x then x.toNat else (x + (u64Mod : Int)).toNat

def decodeI64 (u : Nat) : Int :=
  if u < i64Half then (u : Int) else (u : Int) - (u64Mod : Int)

theorem state_bits_eq_192 : stateBits = 192 := rfl

theorem state_bytes_eq_24 : stateBytes = 24 := rfl

theorem compression_ratio_w2048_exact :
    slidingW2048Bytes = 341 * stateBytes + 8 := rfl

theorem pack192_lt_pow192 (a b c : Nat)
    (ha : a < u64Mod) (hb : b < u64Mod) (hc : c < u64Mod) :
    pack192 a b c < 2 ^ 192 := by
  unfold pack192
  have hb1 : b + 1 ≤ u64Mod := hb
  have hc1 : c + 1 ≤ u64Mod := hc
  have hbc : b + u64Mod * c + 1 ≤ u64Mod * u64Mod := by
    have h1 : b + 1 + u64Mod * c ≤ u64Mod + u64Mod * c := Nat.add_le_add_right hb1 (u64Mod * c)
    have h2 : u64Mod + u64Mod * c = u64Mod * (c + 1) := by
      rw [Nat.mul_add, Nat.mul_one, Nat.add_comm]
    have h3 : u64Mod * (c + 1) ≤ u64Mod * u64Mod := Nat.mul_le_mul_left u64Mod hc1
    have h4 : b + u64Mod * c + 1 = b + 1 + u64Mod * c := by
      rw [Nat.add_assoc b (u64Mod * c) 1, Nat.add_comm (u64Mod * c) 1, ← Nat.add_assoc]
    rw [h4]
    exact Nat.le_trans h1 (by rw [h2]; exact h3)
  have hall : a + u64Mod * (b + u64Mod * c) < u64Mod * (u64Mod * u64Mod) := by
    have h1 : a + u64Mod * (b + u64Mod * c) < u64Mod + u64Mod * (b + u64Mod * c) :=
      Nat.add_lt_add_right ha (u64Mod * (b + u64Mod * c))
    have h2 : u64Mod + u64Mod * (b + u64Mod * c) = u64Mod * (b + u64Mod * c + 1) := by
      rw [Nat.mul_add u64Mod (b + u64Mod * c) 1, Nat.mul_one, Nat.add_comm]
    have h3 : u64Mod * (b + u64Mod * c + 1) ≤ u64Mod * (u64Mod * u64Mod) :=
      Nat.mul_le_mul_left u64Mod hbc
    exact Nat.lt_of_lt_of_le (by rw [← h2]; exact h1) h3
  have hpow : u64Mod * (u64Mod * u64Mod) = 2 ^ 192 := by decide
  rw [← hpow]
  exact hall

theorem unpack192_pack192 (a b c : Nat)
    (ha : a < u64Mod) (hb : b < u64Mod) (_hc : c < u64Mod) :
    unpack192 (pack192 a b c) = (a, b, c) := by
  unfold unpack192 pack192
  have hM : 0 < u64Mod := by decide
  have h1 : (a + u64Mod * (b + u64Mod * c)) % u64Mod = a := by
    rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt ha]
  have hdiv1 : (a + u64Mod * (b + u64Mod * c)) / u64Mod = b + u64Mod * c := by
    rw [Nat.add_mul_div_left _ _ hM, Nat.div_eq_of_lt ha, Nat.zero_add]
  have h2 : ((a + u64Mod * (b + u64Mod * c)) / u64Mod) % u64Mod = b := by
    rw [hdiv1, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hb]
  have h3 : (a + u64Mod * (b + u64Mod * c)) / (u64Mod * u64Mod) = c := by
    rw [← Nat.div_div_eq_div_mul, hdiv1, Nat.add_mul_div_left _ _ hM,
        Nat.div_eq_of_lt hb, Nat.zero_add]
  rw [h1, h2, h3]

theorem pack192_injective (a1 b1 c1 a2 b2 c2 : Nat)
    (ha1 : a1 < u64Mod) (hb1 : b1 < u64Mod) (hc1 : c1 < u64Mod)
    (ha2 : a2 < u64Mod) (hb2 : b2 < u64Mod) (hc2 : c2 < u64Mod)
    (heq : pack192 a1 b1 c1 = pack192 a2 b2 c2) :
    a1 = a2 ∧ b1 = b2 ∧ c1 = c2 := by
  have h1 := unpack192_pack192 a1 b1 c1 ha1 hb1 hc1
  have h2 := unpack192_pack192 a2 b2 c2 ha2 hb2 hc2
  rw [heq] at h1
  rw [h2] at h1
  injection h1 with ha hbc
  injection hbc with hb hc
  exact ⟨ha.symm, hb.symm, hc.symm⟩

theorem encodeI64_lt_u64Mod (x : Int) (hx : InInt64 x) :
    encodeI64 x < u64Mod := by
  unfold encodeI64
  by_cases h0 : 0 ≤ x
  · rw [ite_true_eq h0]
    have hlt_int : (x.toNat : Int) < (u64Mod : Int) := by
      rw [Int.toNat_of_nonneg h0]
      exact Int.lt_of_le_of_lt hx.2 (by decide)
    exact Int.ofNat_lt.mp hlt_int
  · rw [ite_false_eq h0]
    have hxneg : x < 0 := Int.not_le.mp h0
    have hnn : 0 ≤ x + (u64Mod : Int) :=
      Int.le_trans (by decide : (0 : Int) ≤ int64Min + (u64Mod : Int))
        (int_add_le_add_right (u64Mod : Int) hx.1)
    have hlt_int : ((x + (u64Mod : Int)).toNat : Int) < (u64Mod : Int) := by
      rw [Int.toNat_of_nonneg hnn]
      have h1 : x + (u64Mod : Int) < 0 + (u64Mod : Int) :=
        Int.add_lt_add_right hxneg (u64Mod : Int)
      rw [Int.zero_add] at h1
      exact h1
    exact Int.ofNat_lt.mp hlt_int

theorem decodeI64_encodeI64 (x : Int) (hx : InInt64 x) :
    decodeI64 (encodeI64 x) = x := by
  unfold decodeI64 encodeI64
  by_cases h0 : 0 ≤ x
  · rw [ite_true_eq h0]
    have hlt_int : (x.toNat : Int) < (i64Half : Int) := by
      rw [Int.toNat_of_nonneg h0]
      exact Int.lt_of_le_of_lt hx.2 (by decide)
    have hlt : x.toNat < i64Half := Int.ofNat_lt.mp hlt_int
    rw [ite_true_eq hlt, Int.toNat_of_nonneg h0]
  · rw [ite_false_eq h0]
    have hge_int : (i64Half : Int) ≤ x + (u64Mod : Int) :=
      Int.le_trans (by decide : (i64Half : Int) ≤ int64Min + (u64Mod : Int))
        (int_add_le_add_right (u64Mod : Int) hx.1)
    have hnn : 0 ≤ x + (u64Mod : Int) :=
      Int.le_trans (by decide : (0 : Int) ≤ (i64Half : Int)) hge_int
    have hge_nat : i64Half ≤ (x + (u64Mod : Int)).toNat := by
      apply Int.ofNat_le.mp
      rw [Int.toNat_of_nonneg hnn]
      exact hge_int
    have hnotlt : ¬((x + (u64Mod : Int)).toNat < i64Half) := Nat.not_lt.mpr hge_nat
    rw [ite_false_eq hnotlt, Int.toNat_of_nonneg hnn, Int.add_sub_cancel]

/-! ## 3. Exact Floor Right-Shift & Two's-Complement C11 Equivalence -/

def clampInt (x lo hi : Int) : Int :=
  if x < lo then lo else if x > hi then hi else x

def fshr (x : Int) (k : Nat) : Int :=
  Int.ediv x ((2 ^ k : Nat) : Int)

def c11NegFshr (x : Int) (k : Nat) : Int :=
  -(Int.ediv (-1 - x) ((2 ^ k : Nat) : Int)) - 1

theorem clampInt_bounds (x lo hi : Int) (h : lo ≤ hi) :
    lo ≤ clampInt x lo hi ∧ clampInt x lo hi ≤ hi := by
  unfold clampInt
  by_cases h1 : x < lo
  · rw [ite_true_eq h1]
    exact ⟨Int.le_refl lo, h⟩
  · rw [ite_false_eq h1]
    by_cases h2 : x > hi
    · rw [ite_true_eq h2]
      exact ⟨h, Int.le_refl hi⟩
    · rw [ite_false_eq h2]
      exact ⟨Int.not_lt.mp h1, Int.not_lt.mp h2⟩

theorem clampInt_le_right (x lo hi : Int) (hx : x ≤ hi) :
    x ≤ clampInt x lo hi := by
  unfold clampInt
  by_cases h1 : x < lo
  · rw [ite_true_eq h1]
    exact Int.le_of_lt h1
  · rw [ite_false_eq h1]
    have hnotgt : ¬(x > hi) := Int.not_lt.mpr hx
    rw [ite_false_eq hnotgt]
    exact Int.le_refl x

theorem clampInt_eq_self (x lo hi : Int) (hlo : lo ≤ x) (hhi : x ≤ hi) :
    clampInt x lo hi = x := by
  unfold clampInt
  have h1 : ¬(x < lo) := Int.not_lt.mpr hlo
  have h2 : ¬(x > hi) := Int.not_lt.mpr hhi
  rw [ite_false_eq h1, ite_false_eq h2]

private theorem pow2_pos (k : Nat) : (0 : Int) < ((2 ^ k : Nat) : Int) :=
  Int.ofNat_lt.mpr (Nat.pow_pos (by decide))

private theorem pow2_ge_one (k : Nat) : (1 : Int) ≤ ((2 ^ k : Nat) : Int) :=
  Int.ofNat_le.mpr (Nat.pow_pos (by decide))

theorem fshr_zero (x : Int) : fshr x 0 = x := by
  unfold fshr
  exact Int.ediv_one x

theorem c11_neg_fshr_exact (x : Int) (k : Nat) :
    c11NegFshr x k = fshr x k := by
  unfold c11NegFshr fshr
  let d : Int := ((2 ^ k : Nat) : Int)
  have hd : 0 < d := pow2_pos k
  have hd_ne : d ≠ 0 := Int.ne_of_gt hd
  let q : Int := Int.ediv (-1 - x) d
  let r : Int := Int.emod (-1 - x) d
  have hqr : d * q + r = -1 - x := Int.mul_ediv_add_emod (-1 - x) d
  have hr0 : 0 ≤ r := Int.emod_nonneg (-1 - x) hd_ne
  have hrd : r < d := Int.emod_lt_of_pos (-1 - x) hd
  have hdecomp : x = (d - 1 - r) + d * (-q - 1) := by
    have hmul : d * (-q - 1) = -(d * q) - d := by
      rw [Int.mul_sub, Int.mul_neg, Int.mul_one]
    rw [hmul]
    have hx_eq : x = -(d * q + r) - 1 := by
      have hneg := congrArg Neg.neg hqr
      have hrhs : -(-1 - x) = 1 + x := by
        rw [Int.sub_eq_add_neg, Int.neg_add, Int.neg_neg, Int.neg_neg]
      rw [hrhs] at hneg
      have hsub := congrArg (fun z => z - 1) hneg
      rw [Int.add_comm 1 x, Int.add_sub_cancel] at hsub
      exact hsub.symm
    rw [hx_eq, Int.neg_add]
    rw [Int.sub_eq_add_neg, Int.sub_eq_add_neg, Int.sub_eq_add_neg, Int.sub_eq_add_neg]
    rw [Int.add_assoc (d + -1) (-r) (-(d * q) + -d)]
    rw [Int.add_comm (-r) (-(d * q) + -d)]
    rw [Int.add_assoc (-(d * q)) (-d) (-r)]
    rw [← Int.add_assoc (d + -1) (-(d * q)) (-d + -r)]
    rw [Int.add_comm (d + -1) (-(d * q))]
    rw [Int.add_assoc (-(d * q)) (d + -1) (-d + -r)]
    rw [Int.add_assoc d (-1) (-d + -r)]
    rw [Int.add_comm (-1) (-d + -r), ← Int.add_assoc d (-d + -r) (-1)]
    rw [← Int.add_assoc d (-d) (-r), Int.add_right_neg, Int.zero_add]
    rw [← Int.add_assoc (-(d * q)) (-r) (-1)]
  have hrem0 : 0 ≤ d - 1 - r := by
    have hr1 : r + 1 ≤ d := hrd
    have hle : r ≤ d - 1 := int_le_sub_of_add_le hr1
    exact int_sub_nonneg_of_le hle
  have hremd : d - 1 - r < d := by
    have hle : d - 1 - r ≤ d - 1 := by
      have h1 := int_sub_le_sub_left (d - 1) hr0
      rw [Int.sub_zero] at h1
      exact h1
    exact Int.lt_of_le_of_lt hle (int_sub_lt_of_pos (by decide : (0 : Int) < 1))
  have hediv_rem : Int.ediv (d - 1 - r) d = 0 := Int.ediv_eq_zero_of_lt hrem0 hremd
  have hstep : Int.ediv x d = Int.ediv ((d - 1 - r) + d * (-q - 1)) d :=
    congrArg (fun z => Int.ediv z d) hdecomp
  have hstep2 : Int.ediv ((d - 1 - r) + d * (-q - 1)) d =
      Int.ediv (d - 1 - r) d + (-q - 1) := by
    rw [Int.mul_comm d (-q - 1)]
    exact Int.add_mul_ediv_right (d - 1 - r) (-q - 1) hd_ne
  change -q - 1 = Int.ediv x d
  rw [hstep, hstep2, hediv_rem, Int.zero_add]

theorem fshr_nonneg (x : Int) (k : Nat) (hx : 0 ≤ x) : 0 ≤ fshr x k := by
  unfold fshr
  exact Int.ediv_nonneg hx (Int.le_of_lt (pow2_pos k))

theorem fshr_le_of_mul_ge (x B : Int) (k : Nat) (h : x ≤ B * ((2 ^ k : Nat) : Int)) :
    fshr x k ≤ B := by
  unfold fshr
  have hd : 0 < ((2 ^ k : Nat) : Int) := pow2_pos k
  have hd_ne : ((2 ^ k : Nat) : Int) ≠ 0 := Int.ne_of_gt hd
  have hle := Int.ediv_le_ediv hd h
  rw [Int.mul_ediv_cancel B hd_ne] at hle
  exact hle

theorem fshr_ge_of_mul_le (x B : Int) (k : Nat) (h : B * ((2 ^ k : Nat) : Int) ≤ x) :
    B ≤ fshr x k := by
  unfold fshr
  have hd : 0 < ((2 ^ k : Nat) : Int) := pow2_pos k
  have hd_ne : ((2 ^ k : Nat) : Int) ≠ 0 := Int.ne_of_gt hd
  have hle := Int.ediv_le_ediv hd h
  rw [Int.mul_ediv_cancel B hd_ne] at hle
  exact hle

theorem fshr_abs_le (x B : Int) (k : Nat) (hB : 0 ≤ B) (hlo : -B ≤ x) (hhi : x ≤ B) :
    -B ≤ fshr x k ∧ fshr x k ≤ B := by
  have hd1 : (1 : Int) ≤ ((2 ^ k : Nat) : Int) := pow2_ge_one k
  have hmul : B ≤ B * ((2 ^ k : Nat) : Int) := by
    have h1 := Int.mul_le_mul_of_nonneg_left hd1 hB
    rw [Int.mul_one] at h1
    exact h1
  constructor
  · apply fshr_ge_of_mul_le
    rw [Int.neg_mul]
    exact Int.le_trans (Int.neg_le_neg hmul) hlo
  · apply fshr_le_of_mul_ge
    exact Int.le_trans hhi hmul

theorem fshr_mono_right (x : Int) (k1 k2 : Nat) (hx : 0 ≤ x) (hk : k1 ≤ k2) :
    fshr x k2 ≤ fshr x k1 := by
  unfold fshr
  have hpow : 2 ^ k1 ≤ 2 ^ k2 := Nat.pow_le_pow_right (by decide) hk
  have hd1 : (0 : Int) < ((2 ^ k1 : Nat) : Int) := pow2_pos k1
  have hd2 : (0 : Int) < ((2 ^ k2 : Nat) : Int) := pow2_pos k2
  have hd12 : ((2 ^ k1 : Nat) : Int) ≤ ((2 ^ k2 : Nat) : Int) := Int.ofNat_le.mpr hpow
  let q2 : Int := Int.ediv x ((2 ^ k2 : Nat) : Int)
  have hq2_nonneg : 0 ≤ q2 := Int.ediv_nonneg hx (Int.le_of_lt hd2)
  have hq2_mul : q2 * ((2 ^ k2 : Nat) : Int) ≤ x := by
    have hrem : 0 ≤ Int.emod x ((2 ^ k2 : Nat) : Int) := Int.emod_nonneg x (Int.ne_of_gt hd2)
    have hEq : ((2 ^ k2 : Nat) : Int) * q2 + Int.emod x ((2 ^ k2 : Nat) : Int) = x :=
      Int.mul_ediv_add_emod x ((2 ^ k2 : Nat) : Int)
    have hle : ((2 ^ k2 : Nat) : Int) * q2 + 0 ≤
        ((2 ^ k2 : Nat) : Int) * q2 + Int.emod x ((2 ^ k2 : Nat) : Int) :=
      int_add_le_add_left _ hrem
    rw [Int.add_zero, hEq, Int.mul_comm] at hle
    exact hle
  have hq2_d1 : q2 * ((2 ^ k1 : Nat) : Int) ≤ x :=
    Int.le_trans (Int.mul_le_mul_of_nonneg_left hd12 hq2_nonneg) hq2_mul
  have hle := Int.ediv_le_ediv hd1 hq2_d1
  rw [Int.mul_ediv_cancel q2 (Int.ne_of_gt hd1)] at hle
  exact hle

/-! ## 4. Exact Mirror of HoneX24Config, HoneX24State, and honeX24Step -/

structure Config where
  pStarQ16    : Nat
  kpPosShift  : Nat
  kpNegShift  : Nat
  betaShift   : Nat
  etaSlow     : Nat
  etaMed      : Nat
  etaFastDown : Nat
  etaFastUp   : Nat
  dHardQ32    : Int
  dMaxQ32     : Int

def Config.pStarQ32 (cfg : Config) : Int :=
  (cfg.pStarQ16 : Int) * scale16

def ValidConfig (cfg : Config) : Prop :=
  1 ≤ cfg.pStarQ16 ∧ cfg.pStarQ16 ≤ 65535 ∧
  cfg.kpPosShift ≤ 20 ∧ cfg.kpNegShift ≤ 20 ∧ cfg.betaShift ≤ 20 ∧
  cfg.etaSlow ≤ 20 ∧ cfg.etaMed ≤ 20 ∧
  cfg.etaFastDown ≤ 20 ∧ cfg.etaFastUp ≤ 20 ∧
  0 ≤ cfg.dHardQ32 ∧
  cfg.dMaxQ32 ≤ mMaxQ32 ∧
  cfg.dHardQ32 + scale32 ≤ cfg.dMaxQ32

def defaultConfig (pStarQ16 : Nat) : Config :=
  { pStarQ16    := pStarQ16
    kpPosShift  := 4
    kpNegShift  := 9
    betaShift   := 9
    etaSlow     := 8
    etaMed      := 6
    etaFastDown := 4
    etaFastUp   := 2
    dHardQ32    := 16 * scale32
    dMaxQ32     := 256 * scale32 }

structure State where
  tau   : Int
  debt  : Int
  drift : Int

def packState24 (st : State) : Nat :=
  pack192 (encodeI64 st.tau) (encodeI64 st.debt) (encodeI64 st.drift)

def unpackState24 (w : Nat) : State :=
  let (a, b, c) := unpack192 w
  { tau := decodeI64 a, debt := decodeI64 b, drift := decodeI64 c }

def InBox (cfg : Config) (st : State) : Prop :=
  0 ≤ st.tau ∧ st.tau ≤ mMaxQ32 ∧
  -cfg.dMaxQ32 ≤ st.debt ∧ st.debt ≤ cfg.dMaxQ32 ∧
  -driftMaxQ32 ≤ st.drift ∧ st.drift ≤ driftMaxQ32

def UpperDebtSafe (cfg : Config) (st : State) : Prop :=
  st.debt ≤ cfg.dHardQ32 + scale32 - cfg.pStarQ32

def initState (tau0Q32 : Int) : State :=
  { tau   := clampInt tau0Q32 0 mMaxQ32
    debt  := 0
    drift := 0 }

/- Named step intermediates (matching src/honex_24b.h lines 136-199 1-to-1). -/

def stepScale (st : State) : Int :=
  if st.tau > tauFloorQ32 then st.tau else tauFloorQ32

def stepKpShift (cfg : Config) (st : State) : Nat :=
  if st.debt > 0 then cfg.kpPosShift else cfg.kpNegShift

def stepScaleDebtProd (st : State) : Int :=
  fshr (stepScale st) 16 * fshr st.debt 16

def stepAdj (cfg : Config) (st : State) : Int :=
  fshr (stepScaleDebtProd st) (stepKpShift cfg st)

def stepTauEff (cfg : Config) (st : State) : Int :=
  clampInt (st.tau - stepAdj cfg st) 0 mMaxQ32

def stepEsc (cfg : Config) (st : State) (marginQ32 : Int) : Nat :=
  let m := clampInt marginQ32 0 mMaxQ32
  if st.debt ≥ cfg.dHardQ32 then 0
  else if m ≤ stepTauEff cfg st then 1 else 0

def stepQInd (st : State) (marginQ32 : Int) : Nat :=
  let m := clampInt marginQ32 0 mMaxQ32
  if m ≤ st.tau then 1 else 0

def stepEtaShift (cfg : Config) (st : State) : Nat :=
  let p32 := cfg.pStarQ32
  let oneMinusP := scale32 - p32
  let hiFast := fshr oneMinusP 3
  let hiMed := fshr oneMinusP 4
  let loFast := -(fshr (p32 * 3) 2)
  let loMed := -(fshr p32 1)
  if st.drift ≥ hiFast then cfg.etaFastDown
  else if st.drift ≤ loFast then cfg.etaFastUp
  else if st.drift ≥ hiMed ∨ st.drift ≤ loMed then cfg.etaMed
  else cfg.etaSlow

def stepEtaQ16 (cfg : Config) (st : State) : Int :=
  let raw := fshr (stepScale st) (16 + stepEtaShift cfg st)
  if raw < 1 then 1 else raw

def stepErrQ16 (cfg : Config) (st : State) (marginQ32 : Int) : Int :=
  (if stepQInd st marginQ32 = 1 then scale16 else 0) - (cfg.pStarQ16 : Int)

def stepDeltaTau (cfg : Config) (st : State) (marginQ32 : Int) : Int :=
  stepEtaQ16 cfg st * stepErrQ16 cfg st marginQ32

def stepNextTauRaw (cfg : Config) (st : State) (marginQ32 : Int) : Int :=
  st.tau - stepDeltaTau cfg st marginQ32

def stepDebtDelta (cfg : Config) (st : State) (marginQ32 : Int) : Int :=
  (if stepEsc cfg st marginQ32 = 1 then scale32 else 0) - cfg.pStarQ32

def stepNextDebtRaw (cfg : Config) (st : State) (marginQ32 : Int) : Int :=
  st.debt + stepDebtDelta cfg st marginQ32

def stepQErrQ32 (cfg : Config) (st : State) (marginQ32 : Int) : Int :=
  (if stepQInd st marginQ32 = 1 then scale32 else 0) - cfg.pStarQ32

def stepDriftStep (cfg : Config) (st : State) (marginQ32 : Int) : Int :=
  fshr (stepQErrQ32 cfg st marginQ32 - st.drift) cfg.betaShift

def stepNextDriftRaw (cfg : Config) (st : State) (marginQ32 : Int) : Int :=
  st.drift + stepDriftStep cfg st marginQ32

def honeX24Step (cfg : Config) (st : State) (marginQ32 : Int) : State × Nat :=
  let esc := stepEsc cfg st marginQ32
  let nextSt : State :=
    { tau   := clampInt (stepNextTauRaw cfg st marginQ32) 0 mMaxQ32
      debt  := clampInt (stepNextDebtRaw cfg st marginQ32) (-cfg.dMaxQ32) cfg.dMaxQ32
      drift := clampInt (stepNextDriftRaw cfg st marginQ32) (-driftMaxQ32) driftMaxQ32 }
  (nextSt, esc)

def runTrace (cfg : Config) (st : State) : List Int → State × Nat
  | [] => (st, 0)
  | m :: ms =>
      let (st1, e1) := honeX24Step cfg st m
      let (stEnd, eRest) := runTrace cfg st1 ms
      (stEnd, e1 + eRest)

def TraceUnsaturated (cfg : Config) (st : State) : List Int → Prop
  | [] => True
  | m :: ms =>
      -cfg.dMaxQ32 ≤ stepNextDebtRaw cfg st m ∧
      TraceUnsaturated cfg (honeX24Step cfg st m).1 ms

/-! ## 5. Config Validity, Initialization, and 24-Byte State Packing Theorems -/

private theorem valid_dMax_nonneg (cfg : Config) (hcfg : ValidConfig cfg) :
    0 ≤ cfg.dMaxQ32 := by
  have h1 : 0 ≤ cfg.dHardQ32 := hcfg.2.2.2.2.2.2.2.2.2.1
  have h2 : cfg.dHardQ32 + scale32 ≤ cfg.dMaxQ32 := hcfg.2.2.2.2.2.2.2.2.2.2.2
  have h3 : (0 : Int) ≤ cfg.dHardQ32 + scale32 :=
    Int.add_nonneg h1 (by decide : (0 : Int) ≤ scale32)
  exact Int.le_trans h3 h2

private theorem valid_pStarQ32_bounds (cfg : Config) (hcfg : ValidConfig cfg) :
    scale16 ≤ cfg.pStarQ32 ∧ cfg.pStarQ32 ≤ scale32 - scale16 := by
  unfold Config.pStarQ32
  have hp1 : (1 : Int) ≤ (cfg.pStarQ16 : Int) := Int.ofNat_le.mpr hcfg.1
  have hp2 : (cfg.pStarQ16 : Int) ≤ 65535 := Int.ofNat_le.mpr hcfg.2.1
  have hs16 : (0 : Int) ≤ scale16 := by decide
  constructor
  · have h := Int.mul_le_mul_of_nonneg_right hp1 hs16
    rw [Int.one_mul] at h
    exact h
  · have h := Int.mul_le_mul_of_nonneg_right hp2 hs16
    have heq : (65535 : Int) * scale16 = scale32 - scale16 := by decide
    rw [heq] at h
    exact h

theorem default_config_p10_valid : ValidConfig (defaultConfig 6553) := by
  unfold ValidConfig defaultConfig
  dsimp only
  exact ⟨by decide, by decide, by decide, by decide, by decide,
         by decide, by decide, by decide, by decide, by decide,
         by decide, by decide⟩

theorem default_config_p05_valid : ValidConfig (defaultConfig 3276) := by
  unfold ValidConfig defaultConfig
  dsimp only
  exact ⟨by decide, by decide, by decide, by decide, by decide,
         by decide, by decide, by decide, by decide, by decide,
         by decide, by decide⟩

theorem init_in_box (cfg : Config) (hcfg : ValidConfig cfg) (tau0 : Int) :
    InBox cfg (initState tau0) := by
  unfold InBox initState
  dsimp only
  have hdmax : 0 ≤ cfg.dMaxQ32 := valid_dMax_nonneg cfg hcfg
  have htau := clampInt_bounds tau0 0 mMaxQ32 (by decide)
  exact ⟨htau.1, htau.2, int_neg_nonpos_of_nonneg hdmax, hdmax, by decide, by decide⟩

theorem in_box_fits_int64 (cfg : Config) (st : State)
    (hcfg : ValidConfig cfg) (hbox : InBox cfg st) :
    InInt64 st.tau ∧ InInt64 st.debt ∧ InInt64 st.drift := by
  have hdmax_le : cfg.dMaxQ32 ≤ mMaxQ32 := hcfg.2.2.2.2.2.2.2.2.2.2.1
  refine ⟨⟨Int.le_trans (by decide) hbox.1, Int.le_trans hbox.2.1 (by decide)⟩,
          ⟨Int.le_trans (by decide : int64Min ≤ -mMaxQ32)
             (Int.le_trans (Int.neg_le_neg hdmax_le) hbox.2.2.1),
           Int.le_trans hbox.2.2.2.1 (Int.le_trans hdmax_le (by decide))⟩,
          ⟨Int.le_trans (by decide) hbox.2.2.2.2.1,
           Int.le_trans hbox.2.2.2.2.2 (by decide)⟩⟩

theorem state24_pack_unpack_roundtrip (cfg : Config) (st : State)
    (hcfg : ValidConfig cfg) (hbox : InBox cfg st) :
    packState24 st < 2 ^ 192 ∧ unpackState24 (packState24 st) = st := by
  have ⟨htau, hdebt, hdrift⟩ := in_box_fits_int64 cfg st hcfg hbox
  have ha := encodeI64_lt_u64Mod st.tau htau
  have hb := encodeI64_lt_u64Mod st.debt hdebt
  have hc := encodeI64_lt_u64Mod st.drift hdrift
  constructor
  · exact pack192_lt_pow192 _ _ _ ha hb hc
  · unfold unpackState24 packState24
    rw [unpack192_pack192 _ _ _ ha hb hc]
    simp only [decodeI64_encodeI64 st.tau htau,
               decodeI64_encodeI64 st.debt hdebt,
               decodeI64_encodeI64 st.drift hdrift]

/-! ## 6. Exact No-Overflow & Invariant-Box Preservation Theorems -/

private theorem mul_bound_nonneg_sym (a b A B : Int)
    (ha0 : 0 ≤ a) (haA : a ≤ A) (hbL : -B ≤ b) (hbU : b ≤ B) (hB : 0 ≤ B) :
    -(A * B) ≤ a * b ∧ a * b ≤ A * B := by
  have h2 : a * B ≤ A * B := Int.mul_le_mul_of_nonneg_right haA hB
  constructor
  · have h1 : a * (-B) ≤ a * b := Int.mul_le_mul_of_nonneg_left hbL ha0
    rw [Int.mul_neg] at h1
    exact Int.le_trans (Int.neg_le_neg h2) h1
  · exact Int.le_trans (Int.mul_le_mul_of_nonneg_left hbU ha0) h2

theorem step_scale_bounds (cfg : Config) (st : State) (hbox : InBox cfg st) :
    tauFloorQ32 ≤ stepScale st ∧ stepScale st ≤ mMaxQ32 := by
  unfold stepScale
  by_cases h : st.tau > tauFloorQ32
  · rw [ite_true_eq h]
    exact ⟨Int.le_of_lt h, hbox.2.1⟩
  · rw [ite_false_eq h]
    exact ⟨Int.le_refl _, by decide⟩

theorem step_prod_and_adj_no_overflow (cfg : Config) (st : State)
    (hcfg : ValidConfig cfg) (hbox : InBox cfg st) :
    InInt64 (stepScaleDebtProd st) ∧
    InInt64 (stepAdj cfg st) ∧
    InInt64 (st.tau - stepAdj cfg st) := by
  have hsc := step_scale_bounds cfg st hbox
  have hdmax_le : cfg.dMaxQ32 ≤ mMaxQ32 := hcfg.2.2.2.2.2.2.2.2.2.2.1
  have hsq : 0 ≤ fshr (stepScale st) 16 ∧ fshr (stepScale st) 16 ≤ 16777216 :=
    ⟨fshr_nonneg _ 16 (Int.le_trans (by decide) hsc.1),
     fshr_le_of_mul_ge _ 16777216 16 (Int.le_trans hsc.2 (by decide))⟩
  have hdq : -16777216 ≤ fshr st.debt 16 ∧ fshr st.debt 16 ≤ 16777216 :=
    ⟨fshr_ge_of_mul_le _ (-16777216) 16
       (Int.le_trans (by decide : (-16777216 : Int) * ((2 ^ 16 : Nat) : Int) ≤ -mMaxQ32)
         (Int.le_trans (Int.neg_le_neg hdmax_le) hbox.2.2.1)),
     fshr_le_of_mul_ge _ 16777216 16
       (Int.le_trans hbox.2.2.2.1 (Int.le_trans hdmax_le (by decide)))⟩
  have hprod : -(16777216 * 16777216) ≤ stepScaleDebtProd st ∧
               stepScaleDebtProd st ≤ 16777216 * 16777216 := by
    unfold stepScaleDebtProd
    exact mul_bound_nonneg_sym _ _ 16777216 16777216 hsq.1 hsq.2 hdq.1 hdq.2 (by decide)
  have hadj : -(16777216 * 16777216) ≤ stepAdj cfg st ∧
              stepAdj cfg st ≤ 16777216 * 16777216 := by
    unfold stepAdj
    exact fshr_abs_le (stepScaleDebtProd st) (16777216 * 16777216) (stepKpShift cfg st)
      (by decide) hprod.1 hprod.2
  refine ⟨⟨Int.le_trans (by decide) hprod.1, Int.le_trans hprod.2 (by decide)⟩,
          ⟨Int.le_trans (by decide) hadj.1, Int.le_trans hadj.2 (by decide)⟩,
          ⟨Int.le_trans (by decide : int64Min ≤ 0 - 16777216 * 16777216)
             (Int.sub_le_sub hbox.1 hadj.2),
           Int.le_trans (Int.sub_le_sub hbox.2.1 hadj.1) (by decide)⟩⟩

theorem step_eta_and_tau_no_overflow (cfg : Config) (st : State) (m : Int)
    (hcfg : ValidConfig cfg) (hbox : InBox cfg st) :
    1 ≤ stepEtaQ16 cfg st ∧ stepEtaQ16 cfg st ≤ 16777216 ∧
    InInt64 (stepDeltaTau cfg st m) ∧
    InInt64 (stepNextTauRaw cfg st m) := by
  have hsc := step_scale_bounds cfg st hbox
  have hsc0 : 0 ≤ stepScale st := Int.le_trans (by decide) hsc.1
  have hmono := fshr_mono_right (stepScale st) 16 (16 + stepEtaShift cfg st) hsc0
                  (Nat.le_add_right 16 _)
  have hsq : fshr (stepScale st) 16 ≤ 16777216 :=
    fshr_le_of_mul_ge _ 16777216 16 (Int.le_trans hsc.2 (by decide))
  have heta : 1 ≤ stepEtaQ16 cfg st ∧ stepEtaQ16 cfg st ≤ 16777216 := by
    unfold stepEtaQ16
    dsimp only
    by_cases hlt : fshr (stepScale st) (16 + stepEtaShift cfg st) < 1
    · rw [ite_true_eq hlt]
      exact ⟨Int.le_refl 1, by decide⟩
    · rw [ite_false_eq hlt]
      exact ⟨Int.not_lt.mp hlt, Int.le_trans hmono hsq⟩
  have hp1 : (1 : Int) ≤ (cfg.pStarQ16 : Int) := Int.ofNat_le.mpr hcfg.1
  have hp2 : (cfg.pStarQ16 : Int) ≤ 65535 := Int.ofNat_le.mpr hcfg.2.1
  have herr : -65536 ≤ stepErrQ16 cfg st m ∧ stepErrQ16 cfg st m ≤ 65536 := by
    unfold stepErrQ16
    by_cases hq : stepQInd st m = 1
    · rw [ite_true_eq hq]
      exact ⟨Int.le_trans (by decide : (-65536 : Int) ≤ scale16 - 65535)
               (int_sub_le_sub_left scale16 hp2),
             Int.le_trans (int_sub_le_sub_left scale16 hp1) (by decide)⟩
    · rw [ite_false_eq hq]
      exact ⟨Int.le_trans (by decide : (-65536 : Int) ≤ 0 - 65535)
               (int_sub_le_sub_left 0 hp2),
             Int.le_trans (int_sub_le_sub_left 0 hp1) (by decide)⟩
  have hdtau : -(16777216 * 65536) ≤ stepDeltaTau cfg st m ∧
               stepDeltaTau cfg st m ≤ 16777216 * 65536 := by
    unfold stepDeltaTau
    exact mul_bound_nonneg_sym _ _ 16777216 65536
      (Int.le_trans (by decide) heta.1) heta.2 herr.1 herr.2 (by decide)
  refine ⟨heta.1, heta.2,
          ⟨Int.le_trans (by decide) hdtau.1, Int.le_trans hdtau.2 (by decide)⟩,
          ⟨Int.le_trans (by decide : int64Min ≤ 0 - 16777216 * 65536)
             (Int.sub_le_sub hbox.1 hdtau.2),
           Int.le_trans (Int.sub_le_sub hbox.2.1 hdtau.1) (by decide)⟩⟩

theorem step_debt_and_drift_no_overflow (cfg : Config) (st : State) (m : Int)
    (hcfg : ValidConfig cfg) (hbox : InBox cfg st) :
    InInt64 (cfg.pStarQ32 * 3) ∧
    InInt64 (stepNextDebtRaw cfg st m) ∧
    InInt64 (stepQErrQ32 cfg st m - st.drift) ∧
    InInt64 (stepNextDriftRaw cfg st m) := by
  have hp := valid_pStarQ32_bounds cfg hcfg
  have hdmax_le : cfg.dMaxQ32 ≤ mMaxQ32 := hcfg.2.2.2.2.2.2.2.2.2.2.1
  have hqerr : -scale32 ≤ stepQErrQ32 cfg st m ∧ stepQErrQ32 cfg st m ≤ scale32 := by
    unfold stepQErrQ32
    by_cases hq : stepQInd st m = 1
    · rw [ite_true_eq hq]
      exact ⟨Int.le_trans (by decide : -scale32 ≤ scale32 - (scale32 - scale16))
               (int_sub_le_sub_left scale32 hp.2),
             Int.le_trans (int_sub_le_sub_left scale32 hp.1) (by decide)⟩
    · rw [ite_false_eq hq]
      exact ⟨Int.le_trans (by decide : -scale32 ≤ 0 - (scale32 - scale16))
               (int_sub_le_sub_left 0 hp.2),
             Int.le_trans (int_sub_le_sub_left 0 hp.1) (by decide)⟩
  have hdiff : -(2 * scale32) ≤ stepQErrQ32 cfg st m - st.drift ∧
               stepQErrQ32 cfg st m - st.drift ≤ 2 * scale32 :=
    ⟨Int.le_trans (by decide : -(2 * scale32) ≤ -scale32 - driftMaxQ32)
       (Int.sub_le_sub hqerr.1 hbox.2.2.2.2.2),
     Int.le_trans (Int.sub_le_sub hqerr.2 hbox.2.2.2.2.1) (by decide)⟩
  have hds : -(2 * scale32) ≤ stepDriftStep cfg st m ∧
             stepDriftStep cfg st m ≤ 2 * scale32 := by
    unfold stepDriftStep
    exact fshr_abs_le _ (2 * scale32) cfg.betaShift (by decide) hdiff.1 hdiff.2
  have hdd : -scale32 ≤ stepDebtDelta cfg st m ∧ stepDebtDelta cfg st m ≤ scale32 := by
    unfold stepDebtDelta
    by_cases he : stepEsc cfg st m = 1
    · rw [ite_true_eq he]
      exact ⟨Int.le_trans (by decide : -scale32 ≤ scale32 - (scale32 - scale16))
               (int_sub_le_sub_left scale32 hp.2),
             Int.le_trans (int_sub_le_sub_left scale32 hp.1) (by decide)⟩
    · rw [ite_false_eq he]
      exact ⟨Int.le_trans (by decide : -scale32 ≤ 0 - (scale32 - scale16))
               (int_sub_le_sub_left 0 hp.2),
             Int.le_trans (int_sub_le_sub_left 0 hp.1) (by decide)⟩
  refine ⟨⟨Int.le_trans (by decide : int64Min ≤ scale16 * 3)
             (Int.mul_le_mul_of_nonneg_right hp.1 (by decide)),
           Int.le_trans (Int.mul_le_mul_of_nonneg_right hp.2 (by decide)) (by decide)⟩,
          ⟨Int.le_trans (by decide : int64Min ≤ -mMaxQ32 + -scale32)
             (Int.add_le_add (Int.le_trans (Int.neg_le_neg hdmax_le) hbox.2.2.1) hdd.1),
           Int.le_trans (Int.add_le_add (Int.le_trans hbox.2.2.2.1 hdmax_le) hdd.2) (by decide)⟩,
          ⟨Int.le_trans (by decide) hdiff.1, Int.le_trans hdiff.2 (by decide)⟩,
          ⟨Int.le_trans (by decide : int64Min ≤ -driftMaxQ32 + -(2 * scale32))
             (Int.add_le_add hbox.2.2.2.2.1 hds.1),
           Int.le_trans (Int.add_le_add hbox.2.2.2.2.2 hds.2) (by decide)⟩⟩

theorem step_no_overflow_all_intermediates (cfg : Config) (st : State) (m : Int)
    (hcfg : ValidConfig cfg) (hbox : InBox cfg st) :
    InInt64 (stepScaleDebtProd st) ∧
    InInt64 (stepAdj cfg st) ∧
    InInt64 (st.tau - stepAdj cfg st) ∧
    InInt64 (cfg.pStarQ32 * 3) ∧
    InInt64 (stepDeltaTau cfg st m) ∧
    InInt64 (stepNextTauRaw cfg st m) ∧
    InInt64 (stepNextDebtRaw cfg st m) ∧
    InInt64 (stepQErrQ32 cfg st m - st.drift) ∧
    InInt64 (stepNextDriftRaw cfg st m) := by
  have h1 := step_prod_and_adj_no_overflow cfg st hcfg hbox
  have h2 := step_eta_and_tau_no_overflow cfg st m hcfg hbox
  have h3 := step_debt_and_drift_no_overflow cfg st m hcfg hbox
  exact ⟨h1.1, h1.2.1, h1.2.2, h3.1, h2.2.2.1, h2.2.2.2, h3.2.1, h3.2.2.1, h3.2.2.2⟩

theorem step_preserves_box (cfg : Config) (st : State) (m : Int)
    (hcfg : ValidConfig cfg) :
    InBox cfg (honeX24Step cfg st m).1 := by
  have hdmax : 0 ≤ cfg.dMaxQ32 := valid_dMax_nonneg cfg hcfg
  have hneg_le : -cfg.dMaxQ32 ≤ cfg.dMaxQ32 :=
    Int.le_trans (int_neg_nonpos_of_nonneg hdmax) hdmax
  have h1 := clampInt_bounds (stepNextTauRaw cfg st m) 0 mMaxQ32 (by decide)
  have h2 := clampInt_bounds (stepNextDebtRaw cfg st m) (-cfg.dMaxQ32) cfg.dMaxQ32 hneg_le
  have h3 := clampInt_bounds (stepNextDriftRaw cfg st m) (-driftMaxQ32) driftMaxQ32 (by decide)
  exact ⟨h1.1, h1.2, h2.1, h2.2, h3.1, h3.2⟩

theorem step_esc_binary (cfg : Config) (st : State) (m : Int) :
    (honeX24Step cfg st m).2 = 0 ∨ (honeX24Step cfg st m).2 = 1 := by
  unfold honeX24Step stepEsc
  dsimp only
  split
  · left; rfl
  · split
    · right; rfl
    · left; rfl

theorem trace_preserves_box (cfg : Config) (st : State) (ms : List Int)
    (hcfg : ValidConfig cfg) (hbox : InBox cfg st) :
    InBox cfg (runTrace cfg st ms).1 := by
  induction ms generalizing st with
  | nil => exact hbox
  | cons m rest ih =>
      unfold runTrace
      exact ih (honeX24Step cfg st m).1 (step_preserves_box cfg st m hcfg)

/-! ## 7. Hard Upper Debt Invariant, Unconditional Adversarial Bound & Conservation -/

theorem init_upper_debt_safe (cfg : Config) (hcfg : ValidConfig cfg) (tau0 : Int) :
    UpperDebtSafe cfg (initState tau0) := by
  unfold UpperDebtSafe initState
  dsimp only
  have hp := valid_pStarQ32_bounds cfg hcfg
  have hd0 : 0 ≤ cfg.dHardQ32 := hcfg.2.2.2.2.2.2.2.2.2.1
  have hsp : 0 ≤ scale32 - cfg.pStarQ32 :=
    Int.le_trans (by decide : (0 : Int) ≤ scale32 - (scale32 - scale16))
      (int_sub_le_sub_left scale32 hp.2)
  have hsum := Int.add_nonneg hd0 hsp
  rw [← Int.add_sub_assoc] at hsum
  exact hsum

theorem step_preserves_upper_debt_safe (cfg : Config) (st : State) (m : Int)
    (hcfg : ValidConfig cfg) (hup : UpperDebtSafe cfg st) :
    stepNextDebtRaw cfg st m ≤ cfg.dHardQ32 + scale32 - cfg.pStarQ32 ∧
    stepNextDebtRaw cfg st m ≤ cfg.dMaxQ32 ∧
    UpperDebtSafe cfg (honeX24Step cfg st m).1 := by
  have hp := valid_pStarQ32_bounds cfg hcfg
  have hp_nonneg : 0 ≤ cfg.pStarQ32 := Int.le_trans (by decide) hp.1
  have hraw : stepNextDebtRaw cfg st m ≤ cfg.dHardQ32 + scale32 - cfg.pStarQ32 := by
    unfold stepNextDebtRaw stepDebtDelta
    by_cases hcap : st.debt ≥ cfg.dHardQ32
    · have hesc0 : stepEsc cfg st m = 0 := by
        unfold stepEsc; dsimp only; rw [ite_true_eq hcap]
      rw [hesc0]
      simp only [show (0 : Nat) ≠ 1 by decide, ↓reduceIte]
      have h1 : st.debt + (0 - cfg.pStarQ32) ≤ st.debt := by
        rw [Int.zero_sub, ← Int.sub_eq_add_neg]
        have hsub := int_sub_le_sub_left st.debt hp_nonneg
        rw [Int.sub_zero] at hsub
        exact hsub
      exact Int.le_trans h1 hup
    · have hlt : st.debt < cfg.dHardQ32 := Int.not_le.mp hcap
      have hle : st.debt ≤ cfg.dHardQ32 := Int.le_of_lt hlt
      by_cases he : stepEsc cfg st m = 1
      · rw [ite_true_eq he]
        have hadd := int_add_le_add_right (scale32 - cfg.pStarQ32) hle
        rw [← Int.add_sub_assoc cfg.dHardQ32 scale32 cfg.pStarQ32] at hadd
        exact hadd
      · rw [ite_false_eq he]
        have h1 : st.debt + (0 - cfg.pStarQ32) ≤ st.debt + (scale32 - cfg.pStarQ32) :=
          int_add_le_add_left st.debt (int_sub_le_sub_right cfg.pStarQ32 (by decide))
        have h2 := int_add_le_add_right (scale32 - cfg.pStarQ32) hle
        rw [← Int.add_sub_assoc cfg.dHardQ32 scale32 cfg.pStarQ32] at h2
        exact Int.le_trans h1 h2
  have hbound_le_max : cfg.dHardQ32 + scale32 - cfg.pStarQ32 ≤ cfg.dMaxQ32 := by
    have h1 := int_sub_le_sub_left (cfg.dHardQ32 + scale32) hp_nonneg
    rw [Int.sub_zero] at h1
    exact Int.le_trans h1 hcfg.2.2.2.2.2.2.2.2.2.2.2
  have hle_max : stepNextDebtRaw cfg st m ≤ cfg.dMaxQ32 := Int.le_trans hraw hbound_le_max
  have hnext : UpperDebtSafe cfg (honeX24Step cfg st m).1 := by
    unfold honeX24Step UpperDebtSafe clampInt
    dsimp only
    by_cases hlo : stepNextDebtRaw cfg st m < -cfg.dMaxQ32
    · rw [ite_true_eq hlo]
      have hdmax : 0 ≤ cfg.dMaxQ32 := valid_dMax_nonneg cfg hcfg
      have hneg0 : -cfg.dMaxQ32 ≤ 0 := int_neg_nonpos_of_nonneg hdmax
      exact Int.le_trans hneg0 (init_upper_debt_safe cfg hcfg 0)
    · rw [ite_false_eq hlo]
      have hnotgt : ¬(stepNextDebtRaw cfg st m > cfg.dMaxQ32) := Int.not_lt.mpr hle_max
      rw [ite_false_eq hnotgt]
      exact hraw
  exact ⟨hraw, hle_max, hnext⟩

private theorem stepDebtDelta_eq_esc (cfg : Config) (st : State) (m : Int) :
    stepDebtDelta cfg st m = scale32 * ((honeX24Step cfg st m).2 : Int) - cfg.pStarQ32 := by
  unfold stepDebtDelta honeX24Step
  dsimp only
  have hbin := step_esc_binary cfg st m
  unfold honeX24Step at hbin
  dsimp only at hbin
  rcases hbin with h0 | h1
  · rw [h0]
    simp only [show (0 : Nat) ≠ 1 by decide, ↓reduceIte, Int.ofNat_zero, Int.mul_zero]
  · rw [h1]
    simp only [↓reduceIte, Int.ofNat_one, Int.mul_one]

theorem step_debt_super_telescoping (cfg : Config) (st : State) (m : Int)
    (hcfg : ValidConfig cfg) (hup : UpperDebtSafe cfg st) :
    scale32 * ((honeX24Step cfg st m).2 : Int) - cfg.pStarQ32 ≤
      (honeX24Step cfg st m).1.debt - st.debt := by
  have ⟨_, hle_max, _⟩ := step_preserves_upper_debt_safe cfg st m hcfg hup
  have hcl : stepNextDebtRaw cfg st m ≤ (honeX24Step cfg st m).1.debt :=
    clampInt_le_right (stepNextDebtRaw cfg st m) (-cfg.dMaxQ32) cfg.dMaxQ32 hle_max
  unfold stepNextDebtRaw at hcl
  have hcomm : stepDebtDelta cfg st m ≤ (honeX24Step cfg st m).1.debt - st.debt := by
    have h1 := int_sub_le_sub_right st.debt hcl
    rw [Int.add_comm st.debt (stepDebtDelta cfg st m), Int.add_sub_cancel] at h1
    exact h1
  rw [stepDebtDelta_eq_esc] at hcomm
  exact hcomm

theorem trace_super_telescoping (cfg : Config) (st : State) (ms : List Int)
    (hcfg : ValidConfig cfg) (hup : UpperDebtSafe cfg st) :
    UpperDebtSafe cfg (runTrace cfg st ms).1 ∧
    scale32 * ((runTrace cfg st ms).2 : Int) - cfg.pStarQ32 * (ms.length : Int) ≤
      (runTrace cfg st ms).1.debt - st.debt := by
  induction ms generalizing st with
  | nil =>
      unfold runTrace
      dsimp only
      refine ⟨hup, ?_⟩
      simp only [List.length_nil, Int.ofNat_zero, Int.mul_zero, Int.sub_self]
      exact Int.le_refl 0
  | cons m rest ih =>
      unfold runTrace
      dsimp only
      have hup1 := (step_preserves_upper_debt_safe cfg st m hcfg hup).2.2
      have hstep := step_debt_super_telescoping cfg st m hcfg hup
      have ⟨hupEnd, hrest⟩ := ih (honeX24Step cfg st m).1 hup1
      refine ⟨hupEnd, ?_⟩
      have htele := int_add_telescoping_le hstep hrest
      have hlhs :
          (scale32 * ((honeX24Step cfg st m).2 : Int) - cfg.pStarQ32) +
          (scale32 * ((runTrace cfg (honeX24Step cfg st m).1 rest).2 : Int) -
            cfg.pStarQ32 * (rest.length : Int)) =
          scale32 * (((honeX24Step cfg st m).2 +
            (runTrace cfg (honeX24Step cfg st m).1 rest).2 : Nat) : Int) -
          cfg.pStarQ32 * ((m :: rest).length : Int) := by
        rw [List.length_cons, Int.natCast_add, Int.natCast_add]
        have hone : ((1 : Nat) : Int) = 1 := rfl
        rw [hone, Int.mul_add, Int.mul_add, Int.mul_one]
        rw [Int.add_comm (cfg.pStarQ32 * (rest.length : Int)) cfg.pStarQ32]
        exact int_sub_add_sub _ _ _ _
      rw [← hlhs]
      exact htele

/-- Flagship Unconditional Adversarial Upper Budget Theorem:
    For ANY valid config, ANY initial threshold tau0, and ANY finite stream of
    arbitrary signed margins (including all-zero or INT64_MIN adversaries),
    the cumulative escalation count E_T satisfies:
      S * E_T <= p* * T + dHard + S - p*. -/
theorem unconditional_adversarial_budget_bound (cfg : Config) (tau0 : Int) (ms : List Int)
    (hcfg : ValidConfig cfg) :
    scale32 * ((runTrace cfg (initState tau0) ms).2 : Int) ≤
      cfg.pStarQ32 * (ms.length : Int) + cfg.dHardQ32 + scale32 - cfg.pStarQ32 := by
  have hup0 := init_upper_debt_safe cfg hcfg tau0
  have ⟨hupEnd, htele⟩ := trace_super_telescoping cfg (initState tau0) ms hcfg hup0
  unfold UpperDebtSafe at hupEnd
  have hdebt0 : (initState tau0).debt = 0 := rfl
  rw [hdebt0, Int.sub_zero] at htele
  have hle : scale32 * ((runTrace cfg (initState tau0) ms).2 : Int) -
      cfg.pStarQ32 * (ms.length : Int) ≤
      cfg.dHardQ32 + scale32 - cfg.pStarQ32 := Int.le_trans htele hupEnd
  have hadd := int_add_le_add_right (cfg.pStarQ32 * (ms.length : Int)) hle
  rw [Int.sub_add_cancel] at hadd
  have hrhs : cfg.dHardQ32 + scale32 - cfg.pStarQ32 + cfg.pStarQ32 * (ms.length : Int) =
      cfg.pStarQ32 * (ms.length : Int) + cfg.dHardQ32 + scale32 - cfg.pStarQ32 := by
    rw [Int.add_comm (cfg.dHardQ32 + scale32 - cfg.pStarQ32)]
    rw [← Int.add_sub_assoc, ← Int.add_assoc]
  rw [hrhs] at hadd
  exact hadd

/-- Exact Two-Sided Telescoping Conservation on Unsaturated Windows:
    Whenever the lower debt clamp -dMax is not triggered during a trace,
    debt tracks the exact signed discrepancy S * E_T - p* * T with zero drift. -/
theorem exact_telescoping_conservation (cfg : Config) (st : State) (ms : List Int)
    (hcfg : ValidConfig cfg) (hup : UpperDebtSafe cfg st)
    (hunsat : TraceUnsaturated cfg st ms) :
    (runTrace cfg st ms).1.debt - st.debt =
      scale32 * ((runTrace cfg st ms).2 : Int) - cfg.pStarQ32 * (ms.length : Int) := by
  induction ms generalizing st with
  | nil =>
      unfold runTrace
      simp only [List.length_nil, Int.ofNat_zero, Int.mul_zero, Int.sub_self]
  | cons m rest ih =>
      unfold runTrace
      unfold TraceUnsaturated at hunsat
      dsimp only at *
      have ⟨hlo, hrest_unsat⟩ := hunsat
      have ⟨_, hle_max, hup1⟩ := step_preserves_upper_debt_safe cfg st m hcfg hup
      have hdebt1 : (honeX24Step cfg st m).1.debt = stepNextDebtRaw cfg st m := by
        unfold honeX24Step
        dsimp only
        exact clampInt_eq_self _ (-cfg.dMaxQ32) cfg.dMaxQ32 hlo hle_max
      have hstep_eq : (honeX24Step cfg st m).1.debt - st.debt =
          scale32 * ((honeX24Step cfg st m).2 : Int) - cfg.pStarQ32 := by
        rw [hdebt1]
        unfold stepNextDebtRaw
        rw [Int.add_comm st.debt (stepDebtDelta cfg st m), Int.add_sub_cancel]
        exact stepDebtDelta_eq_esc cfg st m
      have hrest_eq := ih (honeX24Step cfg st m).1 hup1 hrest_unsat
      have htele := int_add_telescoping_eq hstep_eq hrest_eq
      rw [htele, List.length_cons, Int.natCast_add, Int.natCast_add]
      have hone : ((1 : Nat) : Int) = 1 := rfl
      rw [hone, Int.mul_add, Int.mul_add, Int.mul_one]
      rw [Int.add_comm (cfg.pStarQ32 * (rest.length : Int)) cfg.pStarQ32]
      exact int_sub_add_sub _ _ _ _

theorem unsaturated_window_two_sided_bound (cfg : Config) (st : State) (ms : List Int)
    (hcfg : ValidConfig cfg) (hbox : InBox cfg st) (hup : UpperDebtSafe cfg st)
    (hunsat : TraceUnsaturated cfg st ms) :
    -2 * cfg.dMaxQ32 ≤
      scale32 * ((runTrace cfg st ms).2 : Int) - cfg.pStarQ32 * (ms.length : Int) ∧
    scale32 * ((runTrace cfg st ms).2 : Int) - cfg.pStarQ32 * (ms.length : Int) ≤
      2 * cfg.dMaxQ32 := by
  have hcons := exact_telescoping_conservation cfg st ms hcfg hup hunsat
  have hboxEnd := trace_preserves_box cfg st ms hcfg hbox
  rw [← hcons]
  have hlo : -cfg.dMaxQ32 - cfg.dMaxQ32 ≤ (runTrace cfg st ms).1.debt - st.debt :=
    Int.sub_le_sub hboxEnd.2.2.1 hbox.2.2.2.1
  have hhi : (runTrace cfg st ms).1.debt - st.debt ≤ cfg.dMaxQ32 - (-cfg.dMaxQ32) :=
    Int.sub_le_sub hboxEnd.2.2.2.1 hbox.2.2.1
  have h2l : -2 * cfg.dMaxQ32 = -cfg.dMaxQ32 - cfg.dMaxQ32 := by
    rw [Int.neg_mul, Int.sub_eq_add_neg]
    have h2 : (2 : Int) * cfg.dMaxQ32 = cfg.dMaxQ32 + cfg.dMaxQ32 := by
      rw [show (2 : Int) = 1 + 1 by decide, Int.add_mul, Int.one_mul]
    rw [h2, Int.neg_add]
  have h2r : cfg.dMaxQ32 - (-cfg.dMaxQ32) = 2 * cfg.dMaxQ32 := by
    rw [Int.sub_neg, show (2 : Int) = 1 + 1 by decide, Int.add_mul, Int.one_mul]
  rw [h2l, ← h2r]
  exact ⟨hlo, hhi⟩

/-! ## 8. Anti-Windup Decoupling & Honest Step-Jump Lag Obstruction Theorems -/

/-- Anti-Windup Descent Theorem:
    Even when the hard debt cap forces esc = 0, a low margin (clamp m <= st.tau)
    still strictly decreases tau whenever st.tau > 0, preventing threshold freeze. -/
theorem anti_windup_hard_cap_still_descends (cfg : Config) (st : State) (m : Int)
    (hcfg : ValidConfig cfg) (hbox : InBox cfg st)
    (hcap : st.debt ≥ cfg.dHardQ32)
    (hlow : clampInt m 0 mMaxQ32 ≤ st.tau) :
    (honeX24Step cfg st m).2 = 0 ∧
    (honeX24Step cfg st m).1.tau ≤ st.tau ∧
    (0 < st.tau → (honeX24Step cfg st m).1.tau < st.tau) := by
  have hesc0 : (honeX24Step cfg st m).2 = 0 := by
    unfold honeX24Step stepEsc
    dsimp only
    rw [ite_true_eq hcap]
  have hq1 : stepQInd st m = 1 := by
    unfold stepQInd
    dsimp only
    rw [ite_true_eq hlow]
  have heta := (step_eta_and_tau_no_overflow cfg st m hcfg hbox).1
  have herr_pos : 1 ≤ stepErrQ16 cfg st m := by
    unfold stepErrQ16
    rw [hq1, ite_true_eq rfl]
    have hp2 : (cfg.pStarQ16 : Int) ≤ 65535 := Int.ofNat_le.mpr hcfg.2.1
    exact Int.le_trans (by decide : (1 : Int) ≤ scale16 - 65535)
      (int_sub_le_sub_left scale16 hp2)
  have hdtau_pos : 1 ≤ stepDeltaTau cfg st m := by
    unfold stepDeltaTau
    have h1 := Int.mul_le_mul_of_nonneg_left herr_pos (Int.le_trans (by decide) heta)
    rw [Int.mul_one] at h1
    exact Int.le_trans heta h1
  have hraw_lt : stepNextTauRaw cfg st m < st.tau := by
    unfold stepNextTauRaw
    exact int_sub_lt_of_pos (Int.lt_of_lt_of_le (by decide : (0 : Int) < 1) hdtau_pos)
  have hraw_le_max : stepNextTauRaw cfg st m ≤ mMaxQ32 :=
    Int.le_trans (Int.le_of_lt hraw_lt) hbox.2.1
  have hnotgt : ¬(stepNextTauRaw cfg st m > mMaxQ32) := Int.not_lt.mpr hraw_le_max
  refine ⟨hesc0, ?_, ?_⟩
  · unfold honeX24Step clampInt
    dsimp only
    by_cases hneg : stepNextTauRaw cfg st m < 0
    · rw [ite_true_eq hneg]
      exact hbox.1
    · rw [ite_false_eq hneg, ite_false_eq hnotgt]
      exact Int.le_of_lt hraw_lt
  · intro htau_pos
    unfold honeX24Step clampInt
    dsimp only
    by_cases hneg : stepNextTauRaw cfg st m < 0
    · rw [ite_true_eq hneg]
      exact htau_pos
    · rw [ite_false_eq hneg, ite_false_eq hnotgt]
      exact hraw_lt

def minEtaShift (cfg : Config) : Nat :=
  Nat.min (Nat.min cfg.etaSlow cfg.etaMed) (Nat.min cfg.etaFastDown cfg.etaFastUp)

/-- Honest Step-Jump Lag Obstruction Bound:
    Because the 24-byte controller stores no sample buffer and moves tau via
    scale-bounded Robbins-Monro steps, single-step upward growth is strictly
    capped by max(1, floor(scale / 2^(16 + minEtaShift))) * pStarQ16. -/
theorem step_jump_single_step_growth_obstruction (cfg : Config) (st : State) (m : Int)
    (hcfg : ValidConfig cfg) (hbox : InBox cfg st) :
    (honeX24Step cfg st m).1.tau - st.tau ≤
      (if fshr (stepScale st) (16 + minEtaShift cfg) < 1 then 1
       else fshr (stepScale st) (16 + minEtaShift cfg)) * (cfg.pStarQ16 : Int) := by
  have hmin_le : minEtaShift cfg ≤ stepEtaShift cfg st := by
    unfold minEtaShift stepEtaShift
    dsimp only
    have h_slow : minEtaShift cfg ≤ cfg.etaSlow :=
      Nat.le_trans (Nat.min_le_left (Nat.min cfg.etaSlow cfg.etaMed) (Nat.min cfg.etaFastDown cfg.etaFastUp))
                   (Nat.min_le_left cfg.etaSlow cfg.etaMed)
    have h_med : minEtaShift cfg ≤ cfg.etaMed :=
      Nat.le_trans (Nat.min_le_left (Nat.min cfg.etaSlow cfg.etaMed) (Nat.min cfg.etaFastDown cfg.etaFastUp))
                   (Nat.min_le_right cfg.etaSlow cfg.etaMed)
    have h_fd : minEtaShift cfg ≤ cfg.etaFastDown :=
      Nat.le_trans (Nat.min_le_right (Nat.min cfg.etaSlow cfg.etaMed) (Nat.min cfg.etaFastDown cfg.etaFastUp))
                   (Nat.min_le_left cfg.etaFastDown cfg.etaFastUp)
    have h_fu : minEtaShift cfg ≤ cfg.etaFastUp :=
      Nat.le_trans (Nat.min_le_right (Nat.min cfg.etaSlow cfg.etaMed) (Nat.min cfg.etaFastDown cfg.etaFastUp))
                   (Nat.min_le_right cfg.etaFastDown cfg.etaFastUp)
    split
    · exact h_fd
    · split
      · exact h_fu
      · split
        · exact h_med
        · exact h_slow
  have hsc := step_scale_bounds cfg st hbox
  have hsc0 : 0 ≤ stepScale st := Int.le_trans (by decide) hsc.1
  have hmono := fshr_mono_right (stepScale st) (16 + minEtaShift cfg)
                  (16 + stepEtaShift cfg st) hsc0 (Nat.add_le_add_left hmin_le 16)
  have heta_le : stepEtaQ16 cfg st ≤
      (if fshr (stepScale st) (16 + minEtaShift cfg) < 1 then 1
       else fshr (stepScale st) (16 + minEtaShift cfg)) := by
    unfold stepEtaQ16
    dsimp only
    by_cases h1 : fshr (stepScale st) (16 + stepEtaShift cfg st) < 1
    · rw [ite_true_eq h1]
      by_cases h2 : fshr (stepScale st) (16 + minEtaShift cfg) < 1
      · rw [ite_true_eq h2]; exact Int.le_refl 1
      · rw [ite_false_eq h2]; exact Int.not_lt.mp h2
    · rw [ite_false_eq h1]
      have hge1 : 1 ≤ fshr (stepScale st) (16 + stepEtaShift cfg st) := Int.not_lt.mp h1
      have hnot2 : ¬(fshr (stepScale st) (16 + minEtaShift cfg) < 1) :=
        Int.not_lt.mpr (Int.le_trans hge1 hmono)
      rw [ite_false_eq hnot2]
      exact hmono
  have heta_pos : 0 ≤ stepEtaQ16 cfg st :=
    Int.le_trans (by decide) (step_eta_and_tau_no_overflow cfg st m hcfg hbox).1
  have herr_ge : -(cfg.pStarQ16 : Int) ≤ stepErrQ16 cfg st m := by
    unfold stepErrQ16
    by_cases hq : stepQInd st m = 1
    · rw [ite_true_eq hq]
      have h1 := int_sub_le_sub_right (cfg.pStarQ16 : Int) (by decide : (0 : Int) ≤ scale16)
      rw [Int.zero_sub] at h1
      exact h1
    · rw [ite_false_eq hq, Int.zero_sub]
      exact Int.le_refl _
  have hneg_dtau : -(stepDeltaTau cfg st m) ≤ stepEtaQ16 cfg st * (cfg.pStarQ16 : Int) := by
    unfold stepDeltaTau
    have hmul := Int.mul_le_mul_of_nonneg_left herr_ge heta_pos
    rw [Int.mul_neg] at hmul
    exact int_neg_le_of_neg_le hmul
  have hp_nonneg : (0 : Int) ≤ (cfg.pStarQ16 : Int) := Int.natCast_nonneg cfg.pStarQ16
  have hbound := Int.mul_le_mul_of_nonneg_right heta_le hp_nonneg
  have hraw : stepNextTauRaw cfg st m - st.tau ≤
      (if fshr (stepScale st) (16 + minEtaShift cfg) < 1 then 1
       else fshr (stepScale st) (16 + minEtaShift cfg)) * (cfg.pStarQ16 : Int) := by
    unfold stepNextTauRaw
    have heq : (st.tau - stepDeltaTau cfg st m) - st.tau = -(stepDeltaTau cfg st m) := by
      rw [Int.sub_eq_add_neg, Int.sub_eq_add_neg, Int.add_comm st.tau (-stepDeltaTau cfg st m),
          Int.add_assoc, Int.add_right_neg, Int.add_zero]
    rw [heq]
    exact Int.le_trans hneg_dtau hbound
  have hrhs_nonneg : 0 ≤
      (if fshr (stepScale st) (16 + minEtaShift cfg) < 1 then 1
       else fshr (stepScale st) (16 + minEtaShift cfg)) * (cfg.pStarQ16 : Int) := by
    have h1 : 0 ≤ (if fshr (stepScale st) (16 + minEtaShift cfg) < 1 then 1
                   else fshr (stepScale st) (16 + minEtaShift cfg)) := by
      by_cases hlt : fshr (stepScale st) (16 + minEtaShift cfg) < 1
      · rw [ite_true_eq hlt]; decide
      · rw [ite_false_eq hlt]; exact Int.le_trans (by decide) (Int.not_lt.mp hlt)
    exact Int.mul_nonneg h1 hp_nonneg
  unfold honeX24Step clampInt
  dsimp only
  by_cases hlo : stepNextTauRaw cfg st m < 0
  · rw [ite_true_eq hlo]
    have h0 : 0 - st.tau ≤ 0 := by
      rw [Int.zero_sub]
      exact int_neg_nonpos_of_nonneg hbox.1
    exact Int.le_trans h0 hrhs_nonneg
  · rw [ite_false_eq hlo]
    by_cases hhi : stepNextTauRaw cfg st m > mMaxQ32
    · rw [ite_true_eq hhi]
      exact Int.le_trans (int_sub_le_sub_right st.tau (Int.le_of_lt hhi)) hraw
    · rw [ite_false_eq hhi]
      exact hraw

end HoneX24CausalCert
