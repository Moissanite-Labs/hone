/-
  HoneCore.ContractiveRefinement
  Pure-Init Lean 4.36.0 constructive proofs (zero Mathlib, literal [] axioms)
  for adaptive-depth iterative contractive refinement, geometric decay,
  a posteriori residual-halting bounds, and failure-boundary surprise reweighting
  w_t = 1 + p_t - pbar (unit-mean conservation, boundedness, flat invariance).
-/

import HoneCore.Arith

namespace HoneCore.Refinement

open HoneCore.Arith

/-- Natural-number geometric contraction induction:
    if q * d(k+1) ≤ p * d(k) for all k, then q^n * d(n) ≤ p^n * d(0). -/
theorem geometric_contraction_nat (p q : Nat) (d : Nat → Nat)
    (hstep : ∀ k, q * d (k + 1) ≤ p * d k) :
    ∀ n, q ^ n * d n ≤ p ^ n * d 0 := by
  intro n
  induction n with
  | zero =>
    rw [nat_pow_zero_af, nat_pow_zero_af, Nat.one_mul]
    exact Nat.le_refl (d 0)
  | succ k ih =>
    calc q ^ (k + 1) * d (k + 1)
        = (q ^ k * q) * d (k + 1) := by rw [nat_pow_succ_af]
      _ = q ^ k * (q * d (k + 1)) := nat_mul_assoc_af _ _ _
      _ ≤ q ^ k * (p * d k) := nat_mul_le_mul_left_af (q ^ k) (hstep k)
      _ = p * (q ^ k * d k) := by
          rw [Nat.mul_comm (q ^ k) (p * d k), nat_mul_assoc_af, Nat.mul_comm (d k) (q ^ k)]
      _ ≤ p * (p ^ k * d 0) := nat_mul_le_mul_left_af p ih
      _ = (p * p ^ k) * d 0 := (nat_mul_assoc_af _ _ _).symm
      _ = (p ^ k * p) * d 0 := by rw [Nat.mul_comm p (p ^ k)]
      _ = p ^ (k + 1) * d 0 := by rw [nat_pow_succ_af]

/-- Strict single-step residual decrease under strict contraction p < q and positive residual. -/
theorem strict_residual_descent (p q d0 d1 : Nat)
    (hpq : p < q) (hd0 : 0 < d0) (hstep : q * d1 ≤ p * d0) :
    d1 < d0 := by
  have h1 : p * d0 < q * d0 := nat_mul_lt_mul_right_af hpq hd0
  have h2 : q * d1 < q * d0 := Nat.lt_of_le_of_lt hstep h1
  exact nat_lt_of_mul_lt_mul_left_af h2

/-- Cleared-denominator geometric partial sum G(p, q, m) = ∑_{j=0}^{m-1} p^j q^{m-1-j}. -/
def geomPartialSum (p q : Nat) : Nat → Nat
  | 0 => 0
  | m + 1 => q * geomPartialSum p q m + p ^ m

/-- Exact telescoping identity (cleared-denominator Banach geometric series):
    (q - p) * geomPartialSum p q m + p^m = q^m  for all p ≤ q. -/
theorem geom_telescoping_identity (p q : Nat) (hpq : p ≤ q) :
    ∀ m, (q - p) * geomPartialSum p q m + p ^ m = q ^ m := by
  intro m
  induction m with
  | zero =>
    change (q - p) * 0 + 1 = 1
    rw [Nat.mul_zero, Nat.zero_add]
  | succ k ih =>
    unfold geomPartialSum
    rw [Nat.mul_add]
    have hcomm : (q - p) * (q * geomPartialSum p q k) =
        q * ((q - p) * geomPartialSum p q k) := by
      rw [← nat_mul_assoc_af, Nat.mul_comm (q - p) q, nat_mul_assoc_af]
    have hsplit : (q - p) * p ^ k + p ^ (k + 1) = q * p ^ k := by
      rw [nat_pow_succ_af, Nat.mul_comm (p ^ k) p, ← nat_add_mul_af, nat_sub_add_cancel_af hpq]
    calc (q - p) * (q * geomPartialSum p q k) + (q - p) * p ^ k + p ^ (k + 1)
        = q * ((q - p) * geomPartialSum p q k) + ((q - p) * p ^ k + p ^ (k + 1)) := by
            rw [hcomm, Nat.add_assoc]
      _ = q * ((q - p) * geomPartialSum p q k) + q * p ^ k := by rw [hsplit]
      _ = q * ((q - p) * geomPartialSum p q k + p ^ k) := (Nat.mul_add _ _ _).symm
      _ = q * q ^ k := by rw [ih]
      _ = q ^ k * q := Nat.mul_comm _ _
      _ = q ^ (k + 1) := (nat_pow_succ_af q k).symm

/--
  Banach a posteriori halting envelope (cleared integers):
  For contraction factor p ≤ q and any lookahead horizon m, the cumulative
  future drift S_m = geomPartialSum p q m * d_k satisfies:
  (q - p) * S_m ≤ q^m * d_k.
  Hence halting once d_k ≤ τ guarantees total remaining drift ≤ q / (q - p) · τ.
-/
theorem banach_halting_envelope (p q d : Nat) (hpq : p ≤ q) (m : Nat) :
    (q - p) * (geomPartialSum p q m * d) ≤ q ^ m * d := by
  have hid := geom_telescoping_identity p q hpq m
  have hle : (q - p) * geomPartialSum p q m ≤ q ^ m := by
    have h := Nat.le_add_right ((q - p) * geomPartialSum p q m) (p ^ m)
    rw [hid] at h
    exact h
  calc (q - p) * (geomPartialSum p q m * d)
      = ((q - p) * geomPartialSum p q m) * d := (nat_mul_assoc_af _ _ _).symm
    _ ≤ q ^ m * d := nat_mul_le_mul_right_af d hle

/-- Sum of a list of natural numbers (computable pure-Init helper). -/
def sumNat : List Nat → Nat
  | [] => 0
  | x :: xs => x + sumNat xs

/-- Length of a list of natural numbers (computable pure-Init helper, zero axioms). -/
def lenNat : List Nat → Nat
  | [] => 0
  | _ :: xs => lenNat xs + 1

/-- Map over List Nat (zero axioms). -/
def mapNat (f : Nat → Nat) : List Nat → List Nat
  | [] => []
  | x :: xs => f x :: mapNat f xs

/-- All elements satisfy predicate P (zero-axiom inductive predicate). -/
inductive AllNat (P : Nat → Prop) : List Nat → Prop where
  | nil : AllNat P []
  | cons {x xs} : P x → AllNat P xs → AllNat P (x :: xs)

theorem lenNat_map (f : Nat → Nat) : ∀ xs : List Nat, lenNat (mapNat f xs) = lenNat xs
  | [] => rfl
  | _ :: xs => congrArg (· + 1) (lenNat_map f xs)

/-- Scaled failure-boundary surprise weight:
    Given token tagger scores p_t ∈ [0, M] over T = lenNat ps tokens with total S = sumNat ps,
    the cleared integer numerator of w_t = 1 + p_t/M - pbar/M is:
    W_t = T * M + T * p_t - S (scale denominator = T * M). -/
def argWeightNum (T M S p : Nat) : Nat :=
  T * M + T * p - S

/-- Sum of list over mapped constant is length * c. -/
theorem sumNat_replicate_add (c : Nat) :
    ∀ xs : List Nat, sumNat (mapNat (fun x => c + x) xs) = lenNat xs * c + sumNat xs
  | [] => by
      change 0 = 0 * c + 0
      rw [Nat.zero_mul, Nat.add_zero]
  | x :: xs => by
      have ih := sumNat_replicate_add c xs
      change (c + x) + sumNat (mapNat (fun y => c + y) xs) = (lenNat xs + 1) * c + (x + sumNat xs)
      rw [ih, Nat.succ_mul, nat_add_four_swap, Nat.add_comm c (lenNat xs * c)]

/-- Scaling inside sumNat distributes out. -/
theorem sumNat_map_mul (k : Nat) :
    ∀ xs : List Nat, sumNat (mapNat (fun x => k * x) xs) = k * sumNat xs
  | [] => (Nat.mul_zero k).symm
  | x :: xs => by
      have ih := sumNat_map_mul k xs
      change k * x + sumNat (mapNat (fun y => k * y) xs) = k * (x + sumNat xs)
      rw [ih, ← Nat.mul_add]

/-- Upper bound on sum when every element satisfies p ≤ M: sumNat ps ≤ lenNat ps * M. -/
theorem sumNat_le_len_mul (M : Nat) :
    ∀ ps : List Nat, AllNat (fun p => p ≤ M) ps → sumNat ps ≤ lenNat ps * M
  | [], .nil => Nat.zero_le _
  | p :: ps, .cons hp hps => by
      have ih := sumNat_le_len_mul M ps hps
      change p + sumNat ps ≤ (lenNat ps + 1) * M
      rw [Nat.succ_mul, Nat.add_comm (lenNat ps * M) M]
      exact nat_add_le_add_af hp ih

/-- Helper for subtracting a constant S ≤ f x from each element in a list sum. -/
theorem sumNat_map_sub_const (S : Nat) (f : Nat → Nat) :
    ∀ xs : List Nat, AllNat (fun x => S ≤ f x) xs →
    sumNat (mapNat (fun x => f x - S) xs) + lenNat xs * S = sumNat (mapNat f xs)
  | [], .nil => by
      change 0 + 0 * S = 0
      rw [Nat.zero_mul, Nat.add_zero]
  | x :: xs, .cons hx hxs => by
      have ih := sumNat_map_sub_const S f xs hxs
      change (f x - S) + sumNat (mapNat (fun y => f y - S) xs) + (lenNat xs + 1) * S =
        f x + sumNat (mapNat f xs)
      rw [Nat.succ_mul]
      calc (f x - S) + sumNat (mapNat (fun y => f y - S) xs) + (lenNat xs * S + S)
          = (f x - S) + (sumNat (mapNat (fun y => f y - S) xs) + (lenNat xs * S + S)) := Nat.add_assoc _ _ _
        _ = (f x - S) + ((sumNat (mapNat (fun y => f y - S) xs) + lenNat xs * S) + S) :=
            congrArg ((f x - S) + ·) (Nat.add_assoc _ _ _).symm
        _ = (f x - S) + (sumNat (mapNat f xs) + S) := by rw [ih]
        _ = (f x - S) + (S + sumNat (mapNat f xs)) := congrArg ((f x - S) + ·) (Nat.add_comm _ _)
        _ = ((f x - S) + S) + sumNat (mapNat f xs) := (Nat.add_assoc _ _ _).symm
        _ = f x + sumNat (mapNat f xs) := by rw [nat_sub_add_cancel_af hx]

private theorem map_add_mul_comp (c k : Nat) :
    ∀ ps : List Nat,
    mapNat (fun p => c + k * p) ps = mapNat (fun x => c + x) (mapNat (fun p => k * p) ps)
  | [] => rfl
  | _ :: as => congrArg _ (map_add_mul_comp c k as)

private theorem allNat_const_le {S T M : Nat} (hS : S ≤ T * M) :
    ∀ ps : List Nat, AllNat (fun p => S ≤ T * M + T * p) ps
  | [] => .nil
  | p :: ps => .cons (Nat.le_trans hS (Nat.le_add_right (T * M) (T * p))) (allNat_const_le hS ps)

/--
  Exact unit-mean conservation of failure-boundary reweighting w_t = 1 + p_t - pbar:
  For any sequence of token probabilities p_t ∈ [0, M] of length T,
  ∑_{t=1}^T W_t = T · (T · M), i.e., mean(w_t) = 1 identically.
-/
theorem arg_weight_unit_mean_conservation (M : Nat) (ps : List Nat)
    (hbound : AllNat (fun p => p ≤ M) ps) :
    sumNat (mapNat (fun p => argWeightNum (lenNat ps) M (sumNat ps) p) ps) =
    lenNat ps * (lenNat ps * M) := by
  have hS : sumNat ps ≤ lenNat ps * M := sumNat_le_len_mul M ps hbound
  have hsub := sumNat_map_sub_const (sumNat ps) (fun p => lenNat ps * M + lenNat ps * p) ps
    (allNat_const_le hS ps)
  have hmap_add : sumNat (mapNat (fun p => lenNat ps * M + lenNat ps * p) ps) =
      lenNat ps * (lenNat ps * M) + lenNat ps * sumNat ps := by
    rw [map_add_mul_comp, sumNat_replicate_add, lenNat_map, sumNat_map_mul]
  have htot : sumNat (mapNat (fun p => argWeightNum (lenNat ps) M (sumNat ps) p) ps) +
      lenNat ps * sumNat ps =
      lenNat ps * (lenNat ps * M) + lenNat ps * sumNat ps := by
    unfold argWeightNum
    rw [hsub, hmap_add]
  exact nat_add_right_cancel_af htot

/--
  Exact boundedness envelope of failure-boundary reweighting:
  0 ≤ W_t ≤ 2 · (T · M) for every token score p_t ∈ [0, M].
-/
theorem arg_weight_upper_bound (T M S p : Nat) (hp : p ≤ M) :
    argWeightNum T M S p ≤ 2 * (T * M) := by
  unfold argWeightNum
  have h1 : T * M + T * p - S ≤ T * M + T * p := nat_sub_le_af _ _
  have h2 : T * p ≤ T * M := nat_mul_le_mul_left_af T hp
  have h3 : T * M + T * p ≤ T * M + T * M := Nat.add_le_add_left h2 (T * M)
  have h4 : T * M + T * M = 2 * (T * M) := (nat_two_mul_af (T * M)).symm
  exact Nat.le_trans h1 (h4 ▸ h3)

/--
  Exact flat-signal invariance of failure-boundary reweighting:
  If every token carries constant score c (so S = T * c),
  then W_t = T * M identically (weight = 1, zero spurious gradient distortion).
-/
theorem arg_weight_flat_invariance (T M c : Nat) :
    argWeightNum T M (T * c) c = T * M := by
  unfold argWeightNum
  exact nat_add_sub_cancel_af (T * M) (T * c)

end HoneCore.Refinement
