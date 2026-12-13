prelude
import Init.Core
import Init.Data.Int.Basic

namespace Harvard

-- A row is evaluated on a test vector. Decay acts on that vector.
-- Only the scalar identities actually used by the proofs are required.
structure Scalars (R : Type) where
  zero : R
  one : R
  add : R → R → R
  sub : R → R → R
  mul : R → R → R
  addZero : ∀ x, add x zero = x
  mulZero : ∀ x, mul x zero = zero
  mulOne : ∀ x, mul x one = x
  oneMul : ∀ x, mul one x = x
  cancel : ∀ x y, add x (sub y x) = y

variable {R V : Type} (s : Scalars R)

def update (dot : V → V → R) (decay : V → V) (row : V → R)
    (k : V) (v β : R) (x : V) : R :=
  s.add (row (decay x)) (s.mul (s.mul β (s.sub v (row k))) (dot k x))

theorem orthogonalRead (dot : V → V → R) (d : V → V) (r : V → R)
    (k x : V) (v β : R) (h : dot k x = s.zero) :
    update s dot d r k v β x = r (d x) := by
  unfold update
  rw [h, s.mulZero, s.addZero]

structure Split (V R : Type) (dot : V → V → R) where
  ctrl : V → V
  idem : ∀ x, ctrl (ctrl x) = ctrl x
  adj : ∀ x y, dot x (ctrl y) = dot (ctrl x) y

variable {dot : V → V → R} (p : Split V R dot) (o : V)

theorem controlFixed (x : V) (h : p.ctrl x = x) (y : V) :
    dot x (p.ctrl y) = dot x y := by rw [p.adj, h]

theorem controlPair (x y : V) :
    dot (p.ctrl x) (p.ctrl y) = dot (p.ctrl x) y :=
  controlFixed p _ (p.idem x) y

theorem keyOrthogonal (hz : ∀ x, dot o x = s.zero) (k x : V)
    (hk : p.ctrl k = o) : dot k (p.ctrl x) = s.zero := by
  rw [p.adj, hk, hz]

theorem protectedStep (hz : ∀ x, dot o x = s.zero) (d : V → V)
    (hd : ∀ x, d (p.ctrl x) = p.ctrl x) (r : V → R) (k x : V)
    (hk : p.ctrl k = o) (v β : R) :
    update s dot d r k v β (p.ctrl x) = r (p.ctrl x) := by
  rw [orthogonalRead s dot d r k _ v β (keyOrthogonal s p o hz k x hk), hd]

theorem protectedStream (hz : ∀ x, dot o x = s.zero)
    (d : Nat → V → V) (k : Nat → V) (v β : Nat → R)
    (hd : ∀ t x, d t (p.ctrl x) = p.ctrl x) (hk : ∀ t, p.ctrl (k t) = o)
    (r : Nat → V → R)
    (step : ∀ t x, r (t+1) x = update s dot (d t) (r t) (k t) (v t) (β t) x)
    (x : V) (n : Nat) : r n (p.ctrl x) = r 0 (p.ctrl x) := by
  induction n with
  | zero => rfl
  | succ t ih =>
    rw [step, protectedStep s p o hz _ (hd t) _ _ _ (hk t), ih]

-- An orthonormal sweep. Every row can have a different initial state and target.
theorem unitWrite (k : V) (h : dot k k = s.one) (r : V → R) (v : R) :
    update s dot (fun x => x) r k v s.one k = v := by
  unfold update
  rw [h, s.mulOne, s.oneMul, s.cancel]

theorem sweep (d : Nat) (e : Nat → V) (unit : ∀ i, i < d → dot (e i) (e i) = s.one)
    (orth : ∀ i j, i < j → j < d → dot (e j) (e i) = s.zero)
    (r : Nat → V → R) (v : Nat → R)
    (step : ∀ t x, r (t+1) x = update s dot (fun y => y) (r t) (e t) (v t) s.one x)
    (n i : Nat) (hn : n ≤ d) (hi : i < n) : r n (e i) = v i := by
  induction n with
  | zero => exact False.elim (Nat.not_lt_zero i hi)
  | succ t ih =>
    rw [step]
    cases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ hi) with
    | inl h =>
      rw [orthogonalRead s dot _ _ _ _ _ _ (orth i t h hn)]
      exact ih (Nat.le_of_succ_le hn) h
    | inr h =>
      rw [h]
      exact unitWrite s _ (unit t hn) _ _

theorem zeroResidual (d : Nat) (e : Nat → V) (unit : ∀ i, i < d → dot (e i) (e i) = s.one)
    (orth : ∀ i j, i < j → j < d → dot (e j) (e i) = s.zero)
    (r : Nat → V → R)
    (step : ∀ t x, r (t+1) x = update s dot (fun y => y) (r t) (e t) s.zero s.one x)
    (n i : Nat) (hn : n ≤ d) (hi : i < n) : r n (e i) = s.zero :=
  sweep s d e unit orth r (fun _ => s.zero) step n i hn hi

-- Once the product is zero on a spanning set, any further right factors
-- preserve zero. Extensionality here is the basis test for linear rows.
theorem residualTail (r : Nat → V → R) (d : Nat) (e : Nat → V)
    (basis : (∀ i, i < d → r d (e i) = s.zero) → ∀ x, r d x = s.zero)
    (swept : ∀ i, i < d → r d (e i) = s.zero)
    (factor : Nat → V → V)
    (tail : ∀ t x, r (d+t+1) x = r (d+t) (factor t x))
    (n : Nat) (x : V) : r (d+n) x = s.zero := by
  induction n generalizing x with
  | zero => exact basis swept x
  | succ t ih =>
    rw [Nat.add_succ, tail]
    exact ih _

theorem shortSweep (d : Nat) (e : Nat → V) (orth : ∀ i j, i < j → j < d → dot (e i) (e j) = s.zero)
    (r : Nat → V → R) (v : Nat → R)
    (step : ∀ t x, r (t+1) x = update s dot (fun y => y) (r t) (e t) (v t) s.one x)
    (n j : Nat) (hj : j < d) (h : n ≤ j) : r n (e j) = r 0 (e j) := by
  induction n with
  | zero => rfl
  | succ t ih =>
    rw [step, orthogonalRead s dot _ _ _ _ _ _ (orth t j h hj)]
    exact ih (Nat.le_of_succ_le h)

-- Numerators of a row times (||k||² I - k kᵀ).
def contract (x y a b : Int) : Int × Int :=
  ((a*a+b*b)*x - (x*a+y*b)*a, (a*a+b*b)*y - (x*a+y*b)*b)

theorem independentResidual :
    let u := contract 0 1 1 0
    contract u.1 u.2 1 1 = (-1, 1) := rfl

theorem decayLeak : (2 : Int) * 1 ≠ 2 * 2 := by decide
theorem keyLeak : contract 1 0 1 1 = (1, -1) := rfl

-- Scores are shifted and scaled together to nonnegative integers.
def Separated {I : Type} (win : I → Prop) (z : I → Nat) : Prop :=
  ∀ i j, win i → ¬win j → z j < z i

theorem cancelRight {a b c : Nat} (h : a+b ≤ c+b) : a ≤ c := by
  induction b with
  | zero => exact h
  | succ b ih => exact ih (Nat.le_of_succ_le_succ h)

theorem gapSurvives (a b a' b' radius gap : Nat)
    (clean : b + gap ≤ a) (small : radius + radius < gap)
    (down : a ≤ a' + radius) (up : b' ≤ b + radius) : b' < a' := by
  have h := Nat.add_lt_add_left small b
  rw [← Nat.add_assoc] at h
  have pair := Nat.lt_of_le_of_lt (Nat.add_le_add_right up radius)
    (Nat.lt_of_lt_of_le h (Nat.le_trans clean down))
  apply cancelRight (b := radius)
  rw [Nat.succ_add]
  exact pair

theorem stableTopK {I : Type} (win : I → Prop) (z z' : I → Nat)
    (radius gap : Nat) (clean : ∀ i j, win i → ¬win j → z j + gap ≤ z i)
    (small : radius + radius < gap)
    (bounded : ∀ i, z i ≤ z' i + radius ∧ z' i ≤ z i + radius) :
    Separated win z' := fun i j hi hj =>
  gapSurvives _ _ _ _ radius gap (clean i j hi hj) small (bounded i).1 (bounded j).2

theorem noExchange {I : Type} (a b : I → Prop) (z : I → Nat)
    (ha : Separated a z) (hb : Separated b z) (i j : I)
    (ai : a i) (bi : ¬b i) (bj : b j) (aj : ¬a j) : False :=
  Nat.lt_asymm (ha i j ai aj) (hb j i bj bi)

theorem boundaryTie (b r : Nat) : b + (r+r) = (b+r)+r :=
  (Nat.add_assoc b r r).symm

-- The data score can move arbitrarily far past the fixed control score.
def bypass (ctrl data : Nat) : Nat × Nat := (ctrl, data)

theorem bypassFlip (c m : Nat) (pos : 0 < c) :
    (bypass c 0).2 < (bypass c 0).1 ∧
    (bypass c (c + (m+1))).1 + m < (bypass c (c + (m+1))).2 :=
  ⟨pos, Nat.add_lt_add_left (Nat.lt_succ_self m) c⟩

theorem cappedRouter (c m g : Nat) (safe : g < c) :
    (bypass c (if m ≤ g then m else g)).2 < (bypass c (if m ≤ g then m else g)).1 :=
  by
    change (if m ≤ g then m else g) < c
    cases Nat.le_total m g with
    | inl h => rw [ite_eq_left h]; exact Nat.lt_of_le_of_lt h safe
    | inr h =>
      cases Nat.lt_or_eq_of_le h with
      | inl lt => rw [ite_eq_right (Nat.not_le_of_gt lt)]; exact safe
      | inr eq => rw [eq, ite_eq_left (Nat.le_refl m)]; rw [eq] at safe; exact safe

theorem gainBudget (x cap gain gap : Nat) (hx : x ≤ cap)
    (hg : gain * cap + gain * cap < gap) : gain * x + gain * x < gap :=
  Nat.lt_of_le_of_lt (Nat.add_le_add (Nat.mul_le_mul_left gain hx)
    (Nat.mul_le_mul_left gain hx)) hg

theorem convexCap (a b x y cap : Nat) (hx : x ≤ cap) (hy : y ≤ cap) :
    a*x + b*y ≤ (a+b)*cap := by
  rw [Nat.mul_comm (a+b), Nat.mul_add, Nat.mul_comm cap a, Nat.mul_comm cap b]
  exact Nat.add_le_add (Nat.mul_le_mul_left a hx) (Nat.mul_le_mul_left b hy)

theorem stableResidual (x : Nat → Nat) (cap : Nat) (start : x 0 ≤ cap)
    (step : ∀ t, x (t+1) + x (t+1) ≤ x t + cap) (n : Nat) : x n ≤ cap := by
  induction n with
  | zero => exact start
  | succ t ih =>
    have h := Nat.le_trans (step t) (Nat.add_le_add_right ih cap)
    cases Nat.le_total (x (t+1)) cap with
    | inl ok => exact ok
    | inr rev =>
      exact cancelRight
        (Nat.le_trans (Nat.add_le_add_left rev (x (t+1))) h)

-- Cleared-denominator circle identity for t² = n+1. At t = 0 the
-- Cayley image is the pole (0,1). The first square contributes 4t².
theorem cayleyCircle (n : Nat) :
    n*n + ((n+1)+(n+1) + ((n+1)+(n+1))) = (n+2)*(n+2) := by
  rw [Nat.mul_succ (n+2) (n+1), Nat.mul_succ (n+2) n, Nat.succ_mul (n+1) n,
    Nat.succ_mul n n, Nat.add_assoc (n*n), Nat.add_assoc (n*n)]
  have h : (n+1)+(n+1) = (n+n)+2 := by rw [Nat.succ_add]; rfl
  rw [Nat.add_assoc (n*n), h, Nat.add_assoc (n+n) (n+2), Nat.add_assoc (n+n) 2,
    Nat.add_comm 2, Nat.succ_add (n+1) (n+2), Nat.succ_add n (n+2)]
  rfl

theorem periodThree :
    (1 : Int)*1 + (-2)*(-2) + 1*1 = 2*2 + (-1)*(-1) + (-1)*(-1) := rfl

-- Four samples, with equal-magnitude opposite phases.
theorem checkerboard (m : Nat) : (m+m) - (m+m) = 0 := Nat.sub_self _
theorem boxDC (m : Nat) : (m+m)+(m+m) = m*4 := by
  rw [show 4 = 2+2 from rfl, Nat.mul_add, Nat.mul_two]

theorem tikEquation (lam a x : Nat) :
    lam * x + a * x = (lam+a)*x := by
  rw [Nat.mul_comm (lam+a), Nat.mul_add, Nat.mul_comm x, Nat.mul_comm x a]

theorem tikComplement (lam a : Nat) : (lam+a) - lam = a := by
  induction lam with
  | zero => rw [Nat.zero_add]; rfl
  | succ n ih => rw [Nat.succ_add, Nat.succ_sub_succ_eq_sub]; exact ih

theorem tikLoss (lam a : Nat) (ha : 0 < a) : lam < lam+a :=
  Nat.lt_add_of_pos_right ha

theorem weakMode (lam a q : Nat) (h : q*lam ≤ a) : (q+1)*lam ≤ lam+a := by
  rw [Nat.succ_mul, Nat.add_comm lam a]
  exact Nat.add_le_add_right h lam

theorem principalLoss (lam a q : Nat) (h : q*a ≤ lam) : (q+1)*a ≤ lam+a := by
  rw [Nat.succ_mul]
  exact Nat.add_le_add_right h a

theorem roundingMargin (base : Nat) :
    base + 1 < base + 2 ∧ 1 + 1 < (3 : Nat) :=
  ⟨Nat.lt_succ_self _, Nat.lt_succ_self _⟩

-- Verify nearest-even ties in the binade with spacing four. Offset two
-- rounds down to the even significand and three rounds up.
def roundFour (n : Nat) : Nat := if n ≤ 2 then 0 else 4

theorem roundingFlip : roundFour 0 < roundFour 3 ∧ roundFour 1 = roundFour 2 :=
  ⟨by decide, rfl⟩

-- Conditional counts use a common denominator. A differing output cell
-- witnesses an observable binary event on any finite alphabet.
def event {Y : Type} [DecidableEq Y] (y z : Y) : Bool :=
  if z = y then true else false

theorem cellReadout {X Y : Type} [DecidableEq Y] (rows : X → Y → Nat)
    (u v : X) (y : Y) (h : rows u y ≠ rows v y) :
    Exists (fun read : Y → Bool => read y = true ∧ (∀ z, z ≠ y → read z = false) ∧
      (if read y then rows u y else 0) ≠ (if read y then rows v y else 0)) := by
  have hit : event y y = true := ite_eq_left rfl
  exact ⟨event y, hit, fun _ miss => ite_eq_right miss, by rw [hit]; exact h⟩

-- The sum of positive differences dominates the difference on any subset.
def total (f : Nat → Nat) (n : Nat) : Nat :=
  Nat.rec 0 (fun i acc => acc + f i) n

def count (f : Nat → Nat) (read : Nat → Bool) (n : Nat) : Nat :=
  total (fun i => if read i then f i else 0) n

theorem recoverCount (a b : Nat) (h : a ≤ b) : b - a + a = b := by
  induction a generalizing b with
  | zero => rfl
  | succ a ih =>
    cases b with
    | zero => exact False.elim (Nat.not_lt_zero a h)
    | succ b =>
      rw [Nat.succ_sub_succ, Nat.add_succ, ih b (Nat.le_of_succ_le_succ h)]

theorem cellVariation (a b : Nat) (keep : Bool) :
    (if keep then b else 0) ≤ (if keep then a else 0) + (b-a) := by
  cases keep with
  | false => exact Nat.zero_le _
  | true =>
    change b ≤ a + (b-a)
    cases Nat.le_total a b with
    | inl ab =>
      rw [Nat.add_comm]
      exact Nat.le_of_eq (recoverCount a b ab).symm
    | inr ba => exact Nat.le_trans ba (Nat.le_add_right _ _)

theorem finiteVariation (p q : Nat → Nat) (read : Nat → Bool) (n : Nat) :
    count q read n ≤ count p read n + total (fun j => q j - p j) n := by
  induction n with
  | zero => exact Nat.le_refl 0
  | succ i ih =>
    have h := Nat.add_le_add ih (cellVariation (p i) (q i) (read i))
    rw [Nat.add_assoc, ← Nat.add_assoc (total _ i), Nat.add_comm (total _ i),
      Nat.add_assoc (if read i then p i else 0), ← Nat.add_assoc] at h
    exact h


-- Binary readout of two equal-sized conditional histograms.
-- fp and fn are mistakes, tp + fn = mass. Gap is the event probability
-- difference measured in units of 1/mass.
theorem eventIdentity (mass fp fn tp gap : Nat) (row : tp + fn = mass)
    (event : fp + gap = tp) : fp + fn + gap = mass := by
  rw [Nat.add_right_comm, event, row]

theorem usefulReadout (mass fp fn tp : Nat) (row : tp + fn = mass)
    (useful : fp + fn < mass) : fp < tp := by
  rw [← row] at useful
  apply cancelRight (b := fn)
  rw [Nat.succ_add]
  exact useful

theorem independentRisk (mass fp fn tp : Nat) (row : tp + fn = mass)
    (same : fp = tp) : fp + fn = mass := by rw [same, row]

theorem variationBound (mass fp fn tp tv : Nat) (row : tp + fn = mass)
    (bound : tp ≤ fp + tv) : mass ≤ fp + fn + tv := by
  rw [← row, Nat.add_right_comm fp fn tv]
  exact Nat.add_le_add_right bound fn

theorem finiteDistortion (p q : Nat → Nat) (read : Nat → Bool) (n mass fn : Nat)
    (miss : count q read n + fn = mass) :
    mass ≤ count p read n + fn + total (fun j => q j - p j) n :=
  variationBound _ _ _ _ _ miss (finiteVariation p q read n)

-- Even a decoder randomising on erasure loses one of each erased pair.
theorem erasureTradeoff (seen lost left right err : Nat)
    (split : left + right = lost) (mistakes : left + right ≤ err) :
    seen + lost ≤ err + seen := by
  rw [Nat.add_comm seen, ← split]
  exact Nat.add_le_add_right mistakes seen

theorem erasureSharp (seen left right : Nat) :
    (seen + left) + (seen + right) + (left + right) =
      (seen + (left + right)) + (seen + (left + right)) := by
  rw [Nat.add_assoc seen left, Nat.add_left_comm left seen, ← Nat.add_assoc seen seen,
    Nat.add_assoc (seen + seen), Nat.add_assoc seen (left + right),
    Nat.add_left_comm (left + right) seen, Nat.add_assoc seen seen]

-- Joint counts (3,0,1), (0,3,1). Likelihood ratios on support are
-- 2,1,2,1, giving 2^(8 I) = 64. All products below are integers.
theorem erasureInformation :
    (3*8)*(3*8)*(3*8)*(1*8)*(3*8)*(3*8)*(3*8)*(1*8) =
      (64 : Nat)*((4*3)*(4*3)*(4*3)*(4*2)*(4*3)*(4*3)*(4*3)*(4*2)) := rfl

def permit (trusted request : Bool) : Bool := if trusted then request else false

theorem taintIsolation (a b : Bool) : permit false a = permit false b := rfl
theorem authorisedUtility (b : Bool) : permit true b = b := rfl

end Harvard
#print axioms Harvard.orthogonalRead
#print axioms Harvard.controlFixed
#print axioms Harvard.controlPair
#print axioms Harvard.keyOrthogonal
#print axioms Harvard.protectedStep
#print axioms Harvard.protectedStream
#print axioms Harvard.unitWrite
#print axioms Harvard.sweep
#print axioms Harvard.zeroResidual
#print axioms Harvard.residualTail
#print axioms Harvard.shortSweep
#print axioms Harvard.independentResidual
#print axioms Harvard.decayLeak
#print axioms Harvard.keyLeak
#print axioms Harvard.cancelRight
#print axioms Harvard.gapSurvives
#print axioms Harvard.stableTopK
#print axioms Harvard.noExchange
#print axioms Harvard.boundaryTie
#print axioms Harvard.bypassFlip
#print axioms Harvard.cappedRouter
#print axioms Harvard.gainBudget
#print axioms Harvard.convexCap
#print axioms Harvard.stableResidual
#print axioms Harvard.cayleyCircle
#print axioms Harvard.periodThree
#print axioms Harvard.checkerboard
#print axioms Harvard.boxDC
#print axioms Harvard.tikEquation
#print axioms Harvard.tikComplement
#print axioms Harvard.tikLoss
#print axioms Harvard.weakMode
#print axioms Harvard.principalLoss
#print axioms Harvard.roundingMargin
#print axioms Harvard.roundingFlip
#print axioms Harvard.cellReadout
#print axioms Harvard.recoverCount
#print axioms Harvard.cellVariation
#print axioms Harvard.finiteVariation
#print axioms Harvard.eventIdentity
#print axioms Harvard.usefulReadout
#print axioms Harvard.independentRisk
#print axioms Harvard.variationBound
#print axioms Harvard.finiteDistortion
#print axioms Harvard.erasureTradeoff
#print axioms Harvard.erasureSharp
#print axioms Harvard.erasureInformation
#print axioms Harvard.taintIsolation
#print axioms Harvard.authorisedUtility
