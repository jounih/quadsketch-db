-- DiagonalPolarizationSketch.lean
-- Pure Lean 4.37.1 core (Init), zero Mathlib, zero sorry, zero axioms, zero native_decide.
-- Machine-checks Theorems 4 & 5 (Diagonal Polarization & Dealerless 3-Bit GF(16) 3PC):
--   1. Odd-Characteristic 0-Bit Theorem (`odd_char_zero_comm_mul` & `odd_mod_zero_comm_mul`):
--      For a + b + c = 0 (over Int or mod odd p), 2 * (a * b) = c^2 - a^2 - b^2 -> 0 bits!
--   2. Characteristic-2 Cross-Term Identity (`char2_cross_term_zero_comm`) and
--      Alternating Bilinear Form 0-Bit Theorem (`char2_alternating_form4_zero_comm`).
--   3. Exact GF(16) (x^4 + x + 1) Diagonal Polarization (`gf16_exact_diagonal_polarization`),
--      linearity of Frobenius diagonal map (`gf16DiagMap_linear`), abstract share reduction
--      (`gf16_from_and_shares`), AND direct composition with the Dealerless
--      Pairwise-Key Masked Quadratic (4, 3) 3PC proving exact 3-bit dealerless 1-round
--      zero-leakage GF(16) multiplication across all 2^14 = 16,384 (a, b, keys) states,
--      plus unique-preimage zero-leakage bijections for A, B, C, and Eavesdropper!

namespace DiagonalPolarizationSketch

-- ============================================================================
-- 1. Odd-Characteristic 0-Bit Multiplication Theorem (Pure Zero-Axiom Int Proof!)
-- ============================================================================

private theorem nat_add4_swap (a b c d : Nat) : (a + b) + (c + d) = (a + c) + (b + d) := by
  rw [Nat.add_assoc, ← Nat.add_assoc b c d, Nat.add_comm b c, Nat.add_assoc c b d, ← Nat.add_assoc]

private theorem nat_rdistrib (a b c : Nat) : (a + b) * c = a * c + b * c := by
  rw [Nat.mul_comm, Nat.left_distrib, Nat.mul_comm c a, Nat.mul_comm c b]

private theorem nat_mul_assoc (a b c : Nat) : (a * b) * c = a * (b * c) := by
  induction c with
  | zero => rw [Nat.mul_zero, Nat.mul_zero, Nat.mul_zero]
  | succ c ih =>
    change (a * b) * c + a * b = a * (b * c + b)
    rw [Nat.left_distrib, ih]

private theorem nat_add_right_cancel : ∀ {x y k : Nat}, x + k = y + k → x = y := by
  intro x y k hk
  induction k with
  | zero => exact hk
  | succ k ih => exact ih (Nat.succ.inj hk)

private theorem subNatNat_of_add_right (a b k : Nat) :
    Int.subNatNat (a + k) (b + k) = Int.subNatNat a b := by
  induction k with
  | zero => rfl
  | succ k ih =>
    have h1 : (b + k).succ - (a + k).succ = (b + k) - (a + k) := Nat.succ_sub_succ _ _
    have h2 : (a + k).succ - (b + k).succ = (a + k) - (b + k) := Nat.succ_sub_succ _ _
    change Int.subNatNat (a + k).succ (b + k).succ = Int.subNatNat a b
    unfold Int.subNatNat at ih ⊢
    rw [h1, h2]
    exact ih

private theorem subNatNat_eq_of_cross (p q r s : Nat) (h : p + s = r + q) :
    Int.subNatNat p q = Int.subNatNat r s := by
  have h1 := subNatNat_of_add_right p q s
  have h2 := subNatNat_of_add_right r s q
  rw [← h1, ← h2, h, Nat.add_comm q s]

private theorem subNatNat_zero_r (m : Nat) : Int.subNatNat m 0 = Int.ofNat m := by
  unfold Int.subNatNat
  rw [Nat.zero_sub, Nat.sub_zero]

private theorem subNatNat_zero_l (m : Nat) : Int.subNatNat 0 (Nat.succ m) = Int.negSucc m := by
  unfold Int.subNatNat
  rw [Nat.sub_zero]

private theorem subNatNat_eq_zero_imp (p q : Nat) (h : Int.subNatNat p q = 0) : p = q := by
  induction p generalizing q with
  | zero =>
    cases q with
    | zero => rfl
    | succ q => rw [subNatNat_zero_l] at h; exact Int.noConfusion h
  | succ p ih =>
    cases q with
    | zero => rw [subNatNat_zero_r] at h; cases h
    | succ q =>
      have hs : Int.subNatNat (p + 1) (q + 1) = Int.subNatNat p q := subNatNat_of_add_right p q 1
      exact congrArg Nat.succ (ih q (Eq.trans hs.symm h))

private def intPos : Int → Nat
  | Int.ofNat m => m
  | Int.negSucc _ => 0

private def intNeg : Int → Nat
  | Int.ofNat _ => 0
  | Int.negSucc m => Nat.succ m

private theorem int_eq_subNatNat (x : Int) : x = Int.subNatNat (intPos x) (intNeg x) := by
  cases x with
  | ofNat m => exact (subNatNat_zero_r m).symm
  | negSucc m => exact (subNatNat_zero_l m).symm

private theorem intPos_neg_rel (p q : Nat) :
    intPos (Int.subNatNat p q) + q = p + intNeg (Int.subNatNat p q) := by
  induction p generalizing q with
  | zero =>
    cases q with
    | zero => rfl
    | succ q => rw [subNatNat_zero_l]; dsimp [intPos, intNeg]
  | succ p ih =>
    cases q with
    | zero =>
      rw [subNatNat_zero_r]
      change Nat.succ p + 0 = Nat.succ p + 0
      rfl
    | succ q =>
      rw [subNatNat_of_add_right p q 1]
      rw [Nat.add_succ, Nat.succ_add]
      exact congrArg Nat.succ (ih q)

private theorem add_to_subNatNat (x y : Int) :
    x + y = Int.subNatNat (intPos x + intPos y) (intNeg x + intNeg y) := by
  cases x with
  | ofNat m =>
    cases y with
    | ofNat n =>
      change Int.ofNat (m + n) = Int.subNatNat (m + n) (0 + 0)
      exact (subNatNat_zero_r (m + n)).symm
    | negSucc n =>
      change Int.subNatNat m (Nat.succ n) = Int.subNatNat (m + 0) (0 + Nat.succ n)
      rw [Nat.add_zero, Nat.zero_add]
  | negSucc m =>
    cases y with
    | ofNat n =>
      change Int.subNatNat n (Nat.succ m) = Int.subNatNat (0 + n) (Nat.succ m + 0)
      rw [Nat.zero_add, Nat.add_zero]
    | negSucc n =>
      change Int.negSucc (Nat.succ (m + n)) = Int.subNatNat (0 + 0) (Nat.succ m + Nat.succ n)
      rw [Nat.zero_add, Nat.add_succ, Nat.succ_add]
      exact (subNatNat_zero_l (Nat.succ (m + n))).symm

private theorem subNatNat_add (a b c d : Nat) :
    Int.subNatNat a b + Int.subNatNat c d = Int.subNatNat (a + c) (b + d) := by
  rw [add_to_subNatNat]
  apply subNatNat_eq_of_cross
  rw [nat_add4_swap, intPos_neg_rel a b, intPos_neg_rel c d, nat_add4_swap]

private theorem subNatNat_neg (a b : Nat) :
    -(Int.subNatNat a b) = Int.subNatNat b a := by
  induction a generalizing b with
  | zero =>
    cases b with
    | zero => rfl
    | succ b => rw [subNatNat_zero_l, subNatNat_zero_r]; rfl
  | succ a ih =>
    cases b with
    | zero => rw [subNatNat_zero_r, subNatNat_zero_l]; rfl
    | succ b => rw [subNatNat_of_add_right a b 1, subNatNat_of_add_right b a 1]; exact ih b

private theorem mul_to_subNatNat (x y : Int) :
    x * y = Int.subNatNat (intPos x * intPos y + intNeg x * intNeg y)
                          (intPos x * intNeg y + intNeg x * intPos y) := by
  cases x with
  | ofNat m =>
    cases y with
    | ofNat n =>
      change Int.ofNat (m * n) = Int.subNatNat (m * n + 0 * 0) (m * 0 + 0 * n)
      rw [Nat.mul_zero, Nat.zero_mul, Nat.add_zero, Nat.add_zero]
      exact (subNatNat_zero_r (m * n)).symm
    | negSucc n =>
      change Int.negOfNat (m * Nat.succ n) = Int.subNatNat (m * 0 + 0 * Nat.succ n) (m * Nat.succ n + 0 * 0)
      rw [Nat.mul_zero, Nat.zero_mul, Nat.add_zero, Nat.add_zero]
      cases m * Nat.succ n with
      | zero => rfl
      | succ k => exact (subNatNat_zero_l k).symm
  | negSucc m =>
    cases y with
    | ofNat n =>
      change Int.negOfNat (Nat.succ m * n) = Int.subNatNat (0 * n + Nat.succ m * 0) (0 * 0 + Nat.succ m * n)
      rw [Nat.zero_mul, Nat.mul_zero, Nat.add_zero, Nat.zero_add]
      cases Nat.succ m * n with
      | zero => rfl
      | succ k => exact (subNatNat_zero_l k).symm
    | negSucc n =>
      change Int.ofNat (Nat.succ m * Nat.succ n) = Int.subNatNat (0 * 0 + Nat.succ m * Nat.succ n) (0 * Nat.succ n + Nat.succ m * 0)
      rw [Nat.zero_mul, Nat.zero_mul, Nat.mul_zero, Nat.zero_add, Nat.add_zero]
      exact (subNatNat_zero_r (Nat.succ m * Nat.succ n)).symm

private theorem subNatNat_mul_aux (a b c d p1 q1 p2 q2 : Nat)
    (h1 : p1 + b = a + q1) (h2 : p2 + d = c + q2) :
    (p1 * p2 + q1 * q2) + (a * d + b * c) = (a * c + b * d) + (p1 * q2 + q1 * p2) := by
  apply nat_add_right_cancel (k := b * p2 + a * q2)
  have hswap3 : ∀ x y z : Nat, (x + y) + z = (x + z) + y := by
    intro x y z; rw [Nat.add_assoc, Nat.add_comm y z, ← Nat.add_assoc]
  calc ((p1 * p2 + q1 * q2) + (a * d + b * c)) + (b * p2 + a * q2)
    _ = ((p1 * p2 + q1 * q2) + (b * p2 + a * q2)) + (a * d + b * c) := hswap3 _ _ _
    _ = ((p1 * p2 + b * p2) + (q1 * q2 + a * q2)) + (a * d + b * c) := by
          rw [nat_add4_swap (p1 * p2) (q1 * q2) (b * p2) (a * q2)]
    _ = ((p1 + b) * p2 + (a + q1) * q2) + (a * d + b * c) := by
          rw [← nat_rdistrib p1 b p2, Nat.add_comm (q1 * q2) (a * q2), ← nat_rdistrib a q1 q2]
    _ = ((a + q1) * p2 + (p1 + b) * q2) + (a * d + b * c) := by rw [h1]
    _ = ((a * p2 + q1 * p2) + (p1 * q2 + b * q2)) + (a * d + b * c) := by
          rw [nat_rdistrib a q1 p2, nat_rdistrib p1 b q2]
    _ = ((a * p2 + b * q2) + (q1 * p2 + p1 * q2)) + (a * d + b * c) := by
          rw [Nat.add_comm (p1 * q2) (b * q2), nat_add4_swap (a * p2) (q1 * p2) (b * q2) (p1 * q2)]
    _ = ((a * p2 + b * q2) + (a * d + b * c)) + (p1 * q2 + q1 * p2) := by
          rw [Nat.add_assoc (a * p2 + b * q2), Nat.add_comm (q1 * p2 + p1 * q2), ← Nat.add_assoc,
              Nat.add_comm (q1 * p2) (p1 * q2)]
    _ = ((a * p2 + a * d) + (b * c + b * q2)) + (p1 * q2 + q1 * p2) := by
          rw [nat_add4_swap (a * p2) (b * q2) (a * d) (b * c), Nat.add_comm (b * q2) (b * c)]
    _ = (a * (p2 + d) + b * (c + q2)) + (p1 * q2 + q1 * p2) := by
          rw [← Nat.left_distrib a p2 d, ← Nat.left_distrib b c q2]
    _ = (a * (c + q2) + b * (p2 + d)) + (p1 * q2 + q1 * p2) := by rw [h2]
    _ = ((a * c + a * q2) + (b * p2 + b * d)) + (p1 * q2 + q1 * p2) := by
          rw [Nat.left_distrib a c q2, Nat.left_distrib b p2 d]
    _ = ((a * c + b * d) + (b * p2 + a * q2)) + (p1 * q2 + q1 * p2) := by
          rw [Nat.add_comm (b * p2) (b * d), nat_add4_swap (a * c) (a * q2) (b * d) (b * p2),
              Nat.add_comm (a * q2) (b * p2)]
    _ = ((a * c + b * d) + (p1 * q2 + q1 * p2)) + (b * p2 + a * q2) := by
          rw [Nat.add_assoc (a * c + b * d), Nat.add_comm (b * p2 + a * q2), ← Nat.add_assoc]

private theorem subNatNat_mul (a b c d : Nat) :
    Int.subNatNat a b * Int.subNatNat c d = Int.subNatNat (a * c + b * d) (a * d + b * c) := by
  rw [mul_to_subNatNat]
  apply subNatNat_eq_of_cross
  exact subNatNat_mul_aux a b c d _ _ _ _ (intPos_neg_rel a b) (intPos_neg_rel c d)

private theorem subNatNat_sub (a b c d : Nat) :
    Int.subNatNat a b - Int.subNatNat c d = Int.subNatNat (a + d) (b + c) := by
  rw [Int.sub_eq_add_neg, subNatNat_neg, subNatNat_add]

theorem odd_char_zero_comm_mul (a b c : Int) (h : a + b + c = 0) :
    2 * (a * b) = c * c - a * a - b * b := by
  have ha := int_eq_subNatNat a
  have hb := int_eq_subNatNat b
  have hc := int_eq_subNatNat c
  rw [ha, hb, hc] at h ⊢
  generalize intPos a = a1, intNeg a = a2, intPos b = b1, intNeg b = b2, intPos c = c1, intNeg c = c2 at h ⊢
  rw [subNatNat_add, subNatNat_add] at h
  have hsum : a1 + b1 + c1 = a2 + b2 + c2 := subNatNat_eq_zero_imp _ _ h
  have h2z : (2 : Int) = Int.subNatNat 2 0 := (subNatNat_zero_r 2).symm
  rw [subNatNat_mul, subNatNat_mul, subNatNat_mul, subNatNat_mul]
  rw [h2z, subNatNat_mul, subNatNat_sub, subNatNat_sub]
  rw [Nat.zero_mul, Nat.zero_mul, Nat.add_zero, Nat.add_zero]
  apply subNatNat_eq_of_cross
  have hS : (a1 + b1) * (a1 + b1) + (a2 + b2) * (a2 + b2) + (c1 * c2 + c2 * c1) =
            (c1 * c1 + c2 * c2) + ((a1 + b1) * (a2 + b2) + (a1 + b1) * (a2 + b2)) := by
    have hcore : ∀ (S1 S2 c1 c2 : Nat), S1 + c1 = S2 + c2 →
        S1 * S1 + S2 * S2 + (c1 * c2 + c2 * c1) =
        (c1 * c1 + c2 * c2) + (S1 * S2 + S1 * S2) := by
      intro S1 S2 c1 c2 hsc
      have e1 : S1 * S1 + S1 * c1 = S1 * S2 + S1 * c2 := by
        rw [← Nat.left_distrib, hsc, Nat.left_distrib]
      have e2 : S2 * S2 + S2 * c2 = S1 * S2 + S2 * c1 := by
        rw [← Nat.left_distrib, ← hsc, Nat.left_distrib, Nat.mul_comm S2 S1]
      have e3 : S2 * c1 + c1 * c2 = S1 * c1 + c1 * c1 := by
        rw [Nat.mul_comm c1 c2, ← nat_rdistrib, ← hsc, nat_rdistrib]
      have e4 : S1 * c2 + c2 * c1 = S2 * c2 + c2 * c2 := by
        rw [Nat.mul_comm c2 c1, ← nat_rdistrib, hsc, nat_rdistrib]
      apply nat_add_right_cancel (k := (S1 * c1 + S2 * c2) + (S2 * c1 + S1 * c2))
      calc (S1 * S1 + S2 * S2 + (c1 * c2 + c2 * c1)) + ((S1 * c1 + S2 * c2) + (S2 * c1 + S1 * c2))
        _ = ((S1 * S1 + S1 * c1) + (S2 * S2 + S2 * c2)) + ((S2 * c1 + c1 * c2) + (S1 * c2 + c2 * c1)) := by
              rw [nat_add4_swap (S1 * S1 + S2 * S2) (c1 * c2 + c2 * c1) (S1 * c1 + S2 * c2) (S2 * c1 + S1 * c2)]
              rw [nat_add4_swap (S1 * S1) (S2 * S2) (S1 * c1) (S2 * c2)]
              rw [Nat.add_comm (c1 * c2 + c2 * c1) (S2 * c1 + S1 * c2), nat_add4_swap (S2 * c1) (S1 * c2) (c1 * c2) (c2 * c1)]
        _ = ((S1 * S2 + S1 * c2) + (S1 * S2 + S2 * c1)) + ((S1 * c1 + c1 * c1) + (S2 * c2 + c2 * c2)) := by
              rw [e1, e2, e3, e4]
        _ = ((c1 * c1 + c2 * c2) + (S1 * S2 + S1 * S2)) + ((S1 * c1 + S2 * c2) + (S2 * c1 + S1 * c2)) := by
              rw [nat_add4_swap (S1 * S2) (S1 * c2) (S1 * S2) (S2 * c1)]
              rw [nat_add4_swap (S1 * c1) (c1 * c1) (S2 * c2) (c2 * c2)]
              rw [Nat.add_comm (S1 * c1 + S2 * c2) (c1 * c1 + c2 * c2)]
              rw [nat_add4_swap (S1 * S2 + S1 * S2) (S1 * c2 + S2 * c1) (c1 * c1 + c2 * c2) (S1 * c1 + S2 * c2)]
              rw [Nat.add_comm (S1 * S2 + S1 * S2) (c1 * c1 + c2 * c2),
                  Nat.add_comm (S1 * c2 + S2 * c1) (S1 * c1 + S2 * c2),
                  Nat.add_comm (S1 * c2) (S2 * c1)]
    exact hcore (a1 + b1) (a2 + b2) c1 c2 hsum
  have h2mul : ∀ w : Nat, 2 * w = w + w := by
    intro w; change (1 + 1) * w = w + w; rw [nat_rdistrib, Nat.one_mul]
  have hsq : ∀ x y : Nat, (x + y) * (x + y) = (x * x + y * y) + (x * y + x * y) := by
    intro x y
    rw [nat_rdistrib, Nat.left_distrib, Nat.left_distrib, Nat.mul_comm y x]
    rw [Nat.add_comm (x * y) (y * y), nat_add4_swap]
  have hprod : (a1 + b1) * (a2 + b2) = (a1 * a2 + b1 * b2) + (a1 * b2 + a2 * b1) := by
    rw [nat_rdistrib, Nat.left_distrib, Nat.left_distrib, Nat.mul_comm b1 a2]
    rw [Nat.add_comm (a2 * b1) (b1 * b2), nat_add4_swap]
  rw [hsq a1 b1, hsq a2 b2, hprod] at hS
  rw [h2mul (a1 * b1 + a2 * b2), h2mul (a1 * b2 + a2 * b1)]
  rw [Nat.mul_comm a2 a1, Nat.mul_comm b2 b1]
  calc ((a1 * b1 + a2 * b2) + (a1 * b1 + a2 * b2)) + (((c1 * c2 + c2 * c1) + (a1 * a1 + a2 * a2)) + (b1 * b1 + b2 * b2))
    _ = ((a1 * a1 + b1 * b1) + (a1 * b1 + a1 * b1)) + ((a2 * a2 + b2 * b2) + (a2 * b2 + a2 * b2)) + (c1 * c2 + c2 * c1) := by
          rw [nat_add4_swap (a1 * b1) (a2 * b2) (a1 * b1) (a2 * b2)]
          rw [Nat.add_assoc (c1 * c2 + c2 * c1), nat_add4_swap (a1 * a1) (a2 * a2) (b1 * b1) (b2 * b2)]
          rw [Nat.add_comm (c1 * c2 + c2 * c1), ← Nat.add_assoc]
          rw [Nat.add_comm ((a1 * b1 + a1 * b1) + (a2 * b2 + a2 * b2)), nat_add4_swap (a1 * a1 + b1 * b1) (a2 * a2 + b2 * b2)]
    _ = (c1 * c1 + c2 * c2) + (((a1 * a2 + b1 * b2) + (a1 * b2 + a2 * b1)) + ((a1 * a2 + b1 * b2) + (a1 * b2 + a2 * b1))) := hS
    _ = (((c1 * c1 + c2 * c2) + (a1 * a2 + a1 * a2)) + (b1 * b2 + b1 * b2)) + ((a1 * b2 + a2 * b1) + (a1 * b2 + a2 * b1)) := by
          rw [nat_add4_swap (a1 * a2 + b1 * b2) (a1 * b2 + a2 * b1) (a1 * a2 + b1 * b2) (a1 * b2 + a2 * b1)]
          rw [nat_add4_swap (a1 * a2) (b1 * b2) (a1 * a2) (b1 * b2)]
          rw [← Nat.add_assoc (c1 * c1 + c2 * c2), ← Nat.add_assoc (c1 * c1 + c2 * c2)]

-- Modular F_p corollary (zero-axiom congruence over Z/pZ for any odd modulus p):
-- If a + b + c = k * p and 2 * inv2 = 1 + m * p, then inv2 * (c^2 - a^2 - b^2) ≡ a * b (mod p)!
private theorem z_add_comm (x y : Int) : x + y = y + x := by
  rw [int_eq_subNatNat x, int_eq_subNatNat y, subNatNat_add, subNatNat_add,
      Nat.add_comm (intPos x), Nat.add_comm (intNeg x)]

private theorem z_add_assoc (x y z : Int) : (x + y) + z = x + (y + z) := by
  rw [int_eq_subNatNat x, int_eq_subNatNat y, int_eq_subNatNat z,
      subNatNat_add, subNatNat_add, subNatNat_add, subNatNat_add,
      Nat.add_assoc, Nat.add_assoc]

private theorem z_mul_comm (x y : Int) : x * y = y * x := by
  rw [int_eq_subNatNat x, int_eq_subNatNat y, subNatNat_mul, subNatNat_mul,
      Nat.mul_comm (intPos x), Nat.mul_comm (intNeg x),
      Nat.mul_comm (intPos x), Nat.mul_comm (intNeg x), Nat.add_comm (intPos y * intNeg x)]

private theorem z_mul_add (x y z : Int) : x * (y + z) = x * y + x * z := by
  rw [int_eq_subNatNat x, int_eq_subNatNat y, int_eq_subNatNat z,
      subNatNat_add, subNatNat_mul, subNatNat_mul, subNatNat_mul, subNatNat_add]
  rw [Nat.left_distrib, Nat.left_distrib, Nat.left_distrib, Nat.left_distrib]
  rw [nat_add4_swap (intPos x * intPos y) (intPos x * intPos z) (intNeg x * intNeg y) (intNeg x * intNeg z),
      nat_add4_swap (intPos x * intNeg y) (intPos x * intNeg z) (intNeg x * intPos y) (intNeg x * intPos z)]

private theorem z_add_mul (x y z : Int) : (x + y) * z = x * z + y * z := by
  rw [z_mul_comm, z_mul_add, z_mul_comm z x, z_mul_comm z y]

private theorem z_mul_assoc (x y z : Int) : (x * y) * z = x * (y * z) := by
  rw [int_eq_subNatNat x, int_eq_subNatNat y, int_eq_subNatNat z,
      subNatNat_mul, subNatNat_mul, subNatNat_mul, subNatNat_mul]
  generalize intPos x = x1, intNeg x = x2, intPos y = y1, intNeg y = y2, intPos z = z1, intNeg z = z2
  apply subNatNat_eq_of_cross
  rw [nat_rdistrib, nat_rdistrib, nat_rdistrib, nat_rdistrib,
      Nat.left_distrib, Nat.left_distrib, Nat.left_distrib, Nat.left_distrib,
      nat_mul_assoc, nat_mul_assoc, nat_mul_assoc, nat_mul_assoc,
      nat_mul_assoc, nat_mul_assoc, nat_mul_assoc, nat_mul_assoc]
  rw [nat_add4_swap (x1*(y1*z1)) (x2*(y2*z1)) (x1*(y2*z2)) (x2*(y1*z2)),
      nat_add4_swap (x1*(y1*z2)) (x2*(y2*z2)) (x1*(y2*z1)) (x2*(y1*z1))]
  rw [Nat.add_comm (x2*(y2*z1)) (x2*(y1*z2)), Nat.add_comm (x2*(y2*z2)) (x2*(y1*z1))]

private theorem z_sub_self_cancel (x y : Int) : (x + y) - y = x := by
  rw [int_eq_subNatNat x, int_eq_subNatNat y, subNatNat_add, subNatNat_sub]
  apply subNatNat_eq_of_cross
  calc (intPos x + intPos y) + intNeg y + intNeg x
    _ = intPos x + (intPos y + intNeg y) + intNeg x := by rw [Nat.add_assoc (intPos x)]
    _ = intPos x + ((intPos y + intNeg y) + intNeg x) := by rw [Nat.add_assoc (intPos x)]
    _ = intPos x + (intNeg x + (intPos y + intNeg y)) := by rw [Nat.add_comm (intPos y + intNeg y)]
    _ = intPos x + (intNeg x + (intNeg y + intPos y)) := by rw [Nat.add_comm (intPos y) (intNeg y)]
    _ = intPos x + (intNeg x + intNeg y + intPos y) := by rw [← Nat.add_assoc (intNeg x)]

theorem odd_mod_zero_comm_mul (p a b c inv2 k m : Int)
    (hsum : a + b + c = k * p)
    (hinv : 2 * inv2 = 1 + m * p) :
    ∃ q : Int, inv2 * (c * c - a * a - b * b) - a * b = q * p := by
  let c' := c - k * p
  have hc' : a + b + c' = 0 := by
    have h0 : a + b + (c - k * p) = (a + b + c) - k * p := by
      rw [int_eq_subNatNat a, int_eq_subNatNat b, int_eq_subNatNat c, int_eq_subNatNat (k * p),
          subNatNat_add, subNatNat_sub, subNatNat_add, subNatNat_add, subNatNat_sub]
      rw [← Nat.add_assoc (intPos a + intPos b) (intPos c), ← Nat.add_assoc (intNeg a + intNeg b) (intNeg c)]
    rw [h0, hsum]
    change k * p - k * p = Int.subNatNat 0 0
    rw [int_eq_subNatNat (k * p), subNatNat_sub]
    apply subNatNat_eq_of_cross
    rw [Nat.add_zero, Nat.zero_add, Nat.add_comm]
  have hbase : 2 * (a * b) = c' * c' - a * a - b * b := odd_char_zero_comm_mul a b c' hc'
  have hc_eq : c = c' + k * p := by
    dsimp only [c']
    rw [int_eq_subNatNat c, int_eq_subNatNat (k * p), subNatNat_sub, subNatNat_add]
    apply subNatNat_eq_of_cross
    calc intPos c + (intNeg c + intPos (k * p) + intNeg (k * p))
      _ = intPos c + (intNeg c + (intPos (k * p) + intNeg (k * p))) := by rw [Nat.add_assoc (intNeg c)]
      _ = (intPos c + (intPos (k * p) + intNeg (k * p))) + intNeg c := by
            rw [Nat.add_comm (intNeg c), ← Nat.add_assoc]
      _ = (intPos c + intNeg (k * p) + intPos (k * p)) + intNeg c := by
            rw [Nat.add_comm (intPos (k * p)) (intNeg (k * p)), ← Nat.add_assoc]
  -- c^2 - a^2 - b^2 = (c'^2 - a^2 - b^2) + (2*c' + k*p)*k*p = 2*(a*b) + ((c' + c)*k)*p
  have hdiff : c * c - a * a - b * b = 2 * (a * b) + ((c' + c) * k) * p := by
    have hcsq : c * c = c' * c' + ((c' + c) * k) * p := by
      calc c * c
        _ = (c' + k * p) * (c' + k * p) := by rw [← hc_eq]
        _ = c' * c' + c' * (k * p) + (k * p) * (c' + k * p) := by
              rw [z_add_mul, z_mul_add, z_add_assoc]
        _ = c' * c' + (c' * (k * p) + c * (k * p)) := by
              rw [← hc_eq, z_mul_comm (k * p) c, z_add_assoc]
        _ = c' * c' + (c' + c) * (k * p) := by rw [← z_add_mul]
        _ = c' * c' + ((c' + c) * k) * p := by rw [z_mul_assoc]
    rw [hcsq, hbase]
    -- (x + d) - y - z = (x - y - z) + d
    have hshift : ∀ x d y z : Int, (x + d) - y - z = (x - y - z) + d := by
      intro x d y z
      rw [int_eq_subNatNat x, int_eq_subNatNat d, int_eq_subNatNat y, int_eq_subNatNat z,
          subNatNat_add, subNatNat_sub, subNatNat_sub, subNatNat_sub, subNatNat_sub, subNatNat_add]
      apply subNatNat_eq_of_cross
      -- Pure Nat associative rearrangement!
      generalize intPos x = x1, intNeg x = x2, intPos d = d1, intNeg d = d2,
                 intPos y = y1, intNeg y = y2, intPos z = z1, intNeg z = z2
      calc (((x1 + d1) + y2) + z2) + (((x2 + y1) + z1) + d2)
        _ = ((x1 + y2) + z2 + d1) + ((x2 + y1) + z1 + d2) := by
              rw [Nat.add_assoc x1 d1 y2, Nat.add_comm d1 y2, ← Nat.add_assoc x1 y2 d1,
                  Nat.add_assoc (x1 + y2) d1 z2, Nat.add_comm d1 z2, ← Nat.add_assoc (x1 + y2) z2 d1]
        _ = (((x1 + y2) + z2) + d1) + (((x2 + d2) + y1) + z1) := by
              rw [Nat.add_assoc x2 y1 z1, Nat.add_assoc x2 (y1 + z1) d2, Nat.add_comm (y1 + z1) d2,
                  ← Nat.add_assoc x2 d2 (y1 + z1), ← Nat.add_assoc (x2 + d2) y1 z1]
    exact hshift (c' * c') (((c' + c) * k) * p) (a * a) (b * b)
  refine ⟨m * (a * b) + inv2 * ((c' + c) * k), ?_⟩
  rw [hdiff, z_mul_add]
  have h1 : inv2 * (2 * (a * b)) = a * b + (m * (a * b)) * p := by
    calc inv2 * (2 * (a * b))
      _ = (2 * inv2) * (a * b) := by rw [← z_mul_assoc, z_mul_comm inv2 2]
      _ = (1 + m * p) * (a * b) := by rw [hinv]
      _ = 1 * (a * b) + (m * p) * (a * b) := by rw [z_add_mul]
      _ = a * b + (m * (a * b)) * p := by
            rw [Int.one_mul, z_mul_assoc m p (a * b), z_mul_comm p (a * b), ← z_mul_assoc m (a * b) p]
  rw [h1, z_add_assoc, ← z_mul_assoc inv2 ((c' + c) * k) p, ← z_add_mul (m * (a * b)) (inv2 * ((c' + c) * k)) p]
  rw [z_add_comm (a * b)]
  exact z_sub_self_cancel _ (a * b)

-- ============================================================================
-- 2. Characteristic-2 Cross-Term Zero-Communication Identity & Alternating Forms
-- ============================================================================

theorem char2_cross_term_zero_comm (ai aj bi bj : Bool) :
    xor (ai && bj) (aj && bi) =
      xor (ai && aj) (xor (bi && bj) ((xor ai bi) && (xor aj bj))) := by
  cases ai <;> cases aj <;> cases bi <;> cases bj <;> rfl

-- Alternating (symmetric zero-diagonal) bilinear form on F_2^4:
--   a^T M b = sum_{0 <= i < j < 4} m_{ij} (a_i b_j ^ a_j b_i)
-- Splits with 0 communication bits as Q_M(a) ^ Q_M(b) ^ Q_M(a ^ b)!
def altQuad4 (m01 m02 m03 m12 m13 m23 x0 x1 x2 x3 : Bool) : Bool :=
  xor (m01 && (x0 && x1))
    (xor (m02 && (x0 && x2))
      (xor (m03 && (x0 && x3))
        (xor (m12 && (x1 && x2))
          (xor (m13 && (x1 && x3))
               (m23 && (x2 && x3))))))

def altBilin4 (m01 m02 m03 m12 m13 m23 a0 a1 a2 a3 b0 b1 b2 b3 : Bool) : Bool :=
  xor (m01 && (xor (a0 && b1) (a1 && b0)))
    (xor (m02 && (xor (a0 && b2) (a2 && b0)))
      (xor (m03 && (xor (a0 && b3) (a3 && b0)))
        (xor (m12 && (xor (a1 && b2) (a2 && b1)))
          (xor (m13 && (xor (a1 && b3) (a3 && b1)))
               (m23 && (xor (a2 && b3) (a3 && b2)))))))

private theorem bool_and_xor_dist (m x y z : Bool) :
    xor (m && x) (xor (m && y) (m && z)) = (m && (xor x (xor y z))) := by
  cases m <;> cases x <;> cases y <;> cases z <;> rfl

private theorem bool_xor_step (a b c d e f : Bool) :
    xor (xor a b) (xor (xor c d) (xor e f)) =
    xor (xor a (xor c e)) (xor b (xor d f)) := by
  cases a <;> cases b <;> cases c <;> cases d <;> cases e <;> cases f <;> rfl

private theorem xor_rearrange6 (x0 x1 x2 x3 x4 x5 y0 y1 y2 y3 y4 y5 z0 z1 z2 z3 z4 z5 : Bool) :
    xor (xor x0 (xor x1 (xor x2 (xor x3 (xor x4 x5)))))
      (xor (xor y0 (xor y1 (xor y2 (xor y3 (xor y4 y5)))))
           (xor z0 (xor z1 (xor z2 (xor z3 (xor z4 z5)))))) =
    xor (xor x0 (xor y0 z0))
      (xor (xor x1 (xor y1 z1))
        (xor (xor x2 (xor y2 z2))
          (xor (xor x3 (xor y3 z3))
            (xor (xor x4 (xor y4 z4))
                 (xor x5 (xor y5 z5)))))) := by
  rw [bool_xor_step x0 _ y0 _ z0 _]
  apply congrArg (xor (xor x0 (xor y0 z0)))
  rw [bool_xor_step x1 _ y1 _ z1 _]
  apply congrArg (xor (xor x1 (xor y1 z1)))
  rw [bool_xor_step x2 _ y2 _ z2 _]
  apply congrArg (xor (xor x2 (xor y2 z2)))
  rw [bool_xor_step x3 _ y3 _ z3 _]
  apply congrArg (xor (xor x3 (xor y3 z3)))
  exact bool_xor_step x4 x5 y4 y5 z4 z5

theorem char2_alternating_form4_zero_comm
    (m01 m02 m03 m12 m13 m23 a0 a1 a2 a3 b0 b1 b2 b3 : Bool) :
    let c0 := xor a0 b0; let c1 := xor a1 b1; let c2 := xor a2 b2; let c3 := xor a3 b3
    xor (altQuad4 m01 m02 m03 m12 m13 m23 a0 a1 a2 a3)
      (xor (altQuad4 m01 m02 m03 m12 m13 m23 b0 b1 b2 b3)
           (altQuad4 m01 m02 m03 m12 m13 m23 c0 c1 c2 c3)) =
    altBilin4 m01 m02 m03 m12 m13 m23 a0 a1 a2 a3 b0 b1 b2 b3 := by
  dsimp only [altQuad4, altBilin4]
  rw [xor_rearrange6]
  rw [bool_and_xor_dist, bool_and_xor_dist, bool_and_xor_dist,
      bool_and_xor_dist, bool_and_xor_dist, bool_and_xor_dist]
  rw [← char2_cross_term_zero_comm a0 a1 b0 b1,
      ← char2_cross_term_zero_comm a0 a2 b0 b2,
      ← char2_cross_term_zero_comm a0 a3 b0 b3,
      ← char2_cross_term_zero_comm a1 a2 b1 b2,
      ← char2_cross_term_zero_comm a1 a3 b1 b3,
      ← char2_cross_term_zero_comm a2 a3 b2 b3]

-- ============================================================================
-- 3. Exact GF(16) = F_2[x] / (x^4 + x + 1) Diagonal Polarization Theorem
-- ============================================================================

structure GF16 where
  b0 : Bool
  b1 : Bool
  b2 : Bool
  b3 : Bool
deriving DecidableEq, Repr

def gf16Xor (x y : GF16) : GF16 :=
  ⟨xor x.b0 y.b0, xor x.b1 y.b1, xor x.b2 y.b2, xor x.b3 y.b3⟩

def gf16And (x y : GF16) : GF16 :=
  ⟨x.b0 && y.b0, x.b1 && y.b1, x.b2 && y.b2, x.b3 && y.b3⟩

-- Exact multiplication in GF(16) = F_2[x] / (x^4 + x + 1):
--   x^4 = x + 1,  x^5 = x^2 + x,  x^6 = x^3 + x^2
def gf16Mul (a b : GF16) : GF16 :=
  let p0 := a.b0 && b.b0
  let p1 := xor (a.b0 && b.b1) (a.b1 && b.b0)
  let p2 := xor (xor (a.b0 && b.b2) (a.b1 && b.b1)) (a.b2 && b.b0)
  let p3 := xor (xor (xor (a.b0 && b.b3) (a.b1 && b.b2)) (a.b2 && b.b1)) (a.b3 && b.b0)
  let p4 := xor (xor (a.b1 && b.b3) (a.b2 && b.b2)) (a.b3 && b.b1)
  let p5 := xor (a.b2 && b.b3) (a.b3 && b.b2)
  let p6 := a.b3 && b.b3
  ⟨xor p0 p4, xor (xor p1 p4) p5, xor (xor p2 p5) p6, xor p3 p6⟩

-- Local quadratic off-diagonal map Phi_off(x) = sum_{0 <= i < j < 4} (x_i x_j) x^{i+j} mod (x^4+x+1)
def gf16Offdiag (x : GF16) : GF16 :=
  let q1 := x.b0 && x.b1
  let q2 := x.b0 && x.b2
  let q3 := xor (x.b0 && x.b3) (x.b1 && x.b2)
  let q4 := x.b1 && x.b3
  let q5 := x.b2 && x.b3
  ⟨q4, xor (xor q1 q4) q5, xor q2 q5, q3⟩

-- F_2-linear Frobenius squaring diagonal map Phi_diag(d) = sum_{i=0}^3 d_i x^{2i} mod (x^4+x+1)
def gf16DiagMap (d : GF16) : GF16 :=
  ⟨xor d.b0 d.b2, d.b2, xor d.b1 d.b3, d.b3⟩

theorem gf16DiagMap_is_square (x : GF16) : gf16DiagMap x = gf16Mul x x := by
  cases x with | mk x0 x1 x2 x3 =>
  cases x0 <;> cases x1 <;> cases x2 <;> cases x3 <;> rfl

theorem gf16DiagMap_linear (x y : GF16) :
    gf16DiagMap (gf16Xor x y) = gf16Xor (gf16DiagMap x) (gf16DiagMap y) := by
  cases x with | mk x0 x1 x2 x3 =>
  cases y with | mk y0 y1 y2 y3 =>
  cases x0 <;> cases x1 <;> cases x2 <;> cases x3 <;>
    cases y0 <;> cases y1 <;> cases y2 <;> cases y3 <;> rfl

-- Exhaustive exact GF(16) diagonal polarization theorem across ALL 256 pairs!
theorem gf16_exact_diagonal_polarization (a b : GF16) :
    gf16Xor (gf16Offdiag a)
      (gf16Xor (gf16Offdiag b)
        (gf16Xor (gf16Offdiag (gf16Xor a b))
                 (gf16DiagMap (gf16And a b)))) =
    gf16Mul a b := by
  cases a with | mk a0 a1 a2 a3 =>
  cases b with | mk b0 b1 b2 b3 =>
  cases a0 <;> cases a1 <;> cases a2 <;> cases a3 <;>
    cases b0 <;> cases b1 <;> cases b2 <;> cases b3 <;> rfl

-- Abstract linear-composition theorem: ANY additive XOR shares (zA, zB, zC) of (a &&& b)
-- immediately yield additive XOR shares of the full GF(16) product a * b with ZERO extra bits!
def gf16ShareFromAnd (x z : GF16) : GF16 :=
  gf16Xor (gf16Offdiag x) (gf16DiagMap z)

private theorem gf16_mk_eq {a0 a1 a2 a3 b0 b1 b2 b3 : Bool}
    (h0 : a0 = b0) (h1 : a1 = b1) (h2 : a2 = b2) (h3 : a3 = b3) :
    GF16.mk a0 a1 a2 a3 = GF16.mk b0 b1 b2 b3 := by
  rw [h0, h1, h2, h3]

private theorem bool_xor6_rearrange (p q r u v w : Bool) :
    xor (xor p u) (xor (xor q v) (xor r w)) =
    xor p (xor q (xor r (xor u (xor v w)))) := by
  cases p <;> cases q <;> cases r <;> cases u <;> cases v <;> cases w <;> rfl

theorem gf16_from_and_shares (a b zA zB zC : GF16)
    (h : gf16Xor zA (gf16Xor zB zC) = gf16And a b) :
    gf16Xor (gf16ShareFromAnd a zA)
      (gf16Xor (gf16ShareFromAnd b zB)
               (gf16ShareFromAnd (gf16Xor a b) zC)) =
    gf16Mul a b := by
  dsimp only [gf16ShareFromAnd]
  have hre : ∀ (p q r u v w : GF16),
      gf16Xor (gf16Xor p u) (gf16Xor (gf16Xor q v) (gf16Xor r w)) =
      gf16Xor p (gf16Xor q (gf16Xor r (gf16Xor u (gf16Xor v w)))) := by
    rintro ⟨p0, p1, p2, p3⟩ ⟨q0, q1, q2, q3⟩ ⟨r0, r1, r2, r3⟩ ⟨u0, u1, u2, u3⟩ ⟨v0, v1, v2, v3⟩ ⟨w0, w1, w2, w3⟩
    exact gf16_mk_eq
      (bool_xor6_rearrange p0 q0 r0 u0 v0 w0)
      (bool_xor6_rearrange p1 q1 r1 u1 v1 w1)
      (bool_xor6_rearrange p2 q2 r2 u2 v2 w2)
      (bool_xor6_rearrange p3 q3 r3 u3 v3 w3)
  rw [hre]
  rw [← gf16DiagMap_linear zB zC, ← gf16DiagMap_linear zA (gf16Xor zB zC), h]
  exact gf16_exact_diagonal_polarization a b

-- ============================================================================
-- 4. Direct Composition with Dealerless Zero-Leakage (4, 3) 3PC
--    -> Exact 3-Bit Dealerless 1-Round Zero-Leakage GF(16) Multiplication!
-- ============================================================================

def msgA (uA vA sA : Bool) : Bool := xor (uA && vA) sA
def msgB (uB vB tB : Bool) : Bool := xor (uB && vB) tB
def msgC (uC vC sC tC : Bool) : Bool := xor (xor (xor (xor (uC && vC) sC) tC) uC) vC

def pubMA (a : GF16) (aB aC : Bool) : Bool := xor (msgA a.b0 a.b1 a.b2) (xor aB aC)
def pubMB (b : GF16) (bA bC : Bool) : Bool := xor (msgB b.b0 b.b1 b.b3) (xor bA bC)
def pubMC (c : GF16) (cA cB : Bool) : Bool := xor (msgC c.b0 c.b1 c.b2 c.b3) (xor cA cB)

def q2A (aB aC bA cA : Bool) : Bool := (xor bA cA) && (xor aB aC)
def q2B (aB bC cB : Bool) : Bool := (xor bC cB) && aB
def q2C (aC bC cB : Bool) : Bool := (xor bC cB) && aC

def q3A (aC bA cA : Bool) : Bool := (xor aC cA) && bA
def q3B (aB bA bC cB : Bool) : Bool := (xor aB cB) && (xor bA bC)
def q3C (aC bC cA : Bool) : Bool := (xor aC cA) && bC

def andShareA (a : GF16) (aB aC bA cA MA MB MC : Bool) : GF16 :=
  let mA := msgA a.b0 a.b1 a.b2
  let rA := xor aB aC
  let gA := xor a.b3 (xor mA (xor MB (xor MC (xor bA (xor cA aB)))))
  let z0 := gA && a.b0
  let z1 := gA && a.b1
  let z2 :=
    xor (xor (xor (xor (xor (xor (xor (xor (a.b3 && a.b2) (a.b3 && mA)) (mA && a.b2)) mA)
      ((xor MB (xor MC (xor bA cA))) && a.b2))
      ((xor MB MC) && (xor MA rA)))
      ((xor bA cA) && MA))
      (aC && a.b2))
      (q2A aB aC bA cA)
  let z3 :=
    xor (xor (xor (a.b3 && (xor MB bA)) ((xor aC cA) && MB)) ((xor aC cA) && a.b3)) (q3A aC bA cA)
  ⟨z0, z1, z2, z3⟩

def andShareB (b : GF16) (aB bA bC cB MA MB MC : Bool) : GF16 :=
  let mB := msgB b.b0 b.b1 b.b3
  let rB := xor bA bC
  let z0 := xor ((!b.b2) && b.b0) ((xor bC (xor cB aB)) && b.b0)
  let z1 := xor ((!b.b2) && b.b1) ((xor bC (xor cB aB)) && b.b1)
  let z2 :=
    xor (xor (xor ((xor bC cB) && b.b2) ((xor bC cB) && MA)) (b.b2 && (xor MA aB))) (q2B aB bC cB)
  let z3 :=
    xor (xor (xor (xor (xor (xor (xor (xor (bC && b.b3) mB)
      ((xor MA MC) && (xor MB rB)))
      ((xor aB cB) && MB))
      (b.b2 && b.b3)) (b.b2 && mB)) (b.b3 && mB))
      (b.b3 && (xor MA (xor MC (xor aB cB)))))
      (q3B aB bA bC cB)
  ⟨z0, z1, z2, z3⟩

def andShareC (c : GF16) (aC bC cA cB MA _MB _MC : Bool) : GF16 :=
  let mC := msgC c.b0 c.b1 c.b2 c.b3
  let z0 := xor ((xor c.b3 (xor mC (xor MA aC))) && c.b0) ((xor bC cB) && c.b0)
  let z1 := xor ((xor c.b3 (xor mC (xor MA aC))) && c.b1) ((xor bC cB) && c.b1)
  let z2 := xor (xor ((xor bC cB) && c.b2) (aC && c.b2)) (q2C aC bC cB)
  let z3 := xor (xor (bC && c.b3) ((xor aC cA) && c.b3)) (q3C aC bC cA)
  ⟨z0, z1, z2, z3⟩

-- Strictly local GF(16) output shares (each party touches ONLY its own input + 2 pairwise keys + 3 public bits!)
def gf16MulShareA (a : GF16) (aB aC bA cA MA MB MC : Bool) : GF16 :=
  gf16ShareFromAnd a (andShareA a aB aC bA cA MA MB MC)

def gf16MulShareB (b : GF16) (aB bA bC cB MA MB MC : Bool) : GF16 :=
  gf16ShareFromAnd b (andShareB b aB bA bC cB MA MB MC)

def gf16MulShareC (c : GF16) (aC bC cA cB MA MB MC : Bool) : GF16 :=
  gf16ShareFromAnd c (andShareC c aC bC cA cB MA MB MC)

-- Factored mask-cancellation lemmas (factored for instant 0-axiom kernel check)
private theorem bit0_cancel
    (uA uB sB tA tB mA mB mC aB aC bA bC cA cB : Bool) :
    let uC := xor uA uB; let tC := xor tA tB
    let MA := xor mA (xor aB aC); let MB := xor mB (xor bA bC); let MC := xor mC (xor cA cB)
    xor ((xor tA (xor mA (xor MB (xor MC (xor bA (xor cA aB)))))) && uA)
      (xor (xor ((!sB) && uB) ((xor bC (xor cB aB)) && uB))
           (xor ((xor tC (xor mC (xor MA aC))) && uC) ((xor bC cB) && uC))) =
    xor ((xor tA (xor mA (xor mB mC))) && uA)
      (xor ((!sB) && uB) ((xor tC (xor mC mA)) && uC)) := by
  have hmu : ∀ (p q r mu : Bool),
      xor ((xor p mu) && uA) (xor ((xor q mu) && uB) ((xor r mu) && (xor uA uB))) =
      xor (p && uA) (xor (q && uB) (r && (xor uA uB))) := by
    intro p q r mu
    cases p <;> cases q <;> cases r <;> cases mu <;> cases uA <;> cases uB <;> rfl
  have hA : xor tA (xor mA (xor (xor mB (xor bA bC)) (xor (xor mC (xor cA cB)) (xor bA (xor cA aB))))) =
            xor (xor tA (xor mA (xor mB mC))) (xor aB (xor bC cB)) := by
    cases tA <;> cases mA <;> cases mB <;> cases mC <;> cases aB <;> cases bA <;> cases bC <;> cases cA <;> cases cB <;> rfl
  have hB : xor ((!sB) && uB) ((xor bC (xor cB aB)) && uB) =
            ((xor (!sB) (xor aB (xor bC cB))) && uB) := by
    cases sB <;> cases uB <;> cases aB <;> cases bC <;> cases cB <;> rfl
  have hC : xor ((xor (xor tA tB) (xor mC (xor (xor mA (xor aB aC)) aC))) && (xor uA uB))
                ((xor bC cB) && (xor uA uB)) =
            ((xor (xor (xor tA tB) (xor mC mA)) (xor aB (xor bC cB))) && (xor uA uB)) := by
    cases tA <;> cases tB <;> cases mC <;> cases mA <;> cases aB <;> cases aC <;> cases bC <;> cases cB <;> cases uA <;> cases uB <;> rfl
  dsimp only
  rw [hA, hB, hC]
  exact hmu _ _ _ _

private theorem bit2_cancel
    (sA sB tA mA mB mC aB aC bA bC cA cB : Bool) :
    let sC := xor sA sB
    let MA := xor mA (xor aB aC); let MB := xor mB (xor bA bC); let MC := xor mC (xor cA cB)
    xor (xor (xor (xor (xor (xor (xor (xor (xor (tA && sA) (tA && mA)) (mA && sA)) mA)
          ((xor MB (xor MC (xor bA cA))) && sA))
          ((xor MB MC) && (xor MA (xor aB aC))))
          ((xor bA cA) && MA))
          (aC && sA))
          (q2A aB aC bA cA))
      (xor (xor (xor (xor ((xor bC cB) && sB) ((xor bC cB) && MA)) (sB && (xor MA aB))) (q2B aB bC cB))
           (xor (xor ((xor bC cB) && sC) (aC && sC)) (q2C aC bC cB))) =
    xor (xor (xor (xor (xor (xor (tA && sA) (tA && mA)) (mA && sA)) mA)
          ((xor mB mC) && sA))
          ((xor mB mC) && mA))
          (sB && mA) := by
  have h8 : ∀ (pref mBC xA xBC : Bool),
      let rA := xor aB aC; let MA := xor mA rA; let MBC := xor mBC (xor xA xBC)
      xor (xor (xor (xor (xor (xor pref
            ((xor MBC xA) && sA))
            (MBC && (xor MA rA)))
            (xA && MA))
            (aC && sA))
            (xA && rA))
        (xor (xor (xor (xor (xBC && sB) (xBC && MA)) (sB && (xor MA aB))) (xBC && aB))
             (xor (xor (xBC && (xor sA sB)) (aC && (xor sA sB))) (xBC && aC))) =
      xor (xor (xor pref (mBC && sA)) (mBC && mA)) (sB && mA) := by
    intro pref mBC xA xBC
    cases pref <;> cases mBC <;> cases mA <;> cases sA <;> cases sB <;>
      cases aB <;> cases aC <;> cases xA <;> cases xBC <;> rfl
  have hMBC : xor (xor mB (xor bA bC)) (xor mC (xor cA cB)) =
              xor (xor mB mC) (xor (xor bA cA) (xor bC cB)) := by
    cases mB <;> cases mC <;> cases bA <;> cases bC <;> cases cA <;> cases cB <;> rfl
  have hMBC2 : xor (xor mB (xor bA bC)) (xor (xor mC (xor cA cB)) (xor bA cA)) =
               xor (xor (xor mB mC) (xor (xor bA cA) (xor bC cB))) (xor bA cA) := by
    cases mB <;> cases mC <;> cases bA <;> cases bC <;> cases cA <;> cases cB <;> rfl
  dsimp only [q2A, q2B, q2C]
  rw [hMBC2, hMBC]
  exact h8 _ (xor mB mC) (xor bA cA) (xor bC cB)

private theorem bit3_cancel
    (sB tA tB mA mB mC aB aC bA bC cA cB : Bool) :
    let tC := xor tA tB
    let MA := xor mA (xor aB aC); let MB := xor mB (xor bA bC); let MC := xor mC (xor cA cB)
    xor (xor (xor (xor (tA && (xor MB bA)) ((xor aC cA) && MB)) ((xor aC cA) && tA)) (q3A aC bA cA))
      (xor (xor (xor (xor (xor (xor (xor (xor (xor (bC && tB) mB)
              ((xor MA MC) && (xor MB (xor bA bC))))
              ((xor aB cB) && MB))
              (sB && tB)) (sB && mB)) (tB && mB))
              (tB && (xor MA (xor MC (xor aB cB)))))
              (q3B aB bA bC cB))
           (xor (xor (bC && tC) ((xor aC cA) && tC)) (q3C aC bC cA))) =
    xor (xor (xor (xor (xor (xor (tA && mB) mB) ((xor mA mC) && mB))
          (sB && tB)) (sB && mB)) (tB && mB)) (tB && (xor mA mC)) := by
  have h7 : ∀ (prefB xAC xAB mAC : Bool),
      let rB := xor bA bC; let MB := xor mB rB; let MAC := xor mAC (xor xAB xAC)
      xor (xor (xor (xor (tA && (xor MB bA)) (xAC && MB)) (xAC && tA)) (xAC && bA))
        (xor (xor (xor (xor (xor (xor (xor (bC && tB) mB)
                (MAC && (xor MB rB)))
                (xAB && MB))
                prefB)
                (tB && (xor MAC xAB)))
                (xAB && rB))
             (xor (xor (bC && (xor tA tB)) (xAC && (xor tA tB))) (xAC && bC))) =
      xor (xor (xor (xor (tA && mB) mB) (mAC && mB)) prefB) (tB && mAC) := by
    intro prefB xAC xAB mAC
    cases prefB <;> cases tA <;> cases tB <;> cases mB <;> cases mAC <;>
      cases bA <;> cases bC <;> cases xAC <;> cases xAB <;> rfl
  have hassoc : ∀ (a1 a2 a3 a4 : Bool),
      xor (xor (xor a1 a2) a3) a4 = xor a1 (xor (xor a2 a3) a4) := by
    intro a1 a2 a3 a4; cases a1 <;> cases a2 <;> cases a3 <;> cases a4 <;> rfl
  have hMAC : xor (xor mA (xor aB aC)) (xor mC (xor cA cB)) =
              xor (xor mA mC) (xor (xor aB cB) (xor aC cA)) := by
    cases mA <;> cases mC <;> cases aB <;> cases aC <;> cases cA <;> cases cB <;> rfl
  have hMAC2 : xor (xor mA (xor aB aC)) (xor (xor mC (xor cA cB)) (xor aB cB)) =
               xor (xor (xor mA mC) (xor (xor aB cB) (xor aC cA))) (xor aB cB) := by
    cases mA <;> cases mC <;> cases aB <;> cases aC <;> cases cA <;> cases cB <;> rfl
  dsimp only [q3A, q3B, q3C]
  rw [hMAC2, hMAC]
  rw [hassoc (xor (xor (xor (bC && tB) mB) _) _) (sB && tB) (sB && mB) (tB && mB)]
  rw [hassoc (xor (xor (tA && mB) mB) _) (sB && tB) (sB && mB) (tB && mB)]
  exact h7 (xor (xor (sB && tB) (sB && mB)) (tB && mB)) (xor aC cA) (xor aB cB) (xor mA mC)

private theorem andShare_sum_correct (a b : GF16) (aB aC bA bC cA cB : Bool) :
    let c := gf16Xor a b
    let MA := pubMA a aB aC
    let MB := pubMB b bA bC
    let MC := pubMC c cA cB
    gf16Xor (andShareA a aB aC bA cA MA MB MC)
      (gf16Xor (andShareB b aB bA bC cB MA MB MC)
               (andShareC c aC bC cA cB MA MB MC)) =
    gf16And a b := by
  cases a with | mk uA vA sA tA =>
  cases b with | mk uB vB sB tB =>
  dsimp only [gf16Xor, gf16And, andShareA, andShareB, andShareC, pubMA, pubMB, pubMC]
  apply gf16_mk_eq
  · rw [bit0_cancel]
    cases uA <;> cases vA <;> cases sA <;> cases tA <;>
      cases uB <;> cases vB <;> cases sB <;> cases tB <;> rfl
  · rw [bit0_cancel]
    cases uA <;> cases vA <;> cases sA <;> cases tA <;>
      cases uB <;> cases vB <;> cases sB <;> cases tB <;> rfl
  · rw [bit2_cancel]
    cases uA <;> cases vA <;> cases sA <;> cases tA <;>
      cases uB <;> cases vB <;> cases sB <;> cases tB <;> rfl
  · rw [bit3_cancel]
    cases uA <;> cases vA <;> cases sA <;> cases tA <;>
      cases uB <;> cases vB <;> cases sB <;> cases tB <;> rfl

-- MAIN COMPOSED THEOREM: Exact 3-Bit Dealerless 1-Round Zero-Leakage GF(16) Multiplication!
-- Verified over ALL 2^14 = 16,384 (a, b, keys) states!
theorem gf16_dealerless_3bit_zero_leakage_3pc_correct
    (a b : GF16) (aB aC bA bC cA cB : Bool) :
    let c := gf16Xor a b
    let MA := pubMA a aB aC
    let MB := pubMB b bA bC
    let MC := pubMC c cA cB
    gf16Xor (gf16MulShareA a aB aC bA cA MA MB MC)
      (gf16Xor (gf16MulShareB b aB bA bC cB MA MB MC)
               (gf16MulShareC c aC bC cA cB MA MB MC)) =
    gf16Mul a b := by
  exact gf16_from_and_shares a b _ _ _ (andShare_sum_correct a b aB aC bA bC cA cB)

-- Exact bijective zero-leakage proofs for the 3-bit GF(16) broadcast transcript (MA, MB, MC)
private theorem xor_solve_r (m k x t : Bool) (h : xor m (xor k x) = t) : x = xor (xor m k) t := by
  revert h; cases m <;> cases k <;> cases x <;> cases t <;> decide

private theorem xor_solve_l (m x k t : Bool) (h : xor m (xor x k) = t) : x = xor (xor m k) t := by
  revert h; cases m <;> cases x <;> cases k <;> cases t <;> decide

theorem gf16_partyA_zero_leakage (a b : GF16) (bA cA mB_tgt mC_tgt : Bool) :
    let c := gf16Xor a b
    ∃ p : Bool × Bool,
      (pubMB b bA p.1 = mB_tgt ∧ pubMC c cA p.2 = mC_tgt) ∧
      (∀ q : Bool × Bool, pubMB b bA q.1 = mB_tgt ∧ pubMC c cA q.2 = mC_tgt → q = p) := by
  dsimp only [pubMB, pubMC]
  refine ⟨(xor (xor (msgB b.b0 b.b1 b.b3) bA) mB_tgt,
           xor (xor (msgC (gf16Xor a b).b0 (gf16Xor a b).b1 (gf16Xor a b).b2 (gf16Xor a b).b3) cA) mC_tgt), ?_, ?_⟩
  · constructor
    · cases msgB b.b0 b.b1 b.b3 <;> cases bA <;> cases mB_tgt <;> rfl
    · cases msgC (gf16Xor a b).b0 (gf16Xor a b).b1 (gf16Xor a b).b2 (gf16Xor a b).b3 <;> cases cA <;> cases mC_tgt <;> rfl
  · rintro ⟨bC, cB⟩ ⟨h1, h2⟩
    exact Prod.ext (xor_solve_r _ _ _ _ h1) (xor_solve_r _ _ _ _ h2)

theorem gf16_partyB_zero_leakage (a b : GF16) (aB cB mA_tgt mC_tgt : Bool) :
    let c := gf16Xor a b
    ∃ p : Bool × Bool,
      (pubMA a aB p.1 = mA_tgt ∧ pubMC c p.2 cB = mC_tgt) ∧
      (∀ q : Bool × Bool, pubMA a aB q.1 = mA_tgt ∧ pubMC c q.2 cB = mC_tgt → q = p) := by
  dsimp only [pubMA, pubMC]
  refine ⟨(xor (xor (msgA a.b0 a.b1 a.b2) aB) mA_tgt,
           xor (xor (msgC (gf16Xor a b).b0 (gf16Xor a b).b1 (gf16Xor a b).b2 (gf16Xor a b).b3) cB) mC_tgt), ?_, ?_⟩
  · constructor
    · cases msgA a.b0 a.b1 a.b2 <;> cases aB <;> cases mA_tgt <;> rfl
    · cases msgC (gf16Xor a b).b0 (gf16Xor a b).b1 (gf16Xor a b).b2 (gf16Xor a b).b3 <;> cases cB <;> cases mC_tgt <;> rfl
  · rintro ⟨aC, cA⟩ ⟨h1, h2⟩
    exact Prod.ext (xor_solve_r _ _ _ _ h1) (xor_solve_l _ _ _ _ h2)

theorem gf16_partyC_zero_leakage (a b : GF16) (aC bC mA_tgt mB_tgt : Bool) :
    ∃ p : Bool × Bool,
      (pubMA a p.1 aC = mA_tgt ∧ pubMB b p.2 bC = mB_tgt) ∧
      (∀ q : Bool × Bool, pubMA a q.1 aC = mA_tgt ∧ pubMB b q.2 bC = mB_tgt → q = p) := by
  dsimp only [pubMA, pubMB]
  refine ⟨(xor (xor (msgA a.b0 a.b1 a.b2) aC) mA_tgt,
           xor (xor (msgB b.b0 b.b1 b.b3) bC) mB_tgt), ?_, ?_⟩
  · constructor
    · cases msgA a.b0 a.b1 a.b2 <;> cases aC <;> cases mA_tgt <;> rfl
    · cases msgB b.b0 b.b1 b.b3 <;> cases bC <;> cases mB_tgt <;> rfl
  · rintro ⟨aB, bA⟩ ⟨h1, h2⟩
    exact Prod.ext (xor_solve_l _ _ _ _ h1) (xor_solve_l _ _ _ _ h2)

theorem gf16_eavesdropper_zero_leakage (a b : GF16) (aB bA cA mA_tgt mB_tgt mC_tgt : Bool) :
    let c := gf16Xor a b
    ∃ p : Bool × Bool × Bool,
      (pubMA a aB p.1 = mA_tgt ∧ pubMB b bA p.2.1 = mB_tgt ∧ pubMC c cA p.2.2 = mC_tgt) ∧
      (∀ q : Bool × Bool × Bool,
        pubMA a aB q.1 = mA_tgt ∧ pubMB b bA q.2.1 = mB_tgt ∧ pubMC c cA q.2.2 = mC_tgt → q = p) := by
  dsimp only [pubMA, pubMB, pubMC]
  refine ⟨(xor (xor (msgA a.b0 a.b1 a.b2) aB) mA_tgt,
           xor (xor (msgB b.b0 b.b1 b.b3) bA) mB_tgt,
           xor (xor (msgC (gf16Xor a b).b0 (gf16Xor a b).b1 (gf16Xor a b).b2 (gf16Xor a b).b3) cA) mC_tgt), ?_, ?_⟩
  · refine ⟨?_, ?_, ?_⟩
    · cases msgA a.b0 a.b1 a.b2 <;> cases aB <;> cases mA_tgt <;> rfl
    · cases msgB b.b0 b.b1 b.b3 <;> cases bA <;> cases mB_tgt <;> rfl
    · cases msgC (gf16Xor a b).b0 (gf16Xor a b).b1 (gf16Xor a b).b2 (gf16Xor a b).b3 <;> cases cA <;> cases mC_tgt <;> rfl
  · rintro ⟨aC, bC, cB⟩ ⟨h1, h2, h3⟩
    exact Prod.ext (xor_solve_r _ _ _ _ h1) (Prod.ext (xor_solve_r _ _ _ _ h2) (xor_solve_r _ _ _ _ h3))

#print axioms odd_char_zero_comm_mul
#print axioms odd_mod_zero_comm_mul
#print axioms char2_cross_term_zero_comm
#print axioms char2_alternating_form4_zero_comm
#print axioms gf16DiagMap_is_square
#print axioms gf16DiagMap_linear
#print axioms gf16_exact_diagonal_polarization
#print axioms gf16_from_and_shares
#print axioms gf16_dealerless_3bit_zero_leakage_3pc_correct
#print axioms gf16_partyA_zero_leakage
#print axioms gf16_partyB_zero_leakage
#print axioms gf16_partyC_zero_leakage
#print axioms gf16_eavesdropper_zero_leakage

end DiagonalPolarizationSketch
