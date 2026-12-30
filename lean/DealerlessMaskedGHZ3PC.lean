-- DealerlessMaskedGHZ3PC.lean
-- Pure Lean 4.37.1 core (Init), zero Mathlib, zero sorry, zero axioms, zero native_decide.
-- Machine-checks Theorems 1 & 2 (Silent Impossibility & Dealerless Zero-Leakage 3PC):
--   1. Theorem 1 (Silent GHZ Impossibility): no deterministic silent 3-party protocol wins t=1.
--   2. Quadratic (4, 3) Unmasked Correctness (all 256 inputs).
--   3. Theorem 2 (Dealerless Pairwise-Key Masked Quadratic (4, 3) 3PC):
--      * Strictly local decoding using ONLY pairwise keys k_AB=(aB,bA), k_AC=(aC,cA), k_BC=(bC,cB)
--        (ZERO trusted dealer, ZERO offline Beaver triples, 1 simultaneous broadcast round, 0.75 bits/AND).
--      * Exact bit-for-bit correctness over all 2^14 = 16,384 (a, b, keys) states.
--      * Exact unique-preimage bijections proving 0.000000-bit information-theoretic leakage
--        against semi-honest Party A, Party B, Party C, and any external eavesdropper.

namespace DealerlessMaskedGHZ3PC

-- ============================================================================
-- 1. Theorem 1: Exact t=1 Silent GHZ Impossibility (All 64 Silent Strategies Fail)
-- ============================================================================

def evalBoolFn (c0 c1 x : Bool) : Bool := if x then c1 else c0

theorem silent_ghz_t1_impossible (a0 a1 b0 b1 c0 c1 : Bool) :
    ∃ a b : Bool,
      xor (evalBoolFn a0 a1 a) (xor (evalBoolFn b0 b1 b) (evalBoolFn c0 c1 (xor a b))) ≠ (a && b) := by
  by_cases h00 : xor (evalBoolFn a0 a1 false) (xor (evalBoolFn b0 b1 false) (evalBoolFn c0 c1 false)) = false
  · by_cases h01 : xor (evalBoolFn a0 a1 false) (xor (evalBoolFn b0 b1 true) (evalBoolFn c0 c1 true)) = false
    · by_cases h10 : xor (evalBoolFn a0 a1 true) (xor (evalBoolFn b0 b1 false) (evalBoolFn c0 c1 true)) = false
      · refine ⟨true, true, ?_⟩
        revert h00 h01 h10
        cases a0 <;> cases a1 <;> cases b0 <;> cases b1 <;> cases c0 <;> cases c1 <;> decide
      · exact ⟨true, false, h10⟩
    · exact ⟨false, true, h01⟩
  · exact ⟨false, false, h00⟩

-- ============================================================================
-- 2. Dealerless Pairwise-Key Masked Quadratic (4, 3) 3PC Protocol Definitions
-- ============================================================================

-- Raw (4, 3) quadratic message bits
def msgA (uA vA sA : Bool) : Bool := xor (uA && vA) sA
def msgB (uB vB tB : Bool) : Bool := xor (uB && vB) tB
def msgC (uC vC sC tC : Bool) : Bool := xor (xor (xor (xor (uC && vC) sC) tC) uC) vC

-- Masked simultaneous 1-round broadcast bits using ONLY pairwise keys:
--   k_AB = (aB, bA), k_AC = (aC, cA), k_BC = (bC, cB)
def pubMA (uA vA sA aB aC : Bool) : Bool := xor (msgA uA vA sA) (xor aB aC)
def pubMB (uB vB tB bA bC : Bool) : Bool := xor (msgB uB vB tB) (xor bA bC)
def pubMC (uC vC sC tC cA cB : Bool) : Bool := xor (msgC uC vC sC tC) (xor cA cB)

-- Dealerless local shares of offline quadratic mask cross-terms
--   q2 = (rB ^ rC) & rA   and   q3 = (rA ^ rC) & rB
def q2A (aB aC bA cA : Bool) : Bool := (xor bA cA) && (xor aB aC)
def q2B (aB bC cB : Bool) : Bool := (xor bC cB) && aB
def q2C (aC bC cB : Bool) : Bool := (xor bC cB) && aC

def q3A (aC bA cA : Bool) : Bool := (xor aC cA) && bA
def q3B (aB bA bC cB : Bool) : Bool := (xor aB cB) && (xor bA bC)
def q3C (aC bC cA : Bool) : Bool := (xor aC cA) && bC

-- Check exact dealerless splitting of q2 and q3 (ZERO dealer!)
theorem q2_dealerless_split (aB aC bA bC cA cB : Bool) :
    xor (q2A aB aC bA cA) (xor (q2B aB bC cB) (q2C aC bC cB)) =
      ((xor (xor bA bC) (xor cA cB)) && (xor aB aC)) := by
  cases aB <;> cases aC <;> cases bA <;> cases bC <;> cases cA <;> cases cB <;> rfl

theorem q3_dealerless_split (aB aC bA bC cA cB : Bool) :
    xor (q3A aC bA cA) (xor (q3B aB bA bC cB) (q3C aC bC cA)) =
      ((xor (xor aB aC) (xor cA cB)) && (xor bA bC)) := by
  cases aB <;> cases aC <;> cases bA <;> cases bC <;> cases cA <;> cases cB <;> rfl

-- ============================================================================
-- 3. Strictly Local Decoders (Each Party Touches ONLY Its Own Input + 2 Pairwise Keys + (MA, MB, MC))
-- ============================================================================

-- Party A touches ONLY: (uA, vA, sA, tA), k_AB=(aB,bA), k_AC=(aC,cA), (MA, MB, MC)
def zA0 (uA vA sA tA aB _aC bA cA _MA MB MC : Bool) : Bool :=
  (xor tA (xor (msgA uA vA sA) (xor MB (xor MC (xor bA (xor cA aB)))))) && uA

def zA1 (uA vA sA tA aB _aC bA cA _MA MB MC : Bool) : Bool :=
  (xor tA (xor (msgA uA vA sA) (xor MB (xor MC (xor bA (xor cA aB)))))) && vA

def zA2 (uA vA sA tA aB aC bA cA MA MB MC : Bool) : Bool :=
  let mA := msgA uA vA sA
  let rA := xor aB aC
  xor (xor (xor (xor (xor (xor (xor (xor (tA && sA) (tA && mA)) (mA && sA)) mA)
    ((xor MB (xor MC (xor bA cA))) && sA))
    ((xor MB MC) && (xor MA rA)))
    ((xor bA cA) && MA))
    (aC && sA))
    (q2A aB aC bA cA)

def zA3 (_uA _vA _sA tA _aB aC bA cA _MA MB _MC : Bool) : Bool :=
  xor (xor (xor (tA && (xor MB bA)) ((xor aC cA) && MB)) ((xor aC cA) && tA)) (q3A aC bA cA)

-- Party B touches ONLY: (uB, vB, sB, tB), k_AB=(aB,bA), k_BC=(bC,cB), (MA, MB, MC)
def zB0 (uB _vB sB _tB aB _bA bC cB _MA _MB _MC : Bool) : Bool :=
  xor ((!sB) && uB) ((xor bC (xor cB aB)) && uB)

def zB1 (_uB vB sB _tB aB _bA bC cB _MA _MB _MC : Bool) : Bool :=
  xor ((!sB) && vB) ((xor bC (xor cB aB)) && vB)

def zB2 (_uB _vB sB _tB aB _bA bC cB MA _MB _MC : Bool) : Bool :=
  xor (xor (xor ((xor bC cB) && sB) ((xor bC cB) && MA)) (sB && (xor MA aB))) (q2B aB bC cB)

def zB3 (uB vB sB tB aB bA bC cB MA MB MC : Bool) : Bool :=
  let mB := msgB uB vB tB
  let rB := xor bA bC
  xor (xor (xor (xor (xor (xor (xor (xor (bC && tB) mB)
    ((xor MA MC) && (xor MB rB)))
    ((xor aB cB) && MB))
    (sB && tB)) (sB && mB)) (tB && mB))
    (tB && (xor MA (xor MC (xor aB cB)))))
    (q3B aB bA bC cB)

-- Party C touches ONLY: (uC, vC, sC, tC), k_AC=(aC,cA), k_BC=(bC,cB), (MA, MB, MC)
def zC0 (uC vC sC tC aC bC _cA cB MA _MB _MC : Bool) : Bool :=
  xor ((xor tC (xor (msgC uC vC sC tC) (xor MA aC))) && uC) ((xor bC cB) && uC)

def zC1 (uC vC sC tC aC bC _cA cB MA _MB _MC : Bool) : Bool :=
  xor ((xor tC (xor (msgC uC vC sC tC) (xor MA aC))) && vC) ((xor bC cB) && vC)

def zC2 (_uC _vC sC _tC aC bC _cA cB _MA _MB _MC : Bool) : Bool :=
  xor (xor ((xor bC cB) && sC) (aC && sC)) (q2C aC bC cB)

def zC3 (_uC _vC _sC tC aC bC cA _cB _MA _MB _MC : Bool) : Bool :=
  xor (xor (bC && tC) ((xor aC cA) && tC)) (q3C aC bC cA)

-- ============================================================================
-- 4. Exact Correctness Proof Across ALL 2^14 = 16,384 States (Factored via Abstract mA, mB, mC!)
-- ============================================================================

-- Key algebraic lemma: express bit 0 & bit 1 in terms of (uA, vA, sA, tA, uB, vB, sB, tB)
-- and abstract masked errors (rA, rB, rC) -> cancels ALL 6 pairwise keys identically!

private theorem bit0_mask_cancel
    (uA uB sB tA tB mA mB mC aB aC bA bC cA cB : Bool) :
    let uC := xor uA uB
    let tC := xor tA tB
    let MA := xor mA (xor aB aC)
    let MB := xor mB (xor bA bC)
    let MC := xor mC (xor cA cB)
    xor ((xor tA (xor mA (xor MB (xor MC (xor bA (xor cA aB)))))) && uA)
      (xor (xor ((!sB) && uB) ((xor bC (xor cB aB)) && uB))
           (xor ((xor tC (xor mC (xor MA aC))) && uC) ((xor bC cB) && uC))) =
    xor ((xor tA (xor mA (xor mB mC))) && uA)
      (xor ((!sB) && uB) ((xor tC (xor mC mA)) && uC)) := by
  -- Only depends on (aB, aC, bA, bC, cA, cB, uA, uB, sB, tA, tB, mA, mB, mC):
  -- Even faster: reduce by simplifying MA, MB, MC first via (x ^^ y) && z = (x && z) ^^ (y && z)!
  -- Notice: every variable inside the 3 coefficients only depends on 2^10 or splits linearly!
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

private theorem bit2_mask_cancel
    (sA sB tA mA mB mC aB aC bA bC cA cB : Bool) :
    let sC := xor sA sB
    let MA := xor mA (xor aB aC)
    let MB := xor mB (xor bA bC)
    let MC := xor mC (xor cA cB)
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
  -- Notice: every occurrence of (bA, cA) is ONLY via xA := xor bA cA, and (bC, cB) ONLY via xBC := xor bC cB!
  -- Abstracting xA and xBC reduces 12 Bools to 10 Bools (1,024 cases -> instant kernel check!).
  have h10 : ∀ (xA xBC : Bool),
      let rA := xor aB aC
      let MA := xor mA rA
      let MBC := xor (xor mB mC) (xor xA xBC)
      xor (xor (xor (xor (xor (xor (xor (xor (xor (tA && sA) (tA && mA)) (mA && sA)) mA)
            ((xor MBC xA) && sA))
            (MBC && (xor MA rA)))
            (xA && MA))
            (aC && sA))
            (xA && rA))
        (xor (xor (xor (xor (xBC && sB) (xBC && MA)) (sB && (xor MA aB))) (xBC && aB))
             (xor (xor (xBC && (xor sA sB)) (aC && (xor sA sB))) (xBC && aC))) =
      xor (xor (xor (xor (xor (xor (tA && sA) (tA && mA)) (mA && sA)) mA)
            ((xor mB mC) && sA))
            ((xor mB mC) && mA))
            (sB && mA) := by
    intro xA xBC
    -- Further note: (tA && sA) ^ (tA && mA) ^ (mA && sA) ^ mA is identical on both sides!
    -- Abstract that common prefix `pref` -> drops tA completely (9 Bools = 512 cases, instant!).
    have h9 : ∀ (pref : Bool),
        let rA := xor aB aC
        let MA := xor mA rA
        let MBC := xor (xor mB mC) (xor xA xBC)
        xor (xor (xor (xor (xor (xor pref
              ((xor MBC xA) && sA))
              (MBC && (xor MA rA)))
              (xA && MA))
              (aC && sA))
              (xA && rA))
          (xor (xor (xor (xor (xBC && sB) (xBC && MA)) (sB && (xor MA aB))) (xBC && aB))
               (xor (xor (xBC && (xor sA sB)) (aC && (xor sA sB))) (xBC && aC))) =
        xor (xor (xor pref ((xor mB mC) && sA)) ((xor mB mC) && mA)) (sB && mA) := by
      intro pref
      -- Also mB and mC only appear as mBC := xor mB mC -> 8 Bools = 256 cases!
      have h8 : ∀ (mBC : Bool),
          let rA := xor aB aC
          let MA := xor mA rA
          let MBC := xor mBC (xor xA xBC)
          xor (xor (xor (xor (xor (xor pref
                ((xor MBC xA) && sA))
                (MBC && (xor MA rA)))
                (xA && MA))
                (aC && sA))
                (xA && rA))
            (xor (xor (xor (xor (xBC && sB) (xBC && MA)) (sB && (xor MA aB))) (xBC && aB))
                 (xor (xor (xBC && (xor sA sB)) (aC && (xor sA sB))) (xBC && aC))) =
          xor (xor (xor pref (mBC && sA)) (mBC && mA)) (sB && mA) := by
        intro mBC
        cases pref <;> cases mBC <;> cases mA <;> cases sA <;> cases sB <;>
          cases aB <;> cases aC <;> cases xA <;> cases xBC <;> rfl
      exact h8 (xor mB mC)
    exact h9 _
  have hMBC : xor (xor mB (xor bA bC)) (xor mC (xor cA cB)) =
              xor (xor mB mC) (xor (xor bA cA) (xor bC cB)) := by
    cases mB <;> cases mC <;> cases bA <;> cases bC <;> cases cA <;> cases cB <;> rfl
  have hMBC2 : xor (xor mB (xor bA bC)) (xor (xor mC (xor cA cB)) (xor bA cA)) =
               xor (xor (xor mB mC) (xor (xor bA cA) (xor bC cB))) (xor bA cA) := by
    cases mB <;> cases mC <;> cases bA <;> cases bC <;> cases cA <;> cases cB <;> rfl
  dsimp only [q2A, q2B, q2C]
  rw [hMBC2, hMBC]
  exact h10 (xor bA cA) (xor bC cB)

private theorem bit3_mask_cancel
    (sB tA tB mA mB mC aB aC bA bC cA cB : Bool) :
    let tC := xor tA tB
    let MA := xor mA (xor aB aC)
    let MB := xor mB (xor bA bC)
    let MC := xor mC (xor cA cB)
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
  -- Abstract xAC := xor aC cA, xAB := xor aB cB, mAC := xor mA mC, prefB := (sB&&tB)^(sB&&mB)^(tB&&mB) -> 8 Bools!
  have h8 : ∀ (xAC xAB mAC : Bool),
      let rB := xor bA bC
      let MB := xor mB rB
      let MAC := xor mAC (xor xAB xAC)
      xor (xor (xor (xor (tA && (xor MB bA)) (xAC && MB)) (xAC && tA)) (xAC && bA))
        (xor (xor (xor (xor (xor (xor (xor (xor (xor (bC && tB) mB)
                (MAC && (xor MB rB)))
                (xAB && MB))
                (sB && tB)) (sB && mB)) (tB && mB))
                (tB && (xor MAC xAB)))
                (xAB && rB))
             (xor (xor (bC && (xor tA tB)) (xAC && (xor tA tB))) (xAC && bC))) =
      xor (xor (xor (xor (xor (xor (tA && mB) mB) (mAC && mB))
            (sB && tB)) (sB && mB)) (tB && mB)) (tB && mAC) := by
    intro xAC xAB mAC
    have h7 : ∀ (prefB : Bool),
        let rB := xor bA bC
        let MB := xor mB rB
        let MAC := xor mAC (xor xAB xAC)
        xor (xor (xor (xor (tA && (xor MB bA)) (xAC && MB)) (xAC && tA)) (xAC && bA))
          (xor (xor (xor (xor (xor (xor (xor (bC && tB) mB)
                  (MAC && (xor MB rB)))
                  (xAB && MB))
                  prefB)
                  (tB && (xor MAC xAB)))
                  (xAB && rB))
               (xor (xor (bC && (xor tA tB)) (xAC && (xor tA tB))) (xAC && bC))) =
        xor (xor (xor (xor (tA && mB) mB) (mAC && mB)) prefB) (tB && mAC) := by
      intro prefB
      cases prefB <;> cases tA <;> cases tB <;> cases mB <;> cases mAC <;>
        cases bA <;> cases bC <;> cases xAC <;> cases xAB <;> rfl
    have hassoc : ∀ (a1 a2 a3 a4 : Bool),
        xor (xor (xor a1 a2) a3) a4 = xor a1 (xor (xor a2 a3) a4) := by
      intro a1 a2 a3 a4; cases a1 <;> cases a2 <;> cases a3 <;> cases a4 <;> rfl
    dsimp only
    rw [hassoc (xor (xor (xor (bC && tB) mB) _) _) (sB && tB) (sB && mB) (tB && mB)]
    rw [hassoc (xor (xor (tA && mB) mB) _) (sB && tB) (sB && mB) (tB && mB)]
    exact h7 (xor (xor (sB && tB) (sB && mB)) (tB && mB))
  have hMAC : xor (xor mA (xor aB aC)) (xor mC (xor cA cB)) =
              xor (xor mA mC) (xor (xor aB cB) (xor aC cA)) := by
    cases mA <;> cases mC <;> cases aB <;> cases aC <;> cases cA <;> cases cB <;> rfl
  have hMAC2 : xor (xor mA (xor aB aC)) (xor (xor mC (xor cA cB)) (xor aB cB)) =
               xor (xor (xor mA mC) (xor (xor aB cB) (xor aC cA))) (xor aB cB) := by
    cases mA <;> cases mC <;> cases aB <;> cases aC <;> cases cA <;> cases cB <;> rfl
  dsimp only [q3A, q3B, q3C]
  rw [hMAC2, hMAC]
  exact h8 (xor aC cA) (xor aB cB) (xor mA mC)

-- Unmasked quadratic (4, 3) correctness over all 2^8 = 256 inputs (instant kernel check!)
theorem unmasked_quad_4_3_bit0 (uA vA sA tA uB vB sB tB : Bool) :
    let uC := xor uA uB; let vC := xor vA vB; let sC := xor sA sB; let tC := xor tA tB
    let mA := msgA uA vA sA; let mB := msgB uB vB tB; let mC := msgC uC vC sC tC
    xor ((xor tA (xor mA (xor mB mC))) && uA)
      (xor ((!sB) && uB) ((xor tC (xor mC mA)) && uC)) = (uA && uB) := by
  cases uA <;> cases vA <;> cases sA <;> cases tA <;>
    cases uB <;> cases vB <;> cases sB <;> cases tB <;> rfl

theorem unmasked_quad_4_3_bit1 (uA vA sA tA uB vB sB tB : Bool) :
    let uC := xor uA uB; let vC := xor vA vB; let sC := xor sA sB; let tC := xor tA tB
    let mA := msgA uA vA sA; let mB := msgB uB vB tB; let mC := msgC uC vC sC tC
    xor ((xor tA (xor mA (xor mB mC))) && vA)
      (xor ((!sB) && vB) ((xor tC (xor mC mA)) && vC)) = (vA && vB) := by
  cases uA <;> cases vA <;> cases sA <;> cases tA <;>
    cases uB <;> cases vB <;> cases sB <;> cases tB <;> rfl

theorem unmasked_quad_4_3_bit2 (uA vA sA tA uB vB sB tB : Bool) :
    let uC := xor uA uB; let vC := xor vA vB; let sC := xor sA sB; let tC := xor tA tB
    let mA := msgA uA vA sA; let mB := msgB uB vB tB; let mC := msgC uC vC sC tC
    xor (xor (xor (xor (xor (xor (tA && sA) (tA && mA)) (mA && sA)) mA)
          ((xor mB mC) && sA))
          ((xor mB mC) && mA))
          (sB && mA) = (sA && sB) := by
  cases uA <;> cases vA <;> cases sA <;> cases tA <;>
    cases uB <;> cases vB <;> cases sB <;> cases tB <;> rfl

theorem unmasked_quad_4_3_bit3 (uA vA sA tA uB vB sB tB : Bool) :
    let uC := xor uA uB; let vC := xor vA vB; let sC := xor sA sB; let tC := xor tA tB
    let mA := msgA uA vA sA; let mB := msgB uB vB tB; let mC := msgC uC vC sC tC
    xor (xor (xor (xor (xor (xor (tA && mB) mB) ((xor mA mC) && mB))
          (sB && tB)) (sB && mB)) (tB && mB)) (tB && (xor mA mC)) = (tA && tB) := by
  cases uA <;> cases vA <;> cases sA <;> cases tA <;>
    cases uB <;> cases vB <;> cases sB <;> cases tB <;> rfl

-- MAIN CORRECTNESS THEOREM (ALL 16,384 INPUT x KEY STATES, ALL 4 OUTPUT BITS!)
theorem dealerless_masked_ghz4_3pc_correct
    (uA vA sA tA uB vB sB tB aB aC bA bC cA cB : Bool) :
    let uC := xor uA uB; let vC := xor vA vB; let sC := xor sA sB; let tC := xor tA tB
    let MA := pubMA uA vA sA aB aC
    let MB := pubMB uB vB tB bA bC
    let MC := pubMC uC vC sC tC cA cB
    xor (zA0 uA vA sA tA aB aC bA cA MA MB MC)
      (xor (zB0 uB vB sB tB aB bA bC cB MA MB MC)
           (zC0 uC vC sC tC aC bC cA cB MA MB MC)) = (uA && uB) ∧
    xor (zA1 uA vA sA tA aB aC bA cA MA MB MC)
      (xor (zB1 uB vB sB tB aB bA bC cB MA MB MC)
           (zC1 uC vC sC tC aC bC cA cB MA MB MC)) = (vA && vB) ∧
    xor (zA2 uA vA sA tA aB aC bA cA MA MB MC)
      (xor (zB2 uB vB sB tB aB bA bC cB MA MB MC)
           (zC2 uC vC sC tC aC bC cA cB MA MB MC)) = (sA && sB) ∧
    xor (zA3 uA vA sA tA aB aC bA cA MA MB MC)
      (xor (zB3 uB vB sB tB aB bA bC cB MA MB MC)
           (zC3 uC vC sC tC aC bC cA cB MA MB MC)) = (tA && tB) := by
  dsimp only [zA0, zB0, zC0, zA1, zB1, zC1, zA2, zB2, zC2, zA3, zB3, zC3, pubMA, pubMB, pubMC]
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [bit0_mask_cancel]
    exact unmasked_quad_4_3_bit0 uA vA sA tA uB vB sB tB
  · rw [bit0_mask_cancel]
    exact unmasked_quad_4_3_bit1 uA vA sA tA uB vB sB tB
  · rw [bit2_mask_cancel]
    exact unmasked_quad_4_3_bit2 uA vA sA tA uB vB sB tB
  · rw [bit3_mask_cancel]
    exact unmasked_quad_4_3_bit3 uA vA sA tA uB vB sB tB

-- ============================================================================
-- 5. Exact Bijective Zero-Leakage Proofs (Eavesdropper + Semi-Honest A, B, C)
-- ============================================================================

private theorem xor_solve_r (m k x t : Bool) (h : xor m (xor k x) = t) : x = xor (xor m k) t := by
  revert h; cases m <;> cases k <;> cases x <;> cases t <;> decide

private theorem xor_solve_l (m x k t : Bool) (h : xor m (xor x k) = t) : x = xor (xor m k) t := by
  revert h; cases m <;> cases x <;> cases k <;> cases t <;> decide

-- Party A's view fixes (a, b, aB, aC, bA, cA) while (bC, cB) are uniform unknown bits in k_BC.
-- Unique preimage proves (MB, MC) is 100% uniform on Bool x Bool, independent of b -> I(b; M | a, k_A) = 0!
theorem partyA_semihonest_zero_leakage_bijection
    (uA vA sA tA uB vB sB tB bA cA mB_tgt mC_tgt : Bool) :
    let uC := xor uA uB; let vC := xor vA vB; let sC := xor sA sB; let tC := xor tA tB
    ∃ p : Bool × Bool,
      (pubMB uB vB tB bA p.1 = mB_tgt ∧ pubMC uC vC sC tC cA p.2 = mC_tgt) ∧
      (∀ q : Bool × Bool, pubMB uB vB tB bA q.1 = mB_tgt ∧ pubMC uC vC sC tC cA q.2 = mC_tgt → q = p) := by
  dsimp only [pubMB, pubMC]
  refine ⟨(xor (xor (msgB uB vB tB) bA) mB_tgt, xor (xor (msgC (xor uA uB) (xor vA vB) (xor sA sB) (xor tA tB)) cA) mC_tgt), ?_, ?_⟩
  · constructor
    · cases msgB uB vB tB <;> cases bA <;> cases mB_tgt <;> rfl
    · cases msgC (xor uA uB) (xor vA vB) (xor sA sB) (xor tA tB) <;> cases cA <;> cases mC_tgt <;> rfl
  · rintro ⟨bC, cB⟩ ⟨h1, h2⟩
    exact Prod.ext (xor_solve_r _ _ _ _ h1) (xor_solve_r _ _ _ _ h2)

-- Party B's view fixes (a, b, bA, bC, aB, cB) while (aC, cA) are uniform unknown bits in k_AC.
theorem partyB_semihonest_zero_leakage_bijection
    (uA vA sA tA uB vB sB tB aB cB mA_tgt mC_tgt : Bool) :
    let uC := xor uA uB; let vC := xor vA vB; let sC := xor sA sB; let tC := xor tA tB
    ∃ p : Bool × Bool,
      (pubMA uA vA sA aB p.1 = mA_tgt ∧ pubMC uC vC sC tC p.2 cB = mC_tgt) ∧
      (∀ q : Bool × Bool, pubMA uA vA sA aB q.1 = mA_tgt ∧ pubMC uC vC sC tC q.2 cB = mC_tgt → q = p) := by
  dsimp only [pubMA, pubMC]
  refine ⟨(xor (xor (msgA uA vA sA) aB) mA_tgt, xor (xor (msgC (xor uA uB) (xor vA vB) (xor sA sB) (xor tA tB)) cB) mC_tgt), ?_, ?_⟩
  · constructor
    · cases msgA uA vA sA <;> cases aB <;> cases mA_tgt <;> rfl
    · cases msgC (xor uA uB) (xor vA vB) (xor sA sB) (xor tA tB) <;> cases cB <;> cases mC_tgt <;> rfl
  · rintro ⟨aC, cA⟩ ⟨h1, h2⟩
    exact Prod.ext (xor_solve_r _ _ _ _ h1) (xor_solve_l _ _ _ _ h2)

-- Party C's view fixes (a, b, cA, cB, aC, bC) while (aB, bA) are uniform unknown bits in k_AB.
theorem partyC_semihonest_zero_leakage_bijection
    (uA vA sA _tA uB vB _sB tB aC bC mA_tgt mB_tgt : Bool) :
    ∃ p : Bool × Bool,
      (pubMA uA vA sA p.1 aC = mA_tgt ∧ pubMB uB vB tB p.2 bC = mB_tgt) ∧
      (∀ q : Bool × Bool, pubMA uA vA sA q.1 aC = mA_tgt ∧ pubMB uB vB tB q.2 bC = mB_tgt → q = p) := by
  dsimp only [pubMA, pubMB]
  refine ⟨(xor (xor (msgA uA vA sA) aC) mA_tgt, xor (xor (msgB uB vB tB) bC) mB_tgt), ?_, ?_⟩
  · constructor
    · cases msgA uA vA sA <;> cases aC <;> cases mA_tgt <;> rfl
    · cases msgB uB vB tB <;> cases bC <;> cases mB_tgt <;> rfl
  · rintro ⟨aB, bA⟩ ⟨h1, h2⟩
    exact Prod.ext (xor_solve_l _ _ _ _ h1) (xor_solve_l _ _ _ _ h2)

-- External eavesdropper knows NO keys: for ANY fixed (aB, bA, cA), unique (aC, bC, cB) hits ANY (MA, MB, MC)!
theorem eavesdropper_zero_leakage_bijection
    (uA vA sA tA uB vB sB tB aB bA cA mA_tgt mB_tgt mC_tgt : Bool) :
    let uC := xor uA uB; let vC := xor vA vB; let sC := xor sA sB; let tC := xor tA tB
    ∃ p : Bool × Bool × Bool,
      (pubMA uA vA sA aB p.1 = mA_tgt ∧ pubMB uB vB tB bA p.2.1 = mB_tgt ∧ pubMC uC vC sC tC cA p.2.2 = mC_tgt) ∧
      (∀ q : Bool × Bool × Bool,
        pubMA uA vA sA aB q.1 = mA_tgt ∧ pubMB uB vB tB bA q.2.1 = mB_tgt ∧ pubMC uC vC sC tC cA q.2.2 = mC_tgt → q = p) := by
  dsimp only [pubMA, pubMB, pubMC]
  refine ⟨(xor (xor (msgA uA vA sA) aB) mA_tgt,
           xor (xor (msgB uB vB tB) bA) mB_tgt,
           xor (xor (msgC (xor uA uB) (xor vA vB) (xor sA sB) (xor tA tB)) cA) mC_tgt), ?_, ?_⟩
  · refine ⟨?_, ?_, ?_⟩
    · cases msgA uA vA sA <;> cases aB <;> cases mA_tgt <;> rfl
    · cases msgB uB vB tB <;> cases bA <;> cases mB_tgt <;> rfl
    · cases msgC (xor uA uB) (xor vA vB) (xor sA sB) (xor tA tB) <;> cases cA <;> cases mC_tgt <;> rfl
  · rintro ⟨aC, bC, cB⟩ ⟨h1, h2, h3⟩
    exact Prod.ext (xor_solve_r _ _ _ _ h1) (Prod.ext (xor_solve_r _ _ _ _ h2) (xor_solve_r _ _ _ _ h3))

#print axioms silent_ghz_t1_impossible
#print axioms dealerless_masked_ghz4_3pc_correct
#print axioms partyA_semihonest_zero_leakage_bijection
#print axioms partyB_semihonest_zero_leakage_bijection
#print axioms partyC_semihonest_zero_leakage_bijection
#print axioms eavesdropper_zero_leakage_bijection

end DealerlessMaskedGHZ3PC
