# `quadsketch-db`

**Dealerless sub-bit-per-gate private three-party computation, Diagonal Polarization finite-field arithmetic, and composable linear sketches for parity-coded (`1.5×` RAID-5) databases.**

Zero dependencies beyond `numpy>=1.24`. MIT licensed.

---

## What It Does

Given three storage nodes `(A, B, C)` holding parity-coupled data (`C = A ^ B` in characteristic 2, or `A + B + C = 0 mod p` over odd prime fields — `1.5×` storage overhead vs. `3.0×` for 3-server replicated PIR), `quadsketch-db` evaluates nonlinear joins, finite-field arithmetic, and exact or approximate set intersections in **1 simultaneous broadcast round** using **only three pairwise PRG keys** (zero trusted dealer, zero offline Beaver triples, and exact `0.0`-bit semi-honest leakage):

| Module | Primitive | Broadcast Cost | Rounds | Dealer / Leak |
|---|---|---:|---:|---|
| `Dealerless3PC` | Bitwise `A & B`, `A \| B`, `A \ B` | **`0.75` bits/gate** (`-62.5%` vs. Beaver) | 1 | None / `0.0` bits |
| `OddPrimeZeroCommMul` | Multiplication & dot-product mod odd prime $p$ (incl. $2^{61}-1$) | **`0.00` bits/mul** | 0 | None / `0.0` bits |
| `GF16PrivateMul` | Exact $\mathrm{GF}(16)$ ($x^4+x+1$) multiply | **`3.00` bits/nibble** | 1 | None / `0.0` bits |
| `GF256PrivateMul` | Exact $\mathrm{GF}(256)$ (AES/RS) multiply & dot-product | **`6.00` bits/byte** | 1 | None / `0.0` bits |
| `GF65536PrivateMul` | Exact $\mathrm{GF}(2^{16})$ multiply | **`12.00` bits/mul** | 1 | None / `0.0` bits |
| `CLMUL32PrivateMul` | 32-bit carry-less multiply in $\mathbb{F}_2[x]$ (63 output bits) | **`24.00` bits/mul** (`0.381` b/out-bit) | 1 | None / `0.0` bits |
| `AlternatingFormZeroComm` | Alternating bilinear forms $a^\top M b \pmod 2$ | **`0.00` bits/eval** | 0 | None / `0.0` bits |
| `PureXorIBLT` + `ParityDBSparseIntersection` | Exact sparse `SELECT id WHERE A AND B` (`N = 10^6`) | `0.75 N` inter + **`0.56–12.9 KiB`/shard** | 1 | None / `0.0` bits |
| `DyadicParityCardinality` | Dense `SELECT COUNT(*) WHERE A AND B` (`N = 10^6`) | `0.75 N` inter + **`960 B`/shard** | 1 | None / `0.0` bits |

---

## Installation

```bash
pip install git+https://github.com/jounih/quadsketch-db.git
# Or locally from a clone:
pip install -e .
# With test dependencies:
pip install -e ".[dev]"
```

---

## Quickstart

### 1. Dealerless `0.75`-Bit/AND Private 3PC

```python
import numpy as np
from quadsketch_db import Dealerless3PC

rng = np.random.default_rng(0)
a = rng.integers(0, 2, size=102_400, dtype=np.uint8)
b = rng.integers(0, 2, size=102_400, dtype=np.uint8)
c = a ^ b  # RAID-5 parity shard

res = Dealerless3PC.and_shares(a, b, c, private=True, seed=42)
# For production deployments, supply 3 pairwise secret keys expanded via SHAKE-256:
# res = Dealerless3PC.and_shares(a, b, c, private=True, pairwise_keys=(k_ab, k_ac, k_bc))
assert res.bits_per_gate == 0.75
assert np.array_equal(res.z_a ^ res.z_b ^ res.z_c, a & b)

# Exhaustively audit all 16,384 (input, pairwise-key) states for 0.0-bit leakage:
audit = Dealerless3PC.verify_all_16384_states()
assert audit["verified_states"] == 16384.0 and audit["I_ab_M"] == 0.0
```

### 2. Diagonal Polarization: `0`-Bit $\mathbb{F}_{2^{61}-1}$ and `6`-Bit $\mathrm{GF}(256)$

```python
import numpy as np
from quadsketch_db import OddPrimeZeroCommMul, GF256PrivateMul, CLMUL32PrivateMul

# 0-bit multiplication modulo Mersenne prime M61 = 2^61 - 1 (a + b + c = 0 mod M61)
rng = np.random.default_rng(1)
a61 = rng.integers(0, OddPrimeZeroCommMul.M61, size=10_000, dtype=np.uint64)
b61 = rng.integers(0, OddPrimeZeroCommMul.M61, size=10_000, dtype=np.uint64)
r61 = OddPrimeZeroCommMul.mul_mod_m61(a61, b61)
assert r61.broadcast_bits == 0

# Exact 6-bit dealerless zero-leakage GF(256) AES/Reed-Solomon byte multiplication
gf = GF256PrivateMul()
ab = rng.integers(0, 256, size=10_000, dtype=np.uint8)
bb = rng.integers(0, 256, size=10_000, dtype=np.uint8)
rgf = gf.mul_shares(ab, bb, private=True, seed=7)
assert rgf.bits_per_element == 6.0
assert np.array_equal(rgf.y_a ^ rgf.y_b ^ rgf.y_c, gf.mul_reference(ab, bb))

# Exact 24-bit dealerless 32-bit CLMUL (63 output bits -> 0.381 broadcast bits/output-bit)
a32 = rng.integers(0, 1 << 32, size=1_000, dtype=np.uint32)
b32 = rng.integers(0, 1 << 32, size=1_000, dtype=np.uint32)
rcl = CLMUL32PrivateMul.mul_shares(a32, b32, private=True, seed=9)
assert rcl.bits_per_element == 24.0
assert np.array_equal(rcl.y_a ^ rcl.y_b ^ rcl.y_c, CLMUL32PrivateMul.mul_reference(a32, b32))
```

### 3. Exact Sparse Intersection (`PureXorIBLT`) & `960`-Byte Dense Cardinality

```python
import numpy as np
from quadsketch_db import ParityDBSparseIntersection, DyadicParityCardinality

N = 1_000_000
a = np.zeros(N, dtype=np.uint8)
b = np.zeros(N, dtype=np.uint8)
a[:50_000] = 1
b[49_950:99_950] = 1  # |A cap B| = 50 exact matching IDs
c = a ^ b

# Exact sparse recovery in 1.29 KiB/shard (0 FP, 0 FN)
sp = ParityDBSparseIntersection.query(a, b, c, expected_s=50, private=True, seed=11)
assert sp.complete_peel and np.array_equal(sp.recovered_ids, np.arange(49_950, 50_000))

# Dense COUNT(*) estimation in 960 bytes/shard (< 1 KiB)
est = DyadicParityCardinality.query(a, b, c, private=True, seed=12)
assert est.client_bytes_per_shard == 960
```

---

## Measured Benchmarks (CPU, Pure NumPy)

- **Bit-sliced `Dealerless3PC` (`102,400` gates):** `0.750` bits/AND (`-25.0%` vs. naive 1-writer, `-62.5%` vs. Beaver), `~1.67 B gates/s` bit-sliced private core (`~241 M gates/s` end-to-end with pack/unpack), `0` bit errors.
- **`OddPrimeZeroCommMul` ($\mathbb{F}_{2^{61}-1}$, `100,000` elements):** `0` broadcast bits, `~12.9 M mul/s`, `0` errors.
- **`GF256PrivateMul` (`102,400` byte muls + dot-product):** `6.000` bits/byte, `~17.7 M bytes/s` private (`~20.7 M bytes/s` plain), `0` errors.
- **`ParityDBSparseIntersection` (`N = 1,000,000`, `|A| = |B| = 50,000`, `s ∈ {10, 50, 200, 500}`):** `80/80` (`100%`) exact recovery (`0` FP, `0` FN), `0.56–12.89 KiB/shard` (`9.5×–217×` compression vs. raw bitmap shares), `96–138 ms` end-to-end (overflow-free 64-bit Lemire hashing).
- **`DyadicParityCardinality` (`N = 1,000,000`, `W ∈ {50, 500, 5k, 50k, 250k}`):** `960 B/shard`, `1.8%–5.7%` mean relative error across 5 orders of magnitude, `62–98 ms` end-to-end.

---

## Honest Scope & Security Model Note

- **Parity-coupled (`C = A ^ B`) storage assumption:** Every sub-1-bit nonlinear bandwidth gain in `quadsketch-db` relies on RAID-5 parity coupling across three nodes (`a ^ b ^ c = 0` in characteristic 2, or `a + b + c = 0 mod p` over odd prime fields). Maintaining parity on writes incurs the standard RAID-5 single-XOR delta per modified record.
- **Semi-honest 1-party honest-majority model (distinct from 2-of-3 RSS / `ABY3`):** Each data shard holds its own plaintext column (`A` holds `a`, `B` holds `b`, `C` holds `a ^ b`). The `Dealerless3PC` privacy guarantee ensures that the public broadcast transcript leaks **exact `0.0` bits** about the other parties' private inputs to any single semi-honest party or external eavesdropper, and outputs additive XOR shares `z_A ^ z_B ^ z_C = a & b` suitable for linear downstream aggregation (XOR sketches, dot-products, parities, or single-layer gating). Unlike 2-of-3 replicated secret sharing (`ABY3`), outputs are additive rather than replicated, so arbitrary multi-layer Boolean circuit composition would require re-sharing between layers.
- **Four-shard boundary:** Extending direct parity coupling to `k = 4` shards (`a ^ b ^ c ^ d = 0`) cannot remain below `1.0` bit/gate at blocklengths `t ∈ {1, 2}` (`MAJ_3` has an exact `t = 2` lower bound of `>= 1.7075` bits/gate; `AND_3` has `>= 1.0000` bit/gate, so any sub-bit `AND_3` code would require `t >= 3`).

---

## Paper, Formal Verification & Citation

- **Preprint (HexagonMath):** [`hexagon:2612.12534`](https://hexagonmath.org/abs/2612.12534) — *Dealerless Sub-Bit-Per-Gate Private Three-Party Computation, Diagonal Polarization, and Exact Parity-Coded Database Intersection* (16 pp., 3 figures).
- **Archival Release (Zenodo):** [DOI `10.5281/zenodo.25803418`](https://zenodo.org/records/25803418) (CC-BY-4.0: PDF, LaTeX source, `verify_paper.py`, figure generator, Lean 4 certificates, and `quadsketch-db-0.1.0.tar.gz`).
- **Lean 4.37.1 Formalization (`lean/`):** Two standalone zero-Mathlib (`import Init`) certificates—`DealerlessMaskedGHZ3PC.lean` (6 theorems) and `DiagonalPolarizationSketch.lean` (13 theorems)—machine-checked with `lean -DwarningAsError=true` and `leanchecker --fresh` (empty axiom set `[]`, zero `sorry`, zero `native_decide`).

```bibtex
@misc{helminen2026dealerless3pc,
  author       = {Jouni Helminen},
  title        = {Dealerless Sub-Bit-Per-Gate Private Three-Party Computation, Diagonal Polarization, and Exact Parity-Coded Database Intersection},
  year         = {2026},
  month        = dec,
  doi          = {10.5281/zenodo.25803418},
  url          = {https://hexagonmath.org/abs/2612.12534},
  note         = {HexagonMath 2612.12534; code at \url{https://github.com/jounih/quadsketch-db}}
}
```

---

## License

MIT License — see [LICENSE](LICENSE).

Contact: jouni@helminen.co
