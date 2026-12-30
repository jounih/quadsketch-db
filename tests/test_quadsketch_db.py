"""Comprehensive isolated test suite for quadsketch-db (zero external/repo dependencies)."""

from __future__ import annotations

import math
import time
import numpy as np
import pytest

import quadsketch_db as qdb
from quadsketch_db import (
    AlternatingFormZeroComm,
    CLMUL32PrivateMul,
    Dealerless3PC,
    DyadicParityCardinality,
    GF16PrivateMul,
    GF256PrivateMul,
    GF65536PrivateMul,
    M61,
    OddPrimeZeroCommMul,
    ParityDBSparseIntersection,
    PureXorIBLT,
)


def test_dealerless_3pc_exhaustive_16384_states():
    audit = Dealerless3PC.verify_all_16384_states()
    assert audit["verified_states"] == 16384.0
    assert audit["I_ab_M"] == 0.0
    assert audit["I_and_M"] == 0.0
    assert audit["I_b_M_given_aKa"] == 0.0
    assert audit["I_a_M_given_bKb"] == 0.0
    assert audit["I_a_M_given_cKc"] == 0.0


@pytest.mark.parametrize("n", [0, 1, 2, 3, 4, 5, 17, 255, 256, 259, 4096])
@pytest.mark.parametrize("private", [False, True])
def test_dealerless_3pc_arbitrary_lengths_and_predicates(n: int, private: bool):
    rng = np.random.default_rng(100 + n + int(private))
    a = rng.integers(0, 2, size=n, dtype=np.uint8)
    b = rng.integers(0, 2, size=n, dtype=np.uint8)
    c = (a ^ b).astype(np.uint8)

    res = Dealerless3PC.and_shares(a, b, c, private=private, seed=42)
    assert np.array_equal(res.z_a ^ res.z_b ^ res.z_c, a & b)
    expected_bits = 3 * (n // 4) + (n % 4)
    assert res.broadcast_bits == expected_bits
    if n > 0 and n % 4 == 0:
        assert math.isclose(res.bits_per_gate, 0.75, abs_tol=1e-12)

    or_res = Dealerless3PC.or_shares(a, b, c, private=private, seed=43)
    assert np.array_equal(or_res.z_a ^ or_res.z_b ^ or_res.z_c, a | b)
    assert or_res.broadcast_bits == expected_bits

    diff_res = Dealerless3PC.diff_shares(a, b, c, private=private, seed=44)
    assert np.array_equal(diff_res.z_a ^ diff_res.z_b ^ diff_res.z_c, a & (1 ^ b))
    assert diff_res.broadcast_bits == expected_bits


@pytest.mark.parametrize("n", [1, 3, 4, 17, 259, 1024])
def test_dealerless_3pc_shake256_pairwise_keys(n: int):
    rng = np.random.default_rng(500 + n)
    a = rng.integers(0, 2, size=n, dtype=np.uint8)
    b = rng.integers(0, 2, size=n, dtype=np.uint8)
    c = (a ^ b).astype(np.uint8)
    keys1 = (b"key-ab-secret-01", b"key-ac-secret-02", b"key-bc-secret-03")
    keys2 = (b"key-ab-secret-99", b"key-ac-secret-02", b"key-bc-secret-03")

    r1 = Dealerless3PC.and_shares(a, b, c, private=True, pairwise_keys=keys1)
    r2 = Dealerless3PC.and_shares(a, b, c, private=True, pairwise_keys=keys2)
    assert np.array_equal(r1.z_a ^ r1.z_b ^ r1.z_c, a & b)
    assert np.array_equal(r2.z_a ^ r2.z_b ^ r2.z_c, a & b)
    if n >= 16:
        assert not np.array_equal(r1.z_a, r2.z_a)

    with pytest.raises(ValueError, match="pairwise_keys"):
        Dealerless3PC.and_shares(a, b, c, private=True, pairwise_keys=(b"", b"x", b"y"))


def test_dealerless_3pc_parity_validation():
    a = np.array([1, 0, 1, 0], dtype=np.uint8)
    b = np.array([0, 1, 1, 0], dtype=np.uint8)
    bad_c = np.array([0, 0, 0, 0], dtype=np.uint8)
    with pytest.raises(ValueError, match="Parity promise violated"):
        Dealerless3PC.and_shares(a, b, bad_c)


def test_odd_prime_zero_comm_f251_m61_and_output_masking():
    # Exhaustive F_251 (all 63,001 pairs) with private=True output re-randomization
    p = 251
    grid = np.arange(p, dtype=np.int64)
    aa, bb = np.meshgrid(grid, grid, indexing="ij")
    aa, bb = aa.ravel(), bb.ravel()
    cc = (-aa - bb) % p
    r251 = OddPrimeZeroCommMul.mul_mod_p(aa, bb, p, cc, private=True, seed=11)
    assert r251.broadcast_bits == 0 and r251.rounds == 0
    assert np.array_equal((r251.y_a + r251.y_b + r251.y_c) % p, (aa * bb) % p)
    # Output shares must NOT equal raw deterministic -2^{-1} a^2 mod p
    r251_raw = OddPrimeZeroCommMul.mul_mod_p(aa, bb, p, cc, private=False)
    assert not np.array_equal(r251.y_a, r251_raw.y_a)
    assert np.all(r251_raw.y_a[aa == 0] == 0)
    assert np.count_nonzero(r251.y_a[aa == 0]) > 200  # uniformly masked!

    # Mersenne M61 = 2^61 - 1 with edge cases + dot product + private output masking
    rng = np.random.default_rng(7)
    a61 = rng.integers(0, M61, size=10_000, dtype=np.uint64)
    b61 = rng.integers(0, M61, size=10_000, dtype=np.uint64)
    edges = np.array([0, 1, 2, (1 << 31) - 1, 1 << 31, M61 - 2, M61 - 1], dtype=np.uint64)
    a61[: len(edges)] = edges
    b61[: len(edges)] = edges[::-1]
    r61 = OddPrimeZeroCommMul.mul_mod_m61(a61, b61, private=True, seed=12)
    r61_raw = OddPrimeZeroCommMul.mul_mod_m61(a61, b61, private=False)
    assert r61.broadcast_bits == 0
    assert not np.array_equal(r61.y_a, r61_raw.y_a)
    assert np.all(r61.y_a < np.uint64(M61)) and np.all(r61.y_b < np.uint64(M61)) and np.all(r61.y_c < np.uint64(M61))
    ref61 = OddPrimeZeroCommMul.mul_reference_m61(a61, b61)
    for idx in list(range(len(edges))) + list(range(100, 300)):
        got = (int(r61.y_a[idx]) + int(r61.y_b[idx]) + int(r61.y_c[idx])) % M61
        exp = (int(a61[idx]) * int(b61[idx])) % M61
        assert got == exp == int(ref61[idx])

    sa, sb, sc = OddPrimeZeroCommMul.dot_product_mod_m61(a61, b61, private=True, seed=13)
    dot_ref = sum(int(x) for x in ref61) % M61
    assert (sa + sb + sc) % M61 == dot_ref

    # Arbitrary odd prime p = 65537 and giant prime > 2^64 (Mersenne M89)
    p_mid = 65537
    am = rng.integers(0, p_mid, size=500, dtype=np.int64)
    bm = rng.integers(0, p_mid, size=500, dtype=np.int64)
    rm = OddPrimeZeroCommMul.mul_mod_p(am, bm, p_mid, private=True, seed=14)
    assert np.array_equal((rm.y_a + rm.y_b + rm.y_c) % p_mid, (am * bm) % p_mid)

    p_big = (1 << 89) - 1
    abig = np.array([0, 1, p_big - 1, 1234567890123456789012345], dtype=object)
    bbig = np.array([p_big - 1, p_big - 2, p_big - 1, 9876543210987654321098765], dtype=object)
    rbig = OddPrimeZeroCommMul.mul_mod_p(abig, bbig, p_big, private=True, seed=15)
    assert rbig.y_a[0] != 0  # masked even on a = 0
    for i in range(len(abig)):
        assert (rbig.y_a[i] + rbig.y_b[i] + rbig.y_c[i]) % p_big == (abig[i] * bbig[i]) % p_big


def test_gf16_gf256_gf65536_clmul32_and_bilinear_forms_output_secrecy():
    rng = np.random.default_rng(13)

    # GF(16): exhaustive all 256 pairs
    gf16 = GF16PrivateMul()
    g4 = np.arange(16, dtype=np.uint8)
    a4, b4 = np.meshgrid(g4, g4, indexing="ij")
    a4, b4 = a4.ravel(), b4.ravel()
    r16 = gf16.mul_shares(a4, b4, private=True, seed=1)
    assert math.isclose(r16.bits_per_element, 3.0, abs_tol=1e-12)
    assert np.array_equal(r16.y_a ^ r16.y_b ^ r16.y_c, gf16.mul_reference(a4, b4))

    # GF(256): exhaustive all 65,536 byte pairs + dot product
    gf256 = GF256PrivateMul()
    g8 = np.arange(256, dtype=np.uint8)
    a8, b8 = np.meshgrid(g8, g8, indexing="ij")
    a8, b8 = a8.ravel(), b8.ravel()
    r256 = gf256.mul_shares(a8, b8, private=True, seed=2)
    assert math.isclose(r256.bits_per_element, 6.0, abs_tol=1e-12)
    assert np.array_equal(r256.y_a ^ r256.y_b ^ r256.y_c, gf256.mul_reference(a8, b8))

    da, db, dc = gf256.dot_product_shares(a8[:1024], b8[:1024], private=True, seed=3)
    assert (da ^ db ^ dc) == int(np.bitwise_xor.reduce(gf256.mul_reference(a8[:1024], b8[:1024])))

    # GF(2^16): 2,000 random pairs -> 12.0 bits/mul
    gf65536 = GF65536PrivateMul()
    a16 = rng.integers(0, 1 << 16, size=2_000, dtype=np.uint16)
    b16 = rng.integers(0, 1 << 16, size=2_000, dtype=np.uint16)
    r65536 = gf65536.mul_shares(a16, b16, private=True, seed=4)
    assert math.isclose(r65536.bits_per_element, 12.0, abs_tol=1e-12)
    assert np.array_equal(r65536.y_a ^ r65536.y_b ^ r65536.y_c, gf65536.mul_reference(a16, b16))

    # CLMUL-32: 2,000 random pairs + edge cases + explicit odd-bit output-share masking check!
    a32 = rng.integers(0, 1 << 32, size=2_000, dtype=np.uint32)
    b32 = rng.integers(0, 1 << 32, size=2_000, dtype=np.uint32)
    a32[:4] = np.array([0, 1, 0x80000000, 0xFFFFFFFF], dtype=np.uint32)
    b32[:4] = np.array([0xFFFFFFFF, 0x80000000, 1, 0xFFFFFFFF], dtype=np.uint32)
    rcl = CLMUL32PrivateMul.mul_shares(a32, b32, private=True, seed=5)
    assert math.isclose(rcl.bits_per_element, 24.0, abs_tol=1e-12)
    assert np.array_equal(rcl.y_a ^ rcl.y_b ^ rcl.y_c, CLMUL32PrivateMul.mul_reference(a32, b32))
    assert np.all((rcl.y_a >> np.uint64(63)) == 0)
    # Odd bits (mask 0x2AAAAAAAAAAAAAAA) must be uniformly masked even on all-zero inputs!
    z32 = np.zeros(256, dtype=np.uint32)
    rcl_z = CLMUL32PrivateMul.mul_shares(z32, z32, private=True, seed=99)
    odd_mask = np.uint64(0x2AAAAAAAAAAAAAAA)
    assert np.all((rcl_z.y_a ^ rcl_z.y_b ^ rcl_z.y_c) == 0)
    assert np.count_nonzero(rcl_z.y_a & odd_mask) > 250  # odd bits uniformly masked, not 0!
    assert np.count_nonzero(rcl_z.y_b & odd_mask) > 250
    assert np.count_nonzero(rcl_z.y_c & odd_mask) > 250

    # Alternating bilinear form (0 bits + private output masking!) & sparse-diagonal symmetric (w=8 -> 6.0 bits)
    upper = np.triu(rng.integers(0, 2, size=(64, 64), dtype=np.uint8), k=1)
    M_alt = (upper ^ upper.T).astype(np.uint8)
    va = rng.integers(0, 2, size=(500, 64), dtype=np.uint8)
    vb = rng.integers(0, 2, size=(500, 64), dtype=np.uint8)
    ralt = AlternatingFormZeroComm.eval_alternating_shares(M_alt, va, vb, private=True, seed=10)
    assert ralt.broadcast_bits == 0 and ralt.rounds == 0
    ref_alt = (np.sum((va.astype(np.uint64) @ M_alt.astype(np.uint64)) * vb.astype(np.uint64), axis=1) & 1).astype(np.uint8)
    assert np.array_equal(ralt.y_a ^ ralt.y_b ^ ralt.y_c, ref_alt)
    # On all-zero vectors, private=True must randomize individual output shares while preserving XOR == 0
    vz = np.zeros((256, 64), dtype=np.uint8)
    ralt_z = AlternatingFormZeroComm.eval_alternating_shares(M_alt, vz, vz, private=True, seed=77)
    assert np.all((ralt_z.y_a ^ ralt_z.y_b ^ ralt_z.y_c) == 0)
    assert 90 < int(ralt_z.y_a.sum()) < 166  # ~50% ones, not all zeros!

    M_sym = M_alt.copy()
    diag_idx = np.array([0, 7, 13, 21, 32, 44, 51, 63])
    M_sym[diag_idx, diag_idx] = 1
    rsym = AlternatingFormZeroComm.eval_symmetric_shares(M_sym, va, vb, private=True, seed=6)
    assert math.isclose(rsym.bits_per_element, 6.0, abs_tol=1e-12)
    ref_sym = (np.sum((va.astype(np.uint64) @ M_sym.astype(np.uint64)) * vb.astype(np.uint64), axis=1) & 1).astype(np.uint8)
    assert np.array_equal(rsym.y_a ^ rsym.y_b ^ rsym.y_c, ref_sym)


def test_pure_xor_iblt_exact_sizing_large_m_and_adversarial_peel():
    # Exact integer ceiling with zero IEEE-754 drift
    assert PureXorIBLT(1_000_000, expected_s=10).m_cells == 48
    assert PureXorIBLT(1_000_000, expected_s=50).m_cells == 110
    assert PureXorIBLT(1_000_000, expected_s=200).m_cells == 440
    assert PureXorIBLT(1_000_000, expected_s=500).m_cells == 1100

    # P0-1 regression: m_cells = 77,000 > 65,536 (previous uint32 overflow boundary!)
    t0 = time.perf_counter()
    iblt_big = PureXorIBLT(100_000, expected_s=35_000, seed=7)
    assert iblt_big.m_cells == 77_000
    bits = np.zeros(100_000, dtype=np.uint8)
    ids = np.array([0, 1, 17, 1024, 9999, 32768, 65535, 65536, 88888, 99999], dtype=np.int64)
    bits[ids] = 1
    k_tbl, c_tbl = iblt_big.sketch_share(bits)
    rec, complete = iblt_big.peel(k_tbl, c_tbl)
    dt = time.perf_counter() - t0
    assert complete and np.array_equal(rec, ids)
    assert dt < 0.5, f"Large-m IBLT peel took too long: {dt:.3f}s"

    # P0-1 regression: corrupted/adversarial table terminates cleanly with complete == False
    iblt_adv = PureXorIBLT(10_000, expected_s=10, seed=9)
    bad_k = np.zeros(iblt_adv.m_cells, dtype=np.uint32)
    bad_c = np.zeros(iblt_adv.m_cells, dtype=np.uint64)
    # Plant a valid key+checksum into ONLY ONE cell instead of all 4 -> peeling XORs it into the other 3!
    fake_key = 42
    fake_chk = iblt_adv._checksum_scalar(fake_key)
    b0, b1, b2, b3 = iblt_adv._buckets_scalar(fake_key)
    bad_k[b0] = np.uint32(fake_key)
    bad_c[b0] = np.uint64(fake_chk)
    _, complete_adv = iblt_adv.peel(bad_k, bad_c)
    assert complete_adv is False


def test_pure_xor_iblt_and_sparse_intersection():
    rng = np.random.default_rng(21)
    N = 100_000

    # Empty intersection edge case
    a0 = np.zeros(N, dtype=np.uint8)
    b0 = np.zeros(N, dtype=np.uint8)
    a0[:1000] = 1
    b0[1000:2000] = 1
    res0 = ParityDBSparseIntersection.query(a0, b0, a0 ^ b0, expected_s=10, private=True, seed=1)
    assert res0.complete_peel and res0.recovered_ids.size == 0

    # Exact F_2 linearity check + record ID 0 + s in {1, 10, 50, 200}
    for s in (1, 10, 50, 200):
        a = np.zeros(N, dtype=np.uint8)
        b = np.zeros(N, dtype=np.uint8)
        pool = rng.choice(np.arange(1, N, dtype=np.int64), size=2000 + (s - 1), replace=False)
        inter = np.concatenate([np.array([0], dtype=np.int64), pool[: s - 1]])
        a[inter] = 1
        a[pool[s - 1 : s - 1 + 1000]] = 1
        b[inter] = 1
        b[pool[s - 1 + 1000 :]] = 1
        c = (a ^ b).astype(np.uint8)

        mpc = Dealerless3PC.and_shares(a, b, c, private=True, seed=100 + s)
        iblt = PureXorIBLT(universe_size=N, expected_s=s, seed=200 + s)
        comb_k, comb_c = PureXorIBLT.combine(
            [iblt.sketch_share(mpc.z_a), iblt.sketch_share(mpc.z_b), iblt.sketch_share(mpc.z_c)]
        )
        dir_k, dir_c = iblt.sketch_share((a & b).astype(np.uint8))
        assert np.array_equal(comb_k, dir_k) and np.array_equal(comb_c, dir_c)

        sp = ParityDBSparseIntersection.query(a, b, c, expected_s=s, private=True, seed=300 + s)
        assert sp.complete_peel
        assert np.array_equal(sp.recovered_ids, np.sort(inter))
        assert sp.inter_shard_bits == (3 * N) // 4


def test_dyadic_parity_cardinality_linearity_and_accuracy():
    rng = np.random.default_rng(31)
    N = 200_000

    a0 = np.zeros(N, dtype=np.uint8)
    b0 = np.zeros(N, dtype=np.uint8)
    a0[:5000] = 1
    b0[5000:10000] = 1
    r0 = DyadicParityCardinality.query(a0, b0, a0 ^ b0, private=True, seed=1)
    assert r0.estimate == 0.0 and r0.client_bytes_per_shard == 960

    for w in (50, 500, 5_000, 50_000):
        a = np.zeros(N, dtype=np.uint8)
        b = np.zeros(N, dtype=np.uint8)
        extra = 20_000
        pool = rng.choice(N, size=w + 2 * extra, replace=False)
        a[pool[: w + extra]] = 1
        b[pool[:w]] = 1
        b[pool[w + extra :]] = 1
        c = (a ^ b).astype(np.uint8)

        mpc = Dealerless3PC.and_shares(a, b, c, private=True, seed=10 + w)
        sk = DyadicParityCardinality(seed=20 + w)
        comb = DyadicParityCardinality.combine(
            [sk.sketch_share(mpc.z_a), sk.sketch_share(mpc.z_b), sk.sketch_share(mpc.z_c)]
        )
        direct = sk.sketch_share((a & b).astype(np.uint8))
        assert np.array_equal(comb, direct)

        res = DyadicParityCardinality.query(a, b, c, private=True, seed=30 + w)
        assert res.client_bytes_per_shard == 960
        assert res.client_bytes_total == 2880
        rel_err = abs(res.estimate - w) / float(w)
        assert rel_err < 0.20, f"W={w}, est={res.estimate:.1f}, rel_err={rel_err:.3f}"


def test_public_exports_and_version():
    assert qdb.__version__ == "0.1.0"
    for name in (
        "Dealerless3PC",
        "OddPrimeZeroCommMul",
        "GF16PrivateMul",
        "GF256PrivateMul",
        "GF65536PrivateMul",
        "CLMUL32PrivateMul",
        "AlternatingFormZeroComm",
        "PureXorIBLT",
        "ParityDBSparseIntersection",
        "DyadicParityCardinality",
    ):
        assert hasattr(qdb, name)
