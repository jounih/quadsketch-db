"""Bit-sliced dealerless 0.75-bit/AND three-party computation over parity-coupled inputs.

Given three parties A, B, C holding binary vectors (a, b, c) satisfying the RAID-5 /
XOR-parity promise ``a ^ b ^ c == 0``, this module computes additive XOR shares
``z_a ^ z_b ^ z_c == a & b`` in **1 simultaneous public broadcast round** at an exact
rate of **0.75 broadcast bits per AND gate** (3 public bits per 4 AND gates).

In ``private=True`` mode, the three public bits and output re-randomization pads are
masked using only three pairwise symmetric keys ``(k_AB, k_AC, k_BC)`` — requiring
**zero trusted dealer** and **zero offline Beaver triples** — achieving information-
theoretic zero leakage under one-time pads and computational semi-honest simulation
security when expanded via SHAKE-256 (``pairwise_keys=(k_ab, k_ac, k_bc)``).
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import time
from typing import Dict, Optional, Tuple

import numpy as np

_MASK64 = (1 << 64) - 1
_ALL1_U64 = np.uint64(_MASK64)


@dataclass
class ThreePartyAndResult:
    """Result container for 3-party bitwise AND share generation."""

    mode: str
    n_gates: int
    rounds: int
    broadcast_bits: int
    bits_per_gate: float
    z_a: np.ndarray
    z_b: np.ndarray
    z_c: np.ndarray
    elapsed_sec: float
    core_elapsed_sec: float


def _entropy_from_counts(counts: np.ndarray) -> float:
    arr = np.asarray(counts, dtype=np.float64).ravel()
    tot = float(arr.sum())
    if tot <= 0.0:
        return 0.0
    p = arr[arr > 0.0] / tot
    return float(-np.sum(p * np.log2(p)))


def _mutual_info_2d(joint: np.ndarray) -> float:
    arr = np.asarray(joint, dtype=np.float64)
    val = (
        _entropy_from_counts(arr.sum(axis=1))
        + _entropy_from_counts(arr.sum(axis=0))
        - _entropy_from_counts(arr)
    )
    return 0.0 if abs(val) < 1e-13 else float(val)


def _cond_mutual_info_3d(counts_xyz: np.ndarray) -> float:
    arr = np.asarray(counts_xyz, dtype=np.float64)
    tot = float(arr.sum())
    total_mi = 0.0
    for z in range(arr.shape[2]):
        sl = arr[:, :, z]
        pz = float(sl.sum()) / tot
        if pz > 0.0:
            total_mi += pz * _mutual_info_2d(sl)
    return 0.0 if abs(total_mi) < 1e-13 else float(total_mi)


def _expand_shake256_u64(key: bytes, domain: bytes, n_u64: int) -> np.ndarray:
    if n_u64 == 0:
        return np.empty(0, dtype=np.uint64)
    raw = hashlib.shake_256(domain + key).digest(8 * n_u64)
    return np.frombuffer(raw, dtype="<u8").astype(np.uint64, copy=False)


def _expand_shake256_bits(key: bytes, domain: bytes, n_bits: int) -> np.ndarray:
    if n_bits == 0:
        return np.empty(0, dtype=np.uint8)
    raw = hashlib.shake_256(domain + key).digest(n_bits)
    return (np.frombuffer(raw, dtype=np.uint8) & np.uint8(1)).copy()


class Dealerless3PC:
    """Bit-sliced uint64 1-round 0.75-bit/AND 3PC engine for parity-coupled shards."""

    @staticmethod
    def _pack_lanes_u64(
        bits_4col: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
        n_blocks = int(bits_4col.shape[0])
        pad = (-n_blocks) % 64
        if pad:
            padded = np.vstack([bits_4col, np.zeros((pad, 4), dtype=np.uint8)])
        else:
            padded = bits_4col
        lanes = []
        for col in range(4):
            packed_bytes = np.packbits(padded[:, col], bitorder="little")
            lanes.append(packed_bytes.view(np.uint64))
        return lanes[0], lanes[1], lanes[2], lanes[3], n_blocks

    @staticmethod
    def _unpack_lanes_u64(
        u: np.ndarray, v: np.ndarray, s: np.ndarray, t: np.ndarray, n_blocks: int
    ) -> np.ndarray:
        out = np.empty((n_blocks, 4), dtype=np.uint8)
        for col, arr in enumerate((u, v, s, t)):
            unpacked = np.unpackbits(arr.view(np.uint8), bitorder="little")
            out[:, col] = unpacked[:n_blocks]
        return out.ravel()

    @classmethod
    def and_shares(
        cls,
        a: np.ndarray,
        b: np.ndarray,
        c: Optional[np.ndarray] = None,
        *,
        private: bool = True,
        seed: int = 0,
        pairwise_keys: Optional[Tuple[bytes, bytes, bytes]] = None,
        validate_parity: bool = True,
    ) -> ThreePartyAndResult:
        """Compute additive XOR shares ``(z_a, z_b, z_c)`` with ``z_a ^ z_b ^ z_c == a & b``.

        Parameters
        ----------
        a, b:
            1D binary arrays (values in ``{0, 1}``) of identical length ``N``.
        c:
            Optional parity array ``c = a ^ b``. Computed automatically if omitted.
        private:
            If ``True`` (default), executes the dealerless pairwise-key masked quadratic
            (4, 3) 3PC protocol with zero leakage to Eavesdropper, A, B, and C.
            If ``False``, executes the unmasked 1-round (4, 3) quadratic broadcast codec.
        seed:
            Benchmark/simulation PRNG seed used when ``private=True`` and
            ``pairwise_keys is None``.
        pairwise_keys:
            Optional 3-tuple ``(k_ab, k_ac, k_bc)`` of non-empty pairwise secret keys
            (``bytes``) expanded cryptographically via ``hashlib.shake_256`` (recommended
            for production deployments instead of simulation ``seed``).
        validate_parity:
            If ``True`` (default), verifies ``a, b, c in {0, 1}`` and ``(a ^ b ^ c) == 0``.
        """
        a_arr = np.asarray(a, dtype=np.uint8).ravel()
        b_arr = np.asarray(b, dtype=np.uint8).ravel()
        if a_arr.size != b_arr.size:
            raise ValueError(f"Input length mismatch: len(a)={a_arr.size}, len(b)={b_arr.size}")
        c_arr = (a_arr ^ b_arr).astype(np.uint8) if c is None else np.asarray(c, dtype=np.uint8).ravel()
        if c_arr.size != a_arr.size:
            raise ValueError(f"Parity length mismatch: len(c)={c_arr.size}, expected {a_arr.size}")
        if validate_parity and a_arr.size > 0:
            if np.any((a_arr > 1) | (b_arr > 1) | (c_arr > 1)):
                raise ValueError("Inputs a, b, c must be binary (0 or 1).")
            if np.any((a_arr ^ b_arr ^ c_arr) != 0):
                raise ValueError("Parity promise violated: expected (a ^ b ^ c) == 0 everywhere.")

        if pairwise_keys is not None:
            if (
                not isinstance(pairwise_keys, tuple)
                or len(pairwise_keys) != 3
                or not all(isinstance(k, (bytes, bytearray)) and len(k) > 0 for k in pairwise_keys)
            ):
                raise ValueError("pairwise_keys must be a 3-tuple (k_ab, k_ac, k_bc) of non-empty bytes.")
            k_ab_bytes, k_ac_bytes, k_bc_bytes = (bytes(k) for k in pairwise_keys)
        else:
            k_ab_bytes = k_ac_bytes = k_bc_bytes = b""

        n = int(a_arr.size)
        if n == 0:
            empty = np.empty(0, dtype=np.uint8)
            return ThreePartyAndResult(
                mode="dealerless_private_4_3" if private else "plain_4_3",
                n_gates=0,
                rounds=1,
                broadcast_bits=0,
                bits_per_gate=0.0,
                z_a=empty,
                z_b=empty.copy(),
                z_c=empty.copy(),
                elapsed_sec=0.0,
                core_elapsed_sec=0.0,
            )

        n_blocks = n // 4
        rem = n - 4 * n_blocks
        n_words = (n_blocks + 63) // 64

        rng = np.random.default_rng(seed) if (private and pairwise_keys is None) else None
        if private and n_blocks > 0:
            if pairwise_keys is not None:
                ab_stream = _expand_shake256_u64(k_ab_bytes, b"qdb-3pc-v1-ab:", 6 * n_words)
                ac_stream = _expand_shake256_u64(k_ac_bytes, b"qdb-3pc-v1-ac:", 6 * n_words)
                bc_stream = _expand_shake256_u64(k_bc_bytes, b"qdb-3pc-v1-bc:", 6 * n_words)
                k_ab_aB = ab_stream[0:n_words]
                k_ab_bA = ab_stream[n_words : 2 * n_words]
                w_ab = ab_stream[2 * n_words :].reshape(4, n_words)
                k_ac_aC = ac_stream[0:n_words]
                k_ac_cA = ac_stream[n_words : 2 * n_words]
                w_ac = ac_stream[2 * n_words :].reshape(4, n_words)
                k_bc_bC = bc_stream[0:n_words]
                k_bc_cB = bc_stream[n_words : 2 * n_words]
                w_bc = bc_stream[2 * n_words :].reshape(4, n_words)
            else:
                assert rng is not None
                k_ab_aB = rng.integers(0, 1 << 64, size=n_words, dtype=np.uint64)
                k_ab_bA = rng.integers(0, 1 << 64, size=n_words, dtype=np.uint64)
                k_ac_aC = rng.integers(0, 1 << 64, size=n_words, dtype=np.uint64)
                k_ac_cA = rng.integers(0, 1 << 64, size=n_words, dtype=np.uint64)
                k_bc_bC = rng.integers(0, 1 << 64, size=n_words, dtype=np.uint64)
                k_bc_cB = rng.integers(0, 1 << 64, size=n_words, dtype=np.uint64)
                w_ab = rng.integers(0, 1 << 64, size=(4, n_words), dtype=np.uint64)
                w_ac = rng.integers(0, 1 << 64, size=(4, n_words), dtype=np.uint64)
                w_bc = rng.integers(0, 1 << 64, size=(4, n_words), dtype=np.uint64)

        t0 = time.perf_counter()
        if n_blocks > 0:
            uA, vA, sA, tA, nb = cls._pack_lanes_u64(a_arr[: 4 * n_blocks].reshape(n_blocks, 4))
            uB, vB, sB, tB, _ = cls._pack_lanes_u64(b_arr[: 4 * n_blocks].reshape(n_blocks, 4))
            uC, vC, sC, tC, _ = cls._pack_lanes_u64(c_arr[: 4 * n_blocks].reshape(n_blocks, 4))

            t_core0 = time.perf_counter()
            mA = (uA & vA) ^ sA
            mB = (uB & vB) ^ tB
            mC = (uC & vC) ^ sC ^ tC ^ uC ^ vC

            if not private:
                alpha2 = mA
                alpha3 = mA ^ mB ^ mC
                beta3 = mB

                tA_p = tA ^ alpha3
                sA_p = sA ^ alpha2
                za0 = tA_p & uA
                za1 = tA_p & vA
                za2 = tA_p & sA_p
                za3 = (tA & beta3) ^ (alpha3 & beta3)

                not_sB = sB ^ _ALL1_U64
                zb0 = not_sB & uB
                zb1 = not_sB & vB
                zb2 = sB & alpha2
                zb3 = (sB & (tB ^ beta3)) ^ (tB & alpha3)

                tC_p = tC ^ alpha3 ^ beta3
                zc0 = tC_p & uC
                zc1 = tC_p & vC
                zc2 = np.zeros_like(uC)
                zc3 = np.zeros_like(uC)
            else:
                rA = k_ab_aB ^ k_ac_aC
                rB = k_ab_bA ^ k_bc_bC
                rC = k_ac_cA ^ k_bc_cB

                # Public 1-round simultaneous broadcast bits (uniform, 0 leakage)
                MA = mA ^ rA
                MB = mB ^ rB
                MC = mC ^ rC

                # Dealerless local shares of quadratic mask products q2, q3
                q2A = (k_ab_bA ^ k_ac_cA) & rA
                q2B = (k_bc_bC ^ k_bc_cB) & k_ab_aB
                q2C = (k_bc_bC ^ k_bc_cB) & k_ac_aC
                q3A = (k_ac_aC ^ k_ac_cA) & k_ab_bA
                q3B = (k_ab_aB ^ k_bc_cB) & rB
                q3C = (k_ac_aC ^ k_ac_cA) & k_bc_bC

                # Party A local decoding + zero-sum output mask (w_ab ^ w_ac)
                gA = tA ^ mA ^ MB ^ MC ^ k_ab_bA ^ k_ac_cA ^ k_ab_aB
                za0 = (gA & uA) ^ w_ab[0] ^ w_ac[0]
                za1 = (gA & vA) ^ w_ab[1] ^ w_ac[1]
                za2 = (
                    (tA & sA)
                    ^ (tA & mA)
                    ^ (mA & sA)
                    ^ mA
                    ^ ((MB ^ MC ^ k_ab_bA ^ k_ac_cA) & sA)
                    ^ ((MB ^ MC) & (MA ^ rA))
                    ^ ((k_ab_bA ^ k_ac_cA) & MA)
                    ^ (k_ac_aC & sA)
                    ^ q2A
                    ^ w_ab[2]
                    ^ w_ac[2]
                )
                za3 = (
                    (tA & (MB ^ k_ab_bA))
                    ^ ((k_ac_aC ^ k_ac_cA) & MB)
                    ^ ((k_ac_aC ^ k_ac_cA) & tA)
                    ^ q3A
                    ^ w_ab[3]
                    ^ w_ac[3]
                )

                # Party B local decoding + zero-sum output mask (w_ab ^ w_bc)
                gB = k_bc_bC ^ k_bc_cB ^ k_ab_aB
                not_sB = sB ^ _ALL1_U64
                zb0 = ((not_sB ^ gB) & uB) ^ w_ab[0] ^ w_bc[0]
                zb1 = ((not_sB ^ gB) & vB) ^ w_ab[1] ^ w_bc[1]
                zb2 = (
                    ((k_bc_bC ^ k_bc_cB) & sB)
                    ^ ((k_bc_bC ^ k_bc_cB) & MA)
                    ^ (sB & (MA ^ k_ab_aB))
                    ^ q2B
                    ^ w_ab[2]
                    ^ w_bc[2]
                )
                zb3 = (
                    (k_bc_bC & tB)
                    ^ mB
                    ^ ((MA ^ MC) & (MB ^ rB))
                    ^ ((k_ab_aB ^ k_bc_cB) & MB)
                    ^ (sB & tB)
                    ^ (sB & mB)
                    ^ (tB & mB)
                    ^ (tB & (MA ^ MC ^ k_ab_aB ^ k_bc_cB))
                    ^ q3B
                    ^ w_ab[3]
                    ^ w_bc[3]
                )

                # Party C local decoding + zero-sum output mask (w_ac ^ w_bc)
                gC = tC ^ mC ^ MA ^ k_ac_aC ^ k_bc_bC ^ k_bc_cB
                zc0 = (gC & uC) ^ w_ac[0] ^ w_bc[0]
                zc1 = (gC & vC) ^ w_ac[1] ^ w_bc[1]
                zc2 = (((k_bc_bC ^ k_bc_cB ^ k_ac_aC) & sC) ^ q2C) ^ w_ac[2] ^ w_bc[2]
                zc3 = (((k_bc_bC ^ k_ac_aC ^ k_ac_cA) & tC) ^ q3C) ^ w_ac[3] ^ w_bc[3]

            core_dt = time.perf_counter() - t_core0
            z_a_main = cls._unpack_lanes_u64(za0, za1, za2, za3, nb)
            z_b_main = cls._unpack_lanes_u64(zb0, zb1, zb2, zb3, nb)
            z_c_main = cls._unpack_lanes_u64(zc0, zc1, zc2, zc3, nb)
        else:
            core_dt = 0.0
            z_a_main = np.empty(0, dtype=np.uint8)
            z_b_main = np.empty(0, dtype=np.uint8)
            z_c_main = np.empty(0, dtype=np.uint8)

        if rem > 0:
            a_t = a_arr[4 * n_blocks :]
            b_t = b_arr[4 * n_blocks :]
            c_t = c_arr[4 * n_blocks :]
            if private:
                if pairwise_keys is not None:
                    ab_t = _expand_shake256_bits(k_ab_bytes, b"qdb-3pc-v1-tail-ab:", 2 * rem)
                    ac_t = _expand_shake256_bits(k_ac_bytes, b"qdb-3pc-v1-tail-ac:", 2 * rem)
                    bc_t = _expand_shake256_bits(k_bc_bytes, b"qdb-3pc-v1-tail-bc:", rem)
                    kb, wab = ab_t[:rem], ab_t[rem:]
                    kc, wac = ac_t[:rem], ac_t[rem:]
                    wbc = bc_t
                else:
                    assert rng is not None
                    kb = rng.integers(0, 2, size=rem, dtype=np.uint8)
                    kc = rng.integers(0, 2, size=rem, dtype=np.uint8)
                    wab = rng.integers(0, 2, size=rem, dtype=np.uint8)
                    wac = rng.integers(0, 2, size=rem, dtype=np.uint8)
                    wbc = rng.integers(0, 2, size=rem, dtype=np.uint8)
                mt = a_t ^ kb ^ kc
                za_t = ((kb & kc) ^ wab ^ wac).astype(np.uint8)
                zb_t = (((mt ^ kb) & b_t) ^ wab ^ wbc).astype(np.uint8)
                zc_t = ((kc & (c_t ^ mt ^ np.uint8(1))) ^ wac ^ wbc).astype(np.uint8)
            else:
                za_t = np.zeros(rem, dtype=np.uint8)
                zb_t = (a_t & b_t).astype(np.uint8)
                zc_t = np.zeros(rem, dtype=np.uint8)
            z_a = np.concatenate([z_a_main, za_t])
            z_b = np.concatenate([z_b_main, zb_t])
            z_c = np.concatenate([z_c_main, zc_t])
        else:
            z_a, z_b, z_c = z_a_main, z_b_main, z_c_main

        dt = time.perf_counter() - t0
        bits_sent = 3 * n_blocks + rem
        return ThreePartyAndResult(
            mode="dealerless_private_4_3" if private else "plain_4_3",
            n_gates=n,
            rounds=1,
            broadcast_bits=bits_sent,
            bits_per_gate=bits_sent / float(n),
            z_a=z_a,
            z_b=z_b,
            z_c=z_c,
            elapsed_sec=dt,
            core_elapsed_sec=core_dt,
        )

    @classmethod
    def or_shares(
        cls,
        a: np.ndarray,
        b: np.ndarray,
        c: Optional[np.ndarray] = None,
        *,
        private: bool = True,
        seed: int = 0,
        pairwise_keys: Optional[Tuple[bytes, bytes, bytes]] = None,
        validate_parity: bool = True,
    ) -> ThreePartyAndResult:
        """Compute additive XOR shares of ``a | b = (a & b) ^ c`` with zero extra bits."""
        a_arr = np.asarray(a, dtype=np.uint8).ravel()
        b_arr = np.asarray(b, dtype=np.uint8).ravel()
        c_arr = (a_arr ^ b_arr).astype(np.uint8) if c is None else np.asarray(c, dtype=np.uint8).ravel()
        res = cls.and_shares(
            a_arr, b_arr, c_arr, private=private, seed=seed, pairwise_keys=pairwise_keys, validate_parity=validate_parity
        )
        res.z_c = (res.z_c ^ c_arr).astype(np.uint8)
        return res

    @classmethod
    def diff_shares(
        cls,
        a: np.ndarray,
        b: np.ndarray,
        c: Optional[np.ndarray] = None,
        *,
        private: bool = True,
        seed: int = 0,
        pairwise_keys: Optional[Tuple[bytes, bytes, bytes]] = None,
        validate_parity: bool = True,
    ) -> ThreePartyAndResult:
        """Compute additive XOR shares of set difference ``a & (~b) = a ^ (a & b)``."""
        a_arr = np.asarray(a, dtype=np.uint8).ravel()
        b_arr = np.asarray(b, dtype=np.uint8).ravel()
        c_arr = (a_arr ^ b_arr).astype(np.uint8) if c is None else np.asarray(c, dtype=np.uint8).ravel()
        res = cls.and_shares(
            a_arr, b_arr, c_arr, private=private, seed=seed, pairwise_keys=pairwise_keys, validate_parity=validate_parity
        )
        res.z_a = (res.z_a ^ a_arr).astype(np.uint8)
        return res

    @staticmethod
    def verify_all_16384_states() -> Dict[str, float]:
        """Exhaustively verify correctness and exact 0.0-bit leakage over all 16,384 states."""
        ab_m = np.zeros((256, 8), dtype=np.int64)
        and_m = np.zeros((16, 8), dtype=np.int64)
        b_m_aKa = np.zeros((16, 8, 256), dtype=np.int64)
        a_m_bKb = np.zeros((16, 8, 256), dtype=np.int64)
        a_m_cKc = np.zeros((16, 8, 256), dtype=np.int64)
        verified = 0

        for mask in range(64):
            aB = (mask >> 0) & 1
            aC = (mask >> 1) & 1
            bA = (mask >> 2) & 1
            bC = (mask >> 3) & 1
            cA = (mask >> 4) & 1
            cB = (mask >> 5) & 1
            rA, rB, rC = aB ^ aC, bA ^ bC, cA ^ cB
            kA = aB | (aC << 1) | (bA << 2) | (cA << 3)
            kB = bA | (bC << 1) | (aB << 2) | (cB << 3)
            kC = cA | (cB << 1) | (aC << 2) | (bC << 3)

            q2A = (bA ^ cA) & rA
            q2B = (bC ^ cB) & aB
            q2C = (bC ^ cB) & aC
            q3A = (aC ^ cA) & bA
            q3B = (aB ^ cB) & rB
            q3C = (aC ^ cA) & bC

            for a in range(16):
                uA, vA, sA, tA = (a >> 0) & 1, (a >> 1) & 1, (a >> 2) & 1, (a >> 3) & 1
                mA = (uA & vA) ^ sA
                MA = mA ^ rA
                for b in range(16):
                    c = a ^ b
                    uB, vB, sB, tB = (b >> 0) & 1, (b >> 1) & 1, (b >> 2) & 1, (b >> 3) & 1
                    uC, vC, sC, tC = (c >> 0) & 1, (c >> 1) & 1, (c >> 2) & 1, (c >> 3) & 1
                    mB = (uB & vB) ^ tB
                    mC = (uC & vC) ^ sC ^ tC ^ uC ^ vC
                    MB = mB ^ rB
                    MC = mC ^ rC
                    M = MA | (MB << 1) | (MC << 2)

                    zA0 = (tA ^ mA ^ MB ^ MC ^ bA ^ cA ^ aB) & uA
                    zA1 = (tA ^ mA ^ MB ^ MC ^ bA ^ cA ^ aB) & vA
                    zA2 = (
                        (tA & sA)
                        ^ (tA & mA)
                        ^ (mA & sA)
                        ^ mA
                        ^ ((MB ^ MC ^ bA ^ cA) & sA)
                        ^ ((MB ^ MC) & (MA ^ rA))
                        ^ ((bA ^ cA) & MA)
                        ^ (aC & sA)
                        ^ q2A
                    )
                    zA3 = (tA & (MB ^ bA)) ^ ((aC ^ cA) & MB) ^ ((aC ^ cA) & tA) ^ q3A
                    zA = zA0 | (zA1 << 1) | (zA2 << 2) | (zA3 << 3)

                    zB0 = ((1 ^ sB) & uB) ^ ((bC ^ cB ^ aB) & uB)
                    zB1 = ((1 ^ sB) & vB) ^ ((bC ^ cB ^ aB) & vB)
                    zB2 = ((bC ^ cB) & sB) ^ ((bC ^ cB) & MA) ^ (sB & (MA ^ aB)) ^ q2B
                    zB3 = (
                        (bC & tB)
                        ^ mB
                        ^ ((MA ^ MC) & (MB ^ rB))
                        ^ ((aB ^ cB) & MB)
                        ^ (sB & tB)
                        ^ (sB & mB)
                        ^ (tB & mB)
                        ^ (tB & (MA ^ MC ^ aB ^ cB))
                        ^ q3B
                    )
                    zB = zB0 | (zB1 << 1) | (zB2 << 2) | (zB3 << 3)

                    zC0 = ((tC ^ mC ^ MA ^ aC) & uC) ^ ((bC ^ cB) & uC)
                    zC1 = ((tC ^ mC ^ MA ^ aC) & vC) ^ ((bC ^ cB) & vC)
                    zC2 = ((bC ^ cB) & sC) ^ (aC & sC) ^ q2C
                    zC3 = (bC & tC) ^ ((aC ^ cA) & tC) ^ q3C
                    zC = zC0 | (zC1 << 1) | (zC2 << 2) | (zC3 << 3)

                    if (zA ^ zB ^ zC) != (a & b):
                        raise AssertionError(f"Mismatch at a={a}, b={b}, mask={mask}")
                    verified += 1
                    ab_m[a * 16 + b, M] += 1
                    and_m[a & b, M] += 1
                    b_m_aKa[b, M, a * 16 + kA] += 1
                    a_m_bKb[a, M, b * 16 + kB] += 1
                    a_m_cKc[a, M, c * 16 + kC] += 1

        mi_eav = _mutual_info_2d(ab_m)
        mi_and = _mutual_info_2d(and_m)
        mi_a = _cond_mutual_info_3d(b_m_aKa)
        mi_b = _cond_mutual_info_3d(a_m_bKb)
        mi_c = _cond_mutual_info_3d(a_m_cKc)
        if not (mi_eav == 0.0 and mi_and == 0.0 and mi_a == 0.0 and mi_b == 0.0 and mi_c == 0.0):
            raise AssertionError("Non-zero leakage detected!")
        return {
            "verified_states": float(verified),
            "I_ab_M": mi_eav,
            "I_and_M": mi_and,
            "I_b_M_given_aKa": mi_a,
            "I_a_M_given_bKb": mi_b,
            "I_a_M_given_cKc": mi_c,
        }
