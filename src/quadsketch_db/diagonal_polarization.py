"""Diagonal Polarization arithmetic over parity-coupled 3-party storage.

Implements exact multi-party multiplication and bilinear form evaluation under
parity-coupled storage, with full output-share secrecy via zero-broadcast-bit
local zero-sum pairwise output re-randomization pads:

- ``OddPrimeZeroCommMul``: Exact **0-bit** multiplication and dot-product modulo any
  odd prime ``p`` when ``a + b + c == 0 (mod p)``, including overflow-free vectorized
  arithmetic modulo the Mersenne prime ``M61 = 2^61 - 1``.
- ``GF16PrivateMul``: Exact **3-bit** dealerless zero-leakage ``GF(16)`` multiplication.
- ``GF256PrivateMul``: Exact **6-bit** dealerless zero-leakage ``GF(256)`` (AES /
  Reed-Solomon) byte multiplication and dot-product.
- ``GF65536PrivateMul``: Exact **12-bit** dealerless zero-leakage ``GF(2^16)`` multiply.
- ``CLMUL32PrivateMul``: Exact **24-bit** dealerless zero-leakage 32-bit carry-less
  polynomial multiplication in ``F_2[x]`` (63 output bits -> ``0.381`` bits/output-bit,
  with all 63 output bits uniformly masked via local zero-sum pads).
- ``AlternatingFormZeroComm``: Exact **0-bit** evaluation of alternating bilinear forms
  over ``F_2^d`` (plus sparse-diagonal symmetric forms at ``0.75 * wt(diag(M))`` bits).
"""

from __future__ import annotations

from dataclasses import dataclass
import random
import time
from typing import Optional, Tuple

import numpy as np

from .three_party_and import Dealerless3PC

M61 = (1 << 61) - 1
_M61_U64 = np.uint64(M61)
_INV2_M61_U64 = np.uint64(1 << 60)  # 2 * 2^60 = 2^61 == 1 (mod 2^61 - 1)
_U64_MAX = np.uint64(0xFFFFFFFFFFFFFFFF)
_MASK63_U64 = np.uint64((1 << 63) - 1)


@dataclass
class AlgebraMulResult:
    """Result container for 3-party algebraic multiplication / bilinear forms."""

    algebra: str
    n_elements: int
    rounds: int
    broadcast_bits: int
    bits_per_element: float
    y_a: np.ndarray
    y_b: np.ndarray
    y_c: np.ndarray
    elapsed_sec: float


# ---------------------------------------------------------------------------
# Odd-Characteristic 0-Bit Multiplication (Overflow-Free M61 + General Odd p)
# ---------------------------------------------------------------------------

def _add_mod_m61(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    s = x + y
    return np.where(s >= _M61_U64, s - _M61_U64, s)


def _sub_mod_m61(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.where(x >= y, x - y, (x + _M61_U64) - y)


def _mul_mod_m61_raw(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Exact overflow-free vectorized multiplication modulo 2^61 - 1 in uint64."""
    x_u = np.asarray(x, dtype=np.uint64)
    y_u = np.asarray(y, dtype=np.uint64)
    mask31 = np.uint64((1 << 31) - 1)
    mask30 = np.uint64((1 << 30) - 1)

    x0 = x_u & mask31
    x1 = x_u >> np.uint64(31)
    y0 = y_u & mask31
    y1 = y_u >> np.uint64(31)

    lo = x0 * y0
    hi = (x1 * y1) << np.uint64(1)
    mid = x1 * y0 + x0 * y1
    mid_lo = (mid & mask30) << np.uint64(31)
    mid_hi = mid >> np.uint64(30)

    s = lo + hi + mid_lo + mid_hi
    s = (s & _M61_U64) + (s >> np.uint64(61))
    s = (s & _M61_U64) + (s >> np.uint64(61))
    return np.where(s >= _M61_U64, s - _M61_U64, s)


class OddPrimeZeroCommMul:
    """Exact 0-communication multiplication modulo odd prime ``p`` under ``a + b + c == 0 (mod p)``."""

    M61 = M61

    @staticmethod
    def mul_mod_m61(
        a: np.ndarray,
        b: np.ndarray,
        c: Optional[np.ndarray] = None,
        *,
        private: bool = True,
        seed: int = 0,
        validate_parity: bool = True,
    ) -> AlgebraMulResult:
        """Overflow-free 0-bit additive shares of ``(a * b) mod (2^61 - 1)``.

        When ``private=True`` (default), adds local zero-sum pairwise output re-randomization
        pads ``(r_ab - r_ac, r_bc - r_ab, r_ac - r_bc) mod M61`` (0 broadcast bits) so
        individual output shares never expose raw ``-2^{-1} a^2 mod M61`` to a client.
        """
        a61 = np.asarray(a, dtype=np.uint64).ravel()
        b61 = np.asarray(b, dtype=np.uint64).ravel()
        if a61.size != b61.size:
            raise ValueError("a and b must have identical length.")
        if np.any(a61 >= _M61_U64) or np.any(b61 >= _M61_U64):
            raise ValueError("Inputs must lie in [0, 2^61 - 2].")
        if c is None:
            ab = _add_mod_m61(a61, b61)
            c61 = np.where(ab == 0, np.uint64(0), _M61_U64 - ab)
        else:
            c61 = np.asarray(c, dtype=np.uint64).ravel()
            if c61.size != a61.size or np.any(c61 >= _M61_U64):
                raise ValueError("Invalid parity shard c for M61.")
            if validate_parity and a61.size > 0:
                s = _add_mod_m61(_add_mod_m61(a61, b61), c61)
                if np.any(s != 0):
                    raise ValueError("Additive parity violated: expected (a + b + c) == 0 (mod 2^61 - 1).")

        n = int(a61.size)
        if private and n > 0:
            rng = np.random.default_rng(seed)
            r_ab = rng.integers(0, M61, size=n, dtype=np.uint64)
            r_ac = rng.integers(0, M61, size=n, dtype=np.uint64)
            r_bc = rng.integers(0, M61, size=n, dtype=np.uint64)

        t0 = time.perf_counter()
        ha = _mul_mod_m61_raw(_INV2_M61_U64, _mul_mod_m61_raw(a61, a61))
        hb = _mul_mod_m61_raw(_INV2_M61_U64, _mul_mod_m61_raw(b61, b61))
        hc = _mul_mod_m61_raw(_INV2_M61_U64, _mul_mod_m61_raw(c61, c61))
        y_a = np.where(ha == 0, np.uint64(0), _M61_U64 - ha)
        y_b = np.where(hb == 0, np.uint64(0), _M61_U64 - hb)
        y_c = hc
        if private and n > 0:
            y_a = _sub_mod_m61(_add_mod_m61(y_a, r_ab), r_ac)
            y_b = _sub_mod_m61(_add_mod_m61(y_b, r_bc), r_ab)
            y_c = _sub_mod_m61(_add_mod_m61(y_c, r_ac), r_bc)
        dt = time.perf_counter() - t0
        return AlgebraMulResult(
            algebra="F_(2^61-1)",
            n_elements=n,
            rounds=0,
            broadcast_bits=0,
            bits_per_element=0.0,
            y_a=y_a,
            y_b=y_b,
            y_c=y_c,
            elapsed_sec=dt,
        )

    @classmethod
    def dot_product_mod_m61(
        cls,
        a: np.ndarray,
        b: np.ndarray,
        c: Optional[np.ndarray] = None,
        *,
        private: bool = True,
        seed: int = 0,
    ) -> Tuple[int, int, int]:
        """Exact 0-bit additive shares of the inner product ``sum(a * b) mod (2^61 - 1)``."""
        res = cls.mul_mod_m61(a, b, c, private=private, seed=seed)
        sa = sum(int(x) for x in res.y_a) % M61
        sb = sum(int(x) for x in res.y_b) % M61
        sc = sum(int(x) for x in res.y_c) % M61
        return sa, sb, sc

    @staticmethod
    def mul_mod_p(
        a: np.ndarray,
        b: np.ndarray,
        p: int,
        c: Optional[np.ndarray] = None,
        *,
        private: bool = True,
        seed: int = 0,
        validate_parity: bool = True,
    ) -> AlgebraMulResult:
        """Exact 0-bit additive shares of ``(a * b) mod p`` for any odd modulus ``p >= 3``."""
        if p < 3 or (p % 2) == 0:
            raise ValueError(f"Modulus p must be an odd integer >= 3, got {p}.")
        if p == M61:
            return OddPrimeZeroCommMul.mul_mod_m61(
                a, b, c, private=private, seed=seed, validate_parity=validate_parity
            )

        inv2 = (p + 1) // 2
        if p <= 3_000_000_000:
            a_i = np.asarray(a, dtype=np.int64).ravel() % p
            b_i = np.asarray(b, dtype=np.int64).ravel() % p
            if a_i.size != b_i.size:
                raise ValueError("a and b must have identical length.")
            c_i = (-a_i - b_i) % p if c is None else (np.asarray(c, dtype=np.int64).ravel() % p)
            if validate_parity and a_i.size > 0 and np.any((a_i + b_i + c_i) % p != 0):
                raise ValueError("Additive parity violated: expected (a + b + c) == 0 (mod p).")
            n = int(a_i.size)
            if private and n > 0:
                rng = np.random.default_rng(seed)
                r_ab = rng.integers(0, p, size=n, dtype=np.int64)
                r_ac = rng.integers(0, p, size=n, dtype=np.int64)
                r_bc = rng.integers(0, p, size=n, dtype=np.int64)
            t0 = time.perf_counter()
            if (p - 1) * (p - 1) < (1 << 62):
                sq_a = (a_i * a_i) % p
                sq_b = (b_i * b_i) % p
                sq_c = (c_i * c_i) % p
                if (p - 1) * inv2 < (1 << 62):
                    y_a = (-inv2 * sq_a) % p
                    y_b = (-inv2 * sq_b) % p
                    y_c = (inv2 * sq_c) % p
                else:
                    y_a = np.array([(-inv2 * int(x)) % p for x in sq_a], dtype=np.int64)
                    y_b = np.array([(-inv2 * int(x)) % p for x in sq_b], dtype=np.int64)
                    y_c = np.array([(inv2 * int(x)) % p for x in sq_c], dtype=np.int64)
            else:
                y_a = np.array([(-inv2 * int(x) * int(x)) % p for x in a_i], dtype=np.int64)
                y_b = np.array([(-inv2 * int(x) * int(x)) % p for x in b_i], dtype=np.int64)
                y_c = np.array([(inv2 * int(x) * int(x)) % p for x in c_i], dtype=np.int64)
            if private and n > 0:
                y_a = (y_a + r_ab - r_ac) % p
                y_b = (y_b + r_bc - r_ab) % p
                y_c = (y_c + r_ac - r_bc) % p
            dt = time.perf_counter() - t0
            return AlgebraMulResult(
                algebra=f"F_{p}",
                n_elements=n,
                rounds=0,
                broadcast_bits=0,
                bits_per_element=0.0,
                y_a=y_a,
                y_b=y_b,
                y_c=y_c,
                elapsed_sec=dt,
            )

        # Arbitrary-precision Python int path for large odd primes
        a_obj = [int(x) % p for x in np.asarray(a).ravel()]
        b_obj = [int(x) % p for x in np.asarray(b).ravel()]
        if len(a_obj) != len(b_obj):
            raise ValueError("a and b must have identical length.")
        c_obj = [(-x - y) % p for x, y in zip(a_obj, b_obj)] if c is None else [int(x) % p for x in np.asarray(c).ravel()]
        if validate_parity and any((x + y + z) % p != 0 for x, y, z in zip(a_obj, b_obj, c_obj)):
            raise ValueError("Additive parity violated: expected (a + b + c) == 0 (mod p).")
        n = len(a_obj)
        py_rng = random.Random(seed) if (private and n > 0) else None
        t0 = time.perf_counter()
        ya_l = [(-inv2 * x * x) % p for x in a_obj]
        yb_l = [(-inv2 * x * x) % p for x in b_obj]
        yc_l = [(inv2 * x * x) % p for x in c_obj]
        if private and n > 0:
            assert py_rng is not None
            for i in range(n):
                rab = py_rng.randrange(p)
                rac = py_rng.randrange(p)
                rbc = py_rng.randrange(p)
                ya_l[i] = (ya_l[i] + rab - rac) % p
                yb_l[i] = (yb_l[i] + rbc - rab) % p
                yc_l[i] = (yc_l[i] + rac - rbc) % p
        y_a = np.array(ya_l, dtype=object)
        y_b = np.array(yb_l, dtype=object)
        y_c = np.array(yc_l, dtype=object)
        dt = time.perf_counter() - t0
        return AlgebraMulResult(
            algebra=f"F_{p}",
            n_elements=n,
            rounds=0,
            broadcast_bits=0,
            bits_per_element=0.0,
            y_a=y_a,
            y_b=y_b,
            y_c=y_c,
            elapsed_sec=dt,
        )

    @staticmethod
    def mul_reference_m61(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Direct reference multiplication modulo ``2^61 - 1``."""
        return _mul_mod_m61_raw(a, b)


# ---------------------------------------------------------------------------
# Characteristic-2 Polynomial & Finite-Field Helpers
# ---------------------------------------------------------------------------

def _gf_mul_scalar(a: int, b: int, m: int, poly: int) -> int:
    res = 0
    high = 1 << m
    aa, bb = a, b
    for _ in range(m):
        if bb & 1:
            res ^= aa
        aa <<= 1
        if aa & high:
            aa ^= poly
        bb >>= 1
    return res


def _clmul_ref_vec(a: np.ndarray, b: np.ndarray, width: int) -> np.ndarray:
    a64 = np.asarray(a, dtype=np.uint64)
    b64 = np.asarray(b, dtype=np.uint64)
    acc = np.zeros(a64.shape, dtype=np.uint64)
    for i in range(width):
        mask = ((b64 >> np.uint64(i)) & np.uint64(1)) * _U64_MAX
        acc ^= (a64 << np.uint64(i)) & mask
    return acc


def _clmul_offdiag_vec(x: np.ndarray, width: int) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.uint64)
    acc = np.zeros(x64.shape, dtype=np.uint64)
    full_mask = (1 << width) - 1
    for i in range(width - 1):
        bit_mask = ((x64 >> np.uint64(i)) & np.uint64(1)) * _U64_MAX
        hi_mask = np.uint64(full_mask ^ ((1 << (i + 1)) - 1))
        acc ^= ((x64 & hi_mask) << np.uint64(i)) & bit_mask
    return acc


def _dilate32_to_even64(d: np.ndarray) -> np.ndarray:
    """F_2-linear Frobenius squaring in F_2[x]: maps bit i to bit 2*i for 0 <= i < 32."""
    x = np.asarray(d, dtype=np.uint64) & np.uint64(0xFFFFFFFF)
    x = (x ^ (x << np.uint64(16))) & np.uint64(0x0000FFFF0000FFFF)
    x = (x ^ (x << np.uint64(8))) & np.uint64(0x00FF00FF00FF00FF)
    x = (x ^ (x << np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    x = (x ^ (x << np.uint64(2))) & np.uint64(0x3333333333333333)
    x = (x ^ (x << np.uint64(1))) & np.uint64(0x5555555555555555)
    return x


def _poly_reduce_gf2(prod: np.ndarray, degree: int, poly: int) -> np.ndarray:
    res = np.asarray(prod, dtype=np.uint64).copy()
    poly_u64 = np.uint64(poly)
    for bit in range(2 * degree - 2, degree - 1, -1):
        mask = ((res >> np.uint64(bit)) & np.uint64(1)) * _U64_MAX
        res ^= (poly_u64 << np.uint64(bit - degree)) & mask
    return res & np.uint64((1 << degree) - 1)


def _build_small_gf_luts(m: int, poly: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    size = 1 << m
    mul_lut = np.zeros((size, size), dtype=np.uint8)
    for a in range(size):
        for b in range(size):
            mul_lut[a, b] = _gf_mul_scalar(a, b, m, poly)

    pow_alpha = [1]
    for _ in range(2 * m - 2):
        nxt = pow_alpha[-1] << 1
        if nxt & size:
            nxt ^= poly
        pow_alpha.append(nxt)

    offdiag_lut = np.zeros(size, dtype=np.uint8)
    diag_sq_lut = np.zeros(size, dtype=np.uint8)
    for x in range(size):
        acc_off = 0
        for i in range(m):
            if (x >> i) & 1:
                for j in range(i + 1, m):
                    if (x >> j) & 1:
                        acc_off ^= pow_alpha[i + j]
        offdiag_lut[x] = acc_off
        acc_diag = 0
        for i in range(m):
            if (x >> i) & 1:
                acc_diag ^= pow_alpha[2 * i]
        diag_sq_lut[x] = acc_diag
    return offdiag_lut, diag_sq_lut, mul_lut


class GF16PrivateMul:
    """Exact 3-bit dealerless 1-round zero-leakage ``GF(16)`` multiplication.

    Defaults to ``F_2[x] / (x^4 + x + 1)`` (``poly = 0x13``). Inputs are nibbles in ``0..15``.
    Because Frobenius squaring is bijective on ``GF(16)``, the zero-sum output pads in
    ``Dealerless3PC`` automatically re-randomize all 4 output bits.
    """

    def __init__(self, poly: int = 0x13):
        self.poly = int(poly)
        self.offdiag_lut, self.diag_sq_lut, self.mul_lut = _build_small_gf_luts(4, self.poly)

    def mul_reference(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return self.mul_lut[np.asarray(a, dtype=np.uint8), np.asarray(b, dtype=np.uint8)]

    def mul_shares(
        self,
        a: np.ndarray,
        b: np.ndarray,
        c: Optional[np.ndarray] = None,
        *,
        private: bool = True,
        seed: int = 0,
        validate_parity: bool = True,
    ) -> AlgebraMulResult:
        a_u = np.asarray(a, dtype=np.uint8).ravel()
        b_u = np.asarray(b, dtype=np.uint8).ravel()
        if a_u.size != b_u.size:
            raise ValueError("a and b must have identical length.")
        if np.any(a_u >= 16) or np.any(b_u >= 16):
            raise ValueError("GF(16) elements must lie in 0..15.")
        c_u = (a_u ^ b_u).astype(np.uint8) if c is None else np.asarray(c, dtype=np.uint8).ravel()
        if validate_parity and a_u.size > 0 and np.any((a_u ^ b_u ^ c_u) != 0):
            raise ValueError("Parity promise violated: expected (a ^ b ^ c) == 0.")

        t0 = time.perf_counter()
        off_a = self.offdiag_lut[a_u]
        off_b = self.offdiag_lut[b_u]
        off_c = self.offdiag_lut[c_u]

        shifts = np.arange(4, dtype=np.uint8)
        a_bits = ((a_u[:, None] >> shifts[None, :]) & np.uint8(1)).ravel()
        b_bits = ((b_u[:, None] >> shifts[None, :]) & np.uint8(1)).ravel()
        c_bits = ((c_u[:, None] >> shifts[None, :]) & np.uint8(1)).ravel()

        mpc = Dealerless3PC.and_shares(
            a_bits, b_bits, c_bits, private=private, seed=seed, validate_parity=False
        )
        w = np.array([1, 2, 4, 8], dtype=np.uint8)
        za_n = (mpc.z_a.reshape(-1, 4) * w[None, :]).sum(axis=1, dtype=np.uint8)
        zb_n = (mpc.z_b.reshape(-1, 4) * w[None, :]).sum(axis=1, dtype=np.uint8)
        zc_n = (mpc.z_c.reshape(-1, 4) * w[None, :]).sum(axis=1, dtype=np.uint8)

        ya = (off_a ^ self.diag_sq_lut[za_n]).astype(np.uint8)
        yb = (off_b ^ self.diag_sq_lut[zb_n]).astype(np.uint8)
        yc = (off_c ^ self.diag_sq_lut[zc_n]).astype(np.uint8)
        dt = time.perf_counter() - t0
        return AlgebraMulResult(
            algebra="GF(16)",
            n_elements=int(a_u.size),
            rounds=1,
            broadcast_bits=mpc.broadcast_bits,
            bits_per_element=mpc.broadcast_bits / max(int(a_u.size), 1),
            y_a=ya,
            y_b=yb,
            y_c=yc,
            elapsed_sec=dt,
        )


class GF256PrivateMul:
    """Exact 6-bit dealerless 1-round zero-leakage ``GF(256)`` multiplication & dot-product.

    Defaults to the AES / Reed-Solomon polynomial ``x^8 + x^4 + x^3 + x + 1`` (``0x11B``).
    """

    def __init__(self, poly: int = 0x11B):
        self.poly = int(poly)
        self.offdiag_lut, self.diag_sq_lut, self.mul_lut = _build_small_gf_luts(8, self.poly)

    def mul_reference(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return self.mul_lut[np.asarray(a, dtype=np.uint8), np.asarray(b, dtype=np.uint8)]

    def mul_shares(
        self,
        a: np.ndarray,
        b: np.ndarray,
        c: Optional[np.ndarray] = None,
        *,
        private: bool = True,
        seed: int = 0,
        validate_parity: bool = True,
    ) -> AlgebraMulResult:
        a_u = np.asarray(a, dtype=np.uint8).ravel()
        b_u = np.asarray(b, dtype=np.uint8).ravel()
        if a_u.size != b_u.size:
            raise ValueError("a and b must have identical length.")
        c_u = (a_u ^ b_u).astype(np.uint8) if c is None else np.asarray(c, dtype=np.uint8).ravel()
        if validate_parity and a_u.size > 0 and np.any((a_u ^ b_u ^ c_u) != 0):
            raise ValueError("Parity promise violated: expected (a ^ b ^ c) == 0.")

        t0 = time.perf_counter()
        off_a = self.offdiag_lut[a_u]
        off_b = self.offdiag_lut[b_u]
        off_c = self.offdiag_lut[c_u]

        a_bits = np.unpackbits(a_u, bitorder="little")
        b_bits = np.unpackbits(b_u, bitorder="little")
        c_bits = np.unpackbits(c_u, bitorder="little")

        mpc = Dealerless3PC.and_shares(
            a_bits, b_bits, c_bits, private=private, seed=seed, validate_parity=False
        )
        za_b = np.packbits(mpc.z_a, bitorder="little")
        zb_b = np.packbits(mpc.z_b, bitorder="little")
        zc_b = np.packbits(mpc.z_c, bitorder="little")

        ya = (off_a ^ self.diag_sq_lut[za_b]).astype(np.uint8)
        yb = (off_b ^ self.diag_sq_lut[zb_b]).astype(np.uint8)
        yc = (off_c ^ self.diag_sq_lut[zc_b]).astype(np.uint8)
        dt = time.perf_counter() - t0
        return AlgebraMulResult(
            algebra="GF(256)",
            n_elements=int(a_u.size),
            rounds=1,
            broadcast_bits=mpc.broadcast_bits,
            bits_per_element=mpc.broadcast_bits / max(int(a_u.size), 1),
            y_a=ya,
            y_b=yb,
            y_c=yc,
            elapsed_sec=dt,
        )

    def dot_product_shares(
        self,
        a: np.ndarray,
        b: np.ndarray,
        c: Optional[np.ndarray] = None,
        *,
        private: bool = True,
        seed: int = 0,
    ) -> Tuple[int, int, int]:
        """Exact 3-party XOR shares of the ``GF(256)`` inner product ``XOR_i (a_i * b_i)``."""
        res = self.mul_shares(a, b, c, private=private, seed=seed)
        if res.n_elements == 0:
            return 0, 0, 0
        return (
            int(np.bitwise_xor.reduce(res.y_a)),
            int(np.bitwise_xor.reduce(res.y_b)),
            int(np.bitwise_xor.reduce(res.y_c)),
        )


class GF65536PrivateMul:
    """Exact 12-bit dealerless 1-round zero-leakage ``GF(2^16)`` multiplication.

    Defaults to ``x^16 + x^5 + x^3 + x + 1`` (``poly = 0x1002B``).
    """

    def __init__(self, poly: int = 0x1002B):
        self.poly = int(poly)

    def mul_reference(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return _poly_reduce_gf2(_clmul_ref_vec(a, b, 16), 16, self.poly).astype(np.uint16)

    def mul_shares(
        self,
        a: np.ndarray,
        b: np.ndarray,
        c: Optional[np.ndarray] = None,
        *,
        private: bool = True,
        seed: int = 0,
        validate_parity: bool = True,
    ) -> AlgebraMulResult:
        a16 = np.asarray(a, dtype="<u2").ravel()
        b16 = np.asarray(b, dtype="<u2").ravel()
        if a16.size != b16.size:
            raise ValueError("a and b must have identical length.")
        c16 = (a16 ^ b16).astype("<u2") if c is None else np.asarray(c, dtype="<u2").ravel()
        if validate_parity and a16.size > 0 and np.any((a16 ^ b16 ^ c16) != 0):
            raise ValueError("Parity promise violated: expected (a ^ b ^ c) == 0.")

        t0 = time.perf_counter()
        off_a = _poly_reduce_gf2(_clmul_offdiag_vec(a16, 16), 16, self.poly)
        off_b = _poly_reduce_gf2(_clmul_offdiag_vec(b16, 16), 16, self.poly)
        off_c = _poly_reduce_gf2(_clmul_offdiag_vec(c16, 16), 16, self.poly)

        a_bits = np.unpackbits(a16.view(np.uint8), bitorder="little")
        b_bits = np.unpackbits(b16.view(np.uint8), bitorder="little")
        c_bits = np.unpackbits(c16.view(np.uint8), bitorder="little")

        mpc = Dealerless3PC.and_shares(
            a_bits, b_bits, c_bits, private=private, seed=seed, validate_parity=False
        )
        za16 = np.packbits(mpc.z_a, bitorder="little").view("<u2")
        zb16 = np.packbits(mpc.z_b, bitorder="little").view("<u2")
        zc16 = np.packbits(mpc.z_c, bitorder="little").view("<u2")

        ya = (off_a ^ _poly_reduce_gf2(_dilate32_to_even64(za16), 16, self.poly)).astype(np.uint16)
        yb = (off_b ^ _poly_reduce_gf2(_dilate32_to_even64(zb16), 16, self.poly)).astype(np.uint16)
        yc = (off_c ^ _poly_reduce_gf2(_dilate32_to_even64(zc16), 16, self.poly)).astype(np.uint16)
        dt = time.perf_counter() - t0
        return AlgebraMulResult(
            algebra="GF(2^16)",
            n_elements=int(a16.size),
            rounds=1,
            broadcast_bits=mpc.broadcast_bits,
            bits_per_element=mpc.broadcast_bits / max(int(a16.size), 1),
            y_a=ya,
            y_b=yb,
            y_c=yc,
            elapsed_sec=dt,
        )


class CLMUL32PrivateMul:
    """Exact 24-bit dealerless 1-round zero-leakage 32-bit carry-less multiply in ``F_2[x]``.

    Produces 63-bit polynomial products (stored in ``uint64``) at ``24.0`` broadcast bits
    per multiplication (``0.38095`` broadcast bits per output bit). When ``private=True``,
    all 63 output bits (including all 31 odd bit positions not touched by even bit-dilation)
    are uniformly re-randomized via local 63-bit zero-sum pairwise pads at 0 extra broadcast bits.
    """

    @staticmethod
    def mul_reference(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return _clmul_ref_vec(a, b, 32)

    @staticmethod
    def mul_shares(
        a: np.ndarray,
        b: np.ndarray,
        c: Optional[np.ndarray] = None,
        *,
        private: bool = True,
        seed: int = 0,
        validate_parity: bool = True,
    ) -> AlgebraMulResult:
        a32 = np.asarray(a, dtype="<u4").ravel()
        b32 = np.asarray(b, dtype="<u4").ravel()
        if a32.size != b32.size:
            raise ValueError("a and b must have identical length.")
        c32 = (a32 ^ b32).astype("<u4") if c is None else np.asarray(c, dtype="<u4").ravel()
        if validate_parity and a32.size > 0 and np.any((a32 ^ b32 ^ c32) != 0):
            raise ValueError("Parity promise violated: expected (a ^ b ^ c) == 0.")

        n = int(a32.size)
        if private and n > 0:
            pad_rng = np.random.default_rng(seed ^ 0x5A17C1)
            w_ab = pad_rng.integers(0, 1 << 63, size=n, dtype=np.uint64) & _MASK63_U64
            w_ac = pad_rng.integers(0, 1 << 63, size=n, dtype=np.uint64) & _MASK63_U64
            w_bc = pad_rng.integers(0, 1 << 63, size=n, dtype=np.uint64) & _MASK63_U64

        t0 = time.perf_counter()
        off_a = _clmul_offdiag_vec(a32, 32)
        off_b = _clmul_offdiag_vec(b32, 32)
        off_c = _clmul_offdiag_vec(c32, 32)

        a_bits = np.unpackbits(a32.view(np.uint8), bitorder="little")
        b_bits = np.unpackbits(b32.view(np.uint8), bitorder="little")
        c_bits = np.unpackbits(c32.view(np.uint8), bitorder="little")

        mpc = Dealerless3PC.and_shares(
            a_bits, b_bits, c_bits, private=private, seed=seed, validate_parity=False
        )
        za32 = np.packbits(mpc.z_a, bitorder="little").view("<u4")
        zb32 = np.packbits(mpc.z_b, bitorder="little").view("<u4")
        zc32 = np.packbits(mpc.z_c, bitorder="little").view("<u4")

        ya = (off_a ^ _dilate32_to_even64(za32)).astype(np.uint64)
        yb = (off_b ^ _dilate32_to_even64(zb32)).astype(np.uint64)
        yc = (off_c ^ _dilate32_to_even64(zc32)).astype(np.uint64)
        if private and n > 0:
            ya = ya ^ w_ab ^ w_ac
            yb = yb ^ w_ab ^ w_bc
            yc = yc ^ w_ac ^ w_bc
        dt = time.perf_counter() - t0
        return AlgebraMulResult(
            algebra="CLMUL-32",
            n_elements=n,
            rounds=1,
            broadcast_bits=mpc.broadcast_bits,
            bits_per_element=mpc.broadcast_bits / max(n, 1),
            y_a=ya,
            y_b=yb,
            y_c=yc,
            elapsed_sec=dt,
        )


class AlternatingFormZeroComm:
    """Exact 0-communication alternating bilinear forms (and sparse-diagonal symmetric forms) over ``F_2``."""

    @staticmethod
    def eval_alternating_shares(
        matrix: np.ndarray,
        a: np.ndarray,
        b: np.ndarray,
        c: Optional[np.ndarray] = None,
        *,
        private: bool = True,
        seed: int = 0,
        validate_parity: bool = True,
    ) -> AlgebraMulResult:
        """Evaluate ``a^T M b (mod 2)`` with 0 broadcast bits for alternating ``M`` (symmetric, zero diag).

        When ``private=True`` (default), XORs 1-bit local zero-sum pairwise output pads
        ``(w_ab ^ w_ac, w_ab ^ w_bc, w_ac ^ w_bc)`` (0 broadcast bits) for full output-share secrecy.
        """
        M = np.asarray(matrix, dtype=np.uint8)
        if M.ndim != 2 or M.shape[0] != M.shape[1]:
            raise ValueError("matrix must be square (d, d).")
        if np.any(M != M.T) or np.any(np.diag(M) != 0):
            raise ValueError("Alternating form requires symmetric binary matrix M with zero diagonal.")

        va = np.atleast_2d(np.asarray(a, dtype=np.uint8))
        vb = np.atleast_2d(np.asarray(b, dtype=np.uint8))
        if va.shape != vb.shape or va.shape[1] != M.shape[0]:
            raise ValueError("Input vectors must have shape (N, d) matching M.")
        vc = (va ^ vb).astype(np.uint8) if c is None else np.atleast_2d(np.asarray(c, dtype=np.uint8))
        if validate_parity and np.any((va ^ vb ^ vc) != 0):
            raise ValueError("Parity promise violated: expected (a ^ b ^ c) == 0.")

        n = int(va.shape[0])
        if private and n > 0:
            rng = np.random.default_rng(seed)
            w_ab = rng.integers(0, 2, size=n, dtype=np.uint8)
            w_ac = rng.integers(0, 2, size=n, dtype=np.uint8)
            w_bc = rng.integers(0, 2, size=n, dtype=np.uint8)

        t0 = time.perf_counter()
        upper = np.triu(M, k=1).astype(np.uint64)
        va64 = va.astype(np.uint64)
        vb64 = vb.astype(np.uint64)
        vc64 = vc.astype(np.uint64)
        qa = (np.sum((va64 @ upper) * va64, axis=1) & 1).astype(np.uint8)
        qb = (np.sum((vb64 @ upper) * vb64, axis=1) & 1).astype(np.uint8)
        qc = (np.sum((vc64 @ upper) * vc64, axis=1) & 1).astype(np.uint8)
        if private and n > 0:
            qa = (qa ^ w_ab ^ w_ac).astype(np.uint8)
            qb = (qb ^ w_ab ^ w_bc).astype(np.uint8)
            qc = (qc ^ w_ac ^ w_bc).astype(np.uint8)
        dt = time.perf_counter() - t0
        return AlgebraMulResult(
            algebra=f"Alternating(F_2^{M.shape[0]})",
            n_elements=n,
            rounds=0,
            broadcast_bits=0,
            bits_per_element=0.0,
            y_a=qa,
            y_b=qb,
            y_c=qc,
            elapsed_sec=dt,
        )

    @staticmethod
    def eval_symmetric_shares(
        matrix: np.ndarray,
        a: np.ndarray,
        b: np.ndarray,
        c: Optional[np.ndarray] = None,
        *,
        private: bool = True,
        seed: int = 0,
        validate_parity: bool = True,
    ) -> AlgebraMulResult:
        """Evaluate any symmetric binary bilinear form ``a^T M b (mod 2)`` in ``0.75 * wt(diag(M))`` bits."""
        M = np.asarray(matrix, dtype=np.uint8)
        if M.ndim != 2 or M.shape[0] != M.shape[1] or np.any(M != M.T):
            raise ValueError("Symmetric bilinear form requires a square symmetric binary matrix.")
        va = np.atleast_2d(np.asarray(a, dtype=np.uint8))
        vb = np.atleast_2d(np.asarray(b, dtype=np.uint8))
        vc = (va ^ vb).astype(np.uint8) if c is None else np.atleast_2d(np.asarray(c, dtype=np.uint8))
        if validate_parity and np.any((va ^ vb ^ vc) != 0):
            raise ValueError("Parity promise violated: expected (a ^ b ^ c) == 0.")

        t0 = time.perf_counter()
        n = int(va.shape[0])
        upper = np.triu(M, k=1).astype(np.uint64)
        va64, vb64, vc64 = va.astype(np.uint64), vb.astype(np.uint64), vc.astype(np.uint64)
        qa = (np.sum((va64 @ upper) * va64, axis=1) & 1).astype(np.uint8)
        qb = (np.sum((vb64 @ upper) * vb64, axis=1) & 1).astype(np.uint8)
        qc = (np.sum((vc64 @ upper) * vc64, axis=1) & 1).astype(np.uint8)

        diag_idx = np.flatnonzero(np.diag(M))
        w = int(diag_idx.size)
        if w > 0:
            mpc = Dealerless3PC.and_shares(
                va[:, diag_idx].ravel(),
                vb[:, diag_idx].ravel(),
                vc[:, diag_idx].ravel(),
                private=private,
                seed=seed,
                validate_parity=False,
            )
            da = (np.sum(mpc.z_a.reshape(n, w), axis=1) & 1).astype(np.uint8)
            db = (np.sum(mpc.z_b.reshape(n, w), axis=1) & 1).astype(np.uint8)
            dc = (np.sum(mpc.z_c.reshape(n, w), axis=1) & 1).astype(np.uint8)
            ya, yb, yc = (qa ^ da).astype(np.uint8), (qb ^ db).astype(np.uint8), (qc ^ dc).astype(np.uint8)
            bits = mpc.broadcast_bits
            rounds = 1
        else:
            if private and n > 0:
                rng = np.random.default_rng(seed)
                w_ab = rng.integers(0, 2, size=n, dtype=np.uint8)
                w_ac = rng.integers(0, 2, size=n, dtype=np.uint8)
                w_bc = rng.integers(0, 2, size=n, dtype=np.uint8)
                ya = (qa ^ w_ab ^ w_ac).astype(np.uint8)
                yb = (qb ^ w_ab ^ w_bc).astype(np.uint8)
                yc = (qc ^ w_ac ^ w_bc).astype(np.uint8)
            else:
                ya, yb, yc = qa, qb, qc
            bits = 0
            rounds = 0
        dt = time.perf_counter() - t0
        return AlgebraMulResult(
            algebra=f"Symmetric(F_2^{M.shape[0]}, w={w})",
            n_elements=n,
            rounds=rounds,
            broadcast_bits=bits,
            bits_per_element=bits / max(n, 1),
            y_a=ya,
            y_b=yb,
            y_c=yc,
            elapsed_sec=dt,
        )
