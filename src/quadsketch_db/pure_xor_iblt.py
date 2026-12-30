"""100% F_2-linear Pure-XOR Peeling IBLT and 3-cloud RAID-5 sparse set intersection.

Replaces non-linear integer IBLT cell counters with 12-byte pure-XOR cells
``(key_xor: uint32, checksum_xor: uint64)`` using 1-indexed keys ``key = record_id + 1``
and a 64-bit SplitMix64 checksum (false-singleton probability <= ``2^-64`` under a
fresh per-query 64-bit digest). Because both cell fields are pure XOR sums,
``IBLT(z_A) ^ IBLT(z_B) ^ IBLT(z_C) == IBLT(A & B)`` holds identically for any
additive XOR secret shares ``z_A ^ z_B ^ z_C == A & B``.

Uses exact integer cell sizing ``m = max(48, (11 * max(s, 1) + 4) // 5)``, two 64-bit
SplitMix64 words feeding four overflow-free 64-bit Lemire multiply-shift steps (supporting
``m`` up to ``2^32 - 1`` with zero overflow), and strict ``O(m)`` cycle-safe peeling.
"""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import time
from typing import List, Optional, Sequence, Set, Tuple

import numpy as np

from .three_party_and import Dealerless3PC

_C0 = np.uint64(0x9E3779B97F4A7C15)
_C1 = np.uint64(0xBF58476D1CE4E5B9)
_C2 = np.uint64(0x94D049BB133111EB)
_MASK32_U64 = np.uint64(0xFFFFFFFF)


def _mix64_vec(x: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        z = x.astype(np.uint64, copy=False) + _C0
        z = (z ^ (z >> np.uint64(30))) * _C1
        z = (z ^ (z >> np.uint64(27))) * _C2
        return z ^ (z >> np.uint64(31))


def _mix64_scalar(x: int) -> int:
    mask = 0xFFFFFFFFFFFFFFFF
    z = (x + 0x9E3779B97F4A7C15) & mask
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
    return (z ^ (z >> 31)) & mask


class PureXorIBLT:
    """100% ``F_2``-linear 12-byte-cell Pure-XOR peeling filter (unpartitioned ``k = 4``)."""

    BYTES_PER_CELL = 12  # uint32 (4 B) + uint64 (8 B)
    K_HASHES = 4

    def __init__(
        self,
        universe_size: int,
        expected_s: int,
        *,
        seed: int = 0,
        m_cells: Optional[int] = None,
    ):
        if universe_size < 1 or universe_size >= (1 << 32) - 1:
            raise ValueError("universe_size must lie in [1, 2^32 - 2].")
        self.universe_size = int(universe_size)
        self.expected_s = int(max(expected_s, 0))
        # Exact integer ceil(2.2 * s) = ceil(11 * s / 5) with zero IEEE-754 drift!
        self.m_cells = (
            max(48, (11 * max(self.expected_s, 1) + 4) // 5)
            if m_cells is None
            else int(m_cells)
        )
        if self.m_cells < 4 or self.m_cells >= (1 << 32):
            raise ValueError("m_cells must lie in [4, 2^32 - 1] for k = 4 distinct cells.")
        self.seed_hash_lo = int(_mix64_scalar(seed ^ 0xA11CE01))
        self.seed_hash_hi = int(_mix64_scalar(seed ^ 0xA11CE02))
        self.seed_chk = int(_mix64_scalar(seed ^ 0xB0B55))
        self._seed_hash_lo_u64 = np.uint64(self.seed_hash_lo)
        self._seed_hash_hi_u64 = np.uint64(self.seed_hash_hi)
        self._seed_chk_u64 = np.uint64(self.seed_chk)

    @property
    def bytes_per_shard(self) -> int:
        return self.m_cells * self.BYTES_PER_CELL

    def _buckets_scalar(self, key: int) -> Tuple[int, int, int, int]:
        h_lo = _mix64_scalar(key ^ self.seed_hash_lo)
        h_hi = _mix64_scalar(key ^ self.seed_hash_hi)
        m = self.m_cells
        r0 = h_lo & 0xFFFFFFFF
        r1 = (h_lo >> 32) & 0xFFFFFFFF
        r2 = h_hi & 0xFFFFFFFF
        r3 = (h_hi >> 32) & 0xFFFFFFFF
        # Overflow-free 64-bit Lemire multiply-shift (exact match with vectorized path!)
        b0 = (r0 * m) >> 32
        b1 = (r1 * (m - 1)) >> 32
        if b1 >= b0:
            b1 += 1
        u0, u1 = (b0, b1) if b0 < b1 else (b1, b0)
        b2 = (r2 * (m - 2)) >> 32
        if b2 >= u0:
            b2 += 1
        if b2 >= u1:
            b2 += 1
        v0, v1, v2 = sorted((u0, u1, b2))
        b3 = (r3 * (m - 3)) >> 32
        if b3 >= v0:
            b3 += 1
        if b3 >= v1:
            b3 += 1
        if b3 >= v2:
            b3 += 1
        return b0, b1, b2, b3

    def _checksum_scalar(self, key: int) -> int:
        return _mix64_scalar(key ^ self.seed_chk)

    def sketch_share(self, share_bits: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Sketch a binary shard share into ``(key_xor[m], checksum_xor[m])``."""
        active = np.flatnonzero(share_bits).astype(np.uint64)
        tbl_key = np.zeros(self.m_cells, dtype=np.uint32)
        tbl_chk = np.zeros(self.m_cells, dtype=np.uint64)
        if active.size == 0:
            return tbl_key, tbl_chk

        keys64 = active + np.uint64(1)  # 1-indexed so record_id = 0 is never confused with empty
        keys32 = keys64.astype(np.uint32)
        chks = _mix64_vec(keys64 ^ self._seed_chk_u64)
        h_lo = _mix64_vec(keys64 ^ self._seed_hash_lo_u64)
        h_hi = _mix64_vec(keys64 ^ self._seed_hash_hi_u64)

        m = np.uint64(self.m_cells)
        r0 = h_lo & _MASK32_U64
        r1 = h_lo >> np.uint64(32)
        r2 = h_hi & _MASK32_U64
        r3 = h_hi >> np.uint64(32)

        # Overflow-free 64-bit Lemire fast-range without-replacement 4-cell sampler
        b0 = (r0 * m) >> np.uint64(32)
        b1 = (r1 * (m - np.uint64(1))) >> np.uint64(32)
        b1 += (b1 >= b0).astype(np.uint64)
        u0 = np.minimum(b0, b1)
        u1 = np.maximum(b0, b1)
        b2 = (r2 * (m - np.uint64(2))) >> np.uint64(32)
        b2 += (b2 >= u0).astype(np.uint64)
        b2 += (b2 >= u1).astype(np.uint64)
        v0 = np.minimum(u0, b2)
        t1 = np.maximum(u0, b2)
        v1 = np.minimum(u1, t1)
        v2 = np.maximum(u1, t1)
        b3 = (r3 * (m - np.uint64(3))) >> np.uint64(32)
        b3 += (b3 >= v0).astype(np.uint64)
        b3 += (b3 >= v1).astype(np.uint64)
        b3 += (b3 >= v2).astype(np.uint64)

        for b in (b0, b1, b2, b3):
            b_idx = b.astype(np.intp)
            np.bitwise_xor.at(tbl_key, b_idx, keys32)
            np.bitwise_xor.at(tbl_chk, b_idx, chks)
        return tbl_key, tbl_chk

    @staticmethod
    def combine(
        sketches: Sequence[Tuple[np.ndarray, np.ndarray]],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """XOR-combine any number of Pure-XOR IBLT share sketches."""
        if not sketches:
            raise ValueError("Need at least one sketch to combine.")
        key_xor = sketches[0][0].astype(np.uint32, copy=True)
        chk_xor = sketches[0][1].astype(np.uint64, copy=True)
        for k_s, c_s in sketches[1:]:
            key_xor ^= k_s
            chk_xor ^= c_s
        return key_xor, chk_xor

    def peel(self, key_xor: np.ndarray, checksum_xor: np.ndarray) -> Tuple[np.ndarray, bool]:
        """Peel a combined Pure-XOR IBLT -> ``(sorted_record_ids, completely_peeled)``.

        Enforces strict ``O(m)`` termination via a ``seen_keys`` duplicate guard and
        a hard step bound ``steps <= m_cells``, preventing infinite loops even on
        corrupted or adversarial input tables.
        """
        k_arr = np.asarray(key_xor, dtype=np.uint32).copy()
        c_arr = np.asarray(checksum_xor, dtype=np.uint64).copy()
        if k_arr.size != self.m_cells or c_arr.size != self.m_cells:
            raise ValueError(f"Expected IBLT arrays of length {self.m_cells}.")
        n = self.universe_size

        def is_pure(idx: int) -> bool:
            key = int(k_arr[idx])
            if key < 1 or key > n:
                return False
            return int(c_arr[idx]) == self._checksum_scalar(key)

        q: deque[int] = deque()
        for idx in range(self.m_cells):
            if is_pure(idx):
                q.append(idx)

        recovered: List[int] = []
        seen_keys: Set[int] = set()
        steps = 0
        while q:
            idx = q.popleft()
            if not is_pure(idx):
                continue
            key = int(k_arr[idx])
            if key in seen_keys or steps >= self.m_cells:
                return np.array(sorted(recovered), dtype=np.int64), False
            seen_keys.add(key)
            steps += 1
            chk = int(c_arr[idx])
            recovered.append(key - 1)
            b0, b1, b2, b3 = self._buckets_scalar(key)
            key_u32 = np.uint32(key)
            chk_u64 = np.uint64(chk)
            for nb in (b0, b1, b2, b3):
                k_arr[nb] ^= key_u32
                c_arr[nb] ^= chk_u64
                if is_pure(nb):
                    q.append(nb)

        complete = bool(np.all(k_arr == 0) and np.all(c_arr == 0))
        return np.array(sorted(recovered), dtype=np.int64), complete


@dataclass
class SparseIntersectionResult:
    """Result container for end-to-end 3-cloud RAID-5 sparse set intersection."""

    universe_size: int
    recovered_ids: np.ndarray
    complete_peel: bool
    inter_shard_bits: int
    client_bytes_per_shard: int
    client_bytes_total: int
    step1_mpc_ms: float
    step2_sketch_ms: float
    step3_peel_ms: float
    total_ms: float


class ParityDBSparseIntersection:
    """End-to-end 3-cloud RAID-5 exact sparse set intersection (Dealerless 3PC + Pure-XOR IBLT)."""

    @staticmethod
    def query(
        shard_a: np.ndarray,
        shard_b: np.ndarray,
        shard_c: Optional[np.ndarray],
        expected_s: int,
        *,
        private: bool = True,
        seed: int = 0,
        pairwise_keys: Optional[Tuple[bytes, bytes, bytes]] = None,
        parallel: bool = True,
        executor: Optional[ThreadPoolExecutor] = None,
        validate_parity: bool = True,
    ) -> SparseIntersectionResult:
        a_u = np.asarray(shard_a, dtype=np.uint8).ravel()
        b_u = np.asarray(shard_b, dtype=np.uint8).ravel()
        c_u = (a_u ^ b_u).astype(np.uint8) if shard_c is None else np.asarray(shard_c, dtype=np.uint8).ravel()
        n = int(a_u.size)

        t0 = time.perf_counter()
        mpc = Dealerless3PC.and_shares(
            a_u,
            b_u,
            c_u,
            private=private,
            seed=seed,
            pairwise_keys=pairwise_keys,
            validate_parity=validate_parity,
        )
        t1 = time.perf_counter()

        iblt = PureXorIBLT(universe_size=max(n, 1), expected_s=expected_s, seed=seed + 17)
        if executor is not None:
            fa = executor.submit(iblt.sketch_share, mpc.z_a)
            fb = executor.submit(iblt.sketch_share, mpc.z_b)
            fc = executor.submit(iblt.sketch_share, mpc.z_c)
            sketches = [fa.result(), fb.result(), fc.result()]
        elif parallel:
            with ThreadPoolExecutor(max_workers=3) as pool:
                fa = pool.submit(iblt.sketch_share, mpc.z_a)
                fb = pool.submit(iblt.sketch_share, mpc.z_b)
                fc = pool.submit(iblt.sketch_share, mpc.z_c)
                sketches = [fa.result(), fb.result(), fc.result()]
        else:
            sketches = [
                iblt.sketch_share(mpc.z_a),
                iblt.sketch_share(mpc.z_b),
                iblt.sketch_share(mpc.z_c),
            ]
        t2 = time.perf_counter()

        comb_k, comb_c = PureXorIBLT.combine(sketches)
        rec_ids, complete = iblt.peel(comb_k, comb_c)
        t3 = time.perf_counter()

        return SparseIntersectionResult(
            universe_size=n,
            recovered_ids=rec_ids,
            complete_peel=complete,
            inter_shard_bits=mpc.broadcast_bits,
            client_bytes_per_shard=iblt.bytes_per_shard,
            client_bytes_total=3 * iblt.bytes_per_shard,
            step1_mpc_ms=(t1 - t0) * 1e3,
            step2_sketch_ms=(t2 - t1) * 1e3,
            step3_peel_ms=(t3 - t2) * 1e3,
            total_ms=(t3 - t0) * 1e3,
        )
