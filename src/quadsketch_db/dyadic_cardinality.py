"""960-byte linear-XOR Disjoint Dyadic Parity Cascade cardinality estimator.

Composes with ``Dealerless3PC`` to privately estimate dense set-intersection
cardinalities ``|A cap B|`` across five orders of magnitude while sending only
``960 bytes`` (``< 1 KiB``) per shard to the client.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import math
import time
from typing import Optional, Sequence

import numpy as np

from .pure_xor_iblt import _mix64_scalar, _mix64_vec
from .three_party_and import Dealerless3PC

_CTZ12_LUT = np.array(
    [12 if x == 0 else (x & -x).bit_length() - 1 for x in range(4096)],
    dtype=np.intp,
)


@dataclass
class CardinalityResult:
    """Result container for end-to-end 3-cloud private intersection cardinality estimation."""

    universe_size: int
    estimate: float
    inter_shard_bits: int
    client_bytes_per_shard: int
    client_bytes_total: int
    step1_mpc_ms: float
    step2_sketch_ms: float
    step3_mle_ms: float
    total_ms: float


class DyadicParityCardinality:
    """960-byte 15-level linear-XOR disjoint dyadic parity cascade + exact 1D MLE."""

    D_MIN = 7
    D_MAX = 21
    BITS_PER_LEVEL = 512

    def __init__(self, *, seed: int = 0):
        self.levels = tuple(range(self.D_MIN, self.D_MAX + 1))  # 15 levels: 7..21
        self.bits_per_level = self.BITS_PER_LEVEL
        self.total_bits = len(self.levels) * self.bits_per_level  # 7,680 bits = 960 B
        self.bytes_per_shard = self.total_bits // 8
        self.seed_coarse = np.uint64(_mix64_scalar(seed ^ 0xD00D01))
        self.seed_fine = np.uint64(_mix64_scalar(seed ^ 0xBEEF02))

    def sketch_share(self, share_bits: np.ndarray) -> np.ndarray:
        """Compute 7,680 linear-XOR dyadic parities on a shard share -> 960 packed bytes."""
        active = np.flatnonzero(share_bits).astype(np.uint64)
        out = np.zeros((15, 512), dtype=np.uint8)
        if active.size == 0:
            return np.packbits(out.ravel(), bitorder="little")

        # Coarse scales d = 7, 8, 9 (53 bits in one SplitMix64 call; complete-table partitions)
        hc = _mix64_vec(active ^ self.seed_coarse)
        for k in range(4):
            b = ((hc >> np.uint64(k * 7)) & np.uint64(127)).astype(np.intp)
            out[0, k * 128 : (k + 1) * 128] = (np.bincount(b, minlength=128) & 1).astype(np.uint8)
        for k in range(2):
            b = ((hc >> np.uint64(28 + k * 8)) & np.uint64(255)).astype(np.intp)
            out[1, k * 256 : (k + 1) * 256] = (np.bincount(b, minlength=256) & 1).astype(np.uint8)
        b9 = ((hc >> np.uint64(44)) & np.uint64(511)).astype(np.intp)
        out[2] = (np.bincount(b9, minlength=512) & 1).astype(np.uint8)

        # Fine scales d = 10..21 via single-pass disjoint trailing-zero cascade
        hf = _mix64_vec(active ^ self.seed_fine)
        bucket = (hf & np.uint64(511)).astype(np.intp)
        lvl = _CTZ12_LUT[((hf >> np.uint64(9)) & np.uint64(4095)).astype(np.intp)]
        cell = np.where(lvl < 12, (lvl << 9) | bucket, 12 * 512)
        counts = np.bincount(cell, minlength=12 * 512 + 1)[: 12 * 512]
        out[3:] = (counts & 1).astype(np.uint8).reshape(12, 512)
        return np.packbits(out.ravel(), bitorder="little")

    @staticmethod
    def combine(sketches: Sequence[np.ndarray]) -> np.ndarray:
        """XOR-combine packed 960-byte share sketches."""
        if not sketches:
            raise ValueError("Need at least one sketch to combine.")
        acc = np.asarray(sketches[0], dtype=np.uint8).copy()
        for s in sketches[1:]:
            acc ^= np.asarray(s, dtype=np.uint8)
        return acc

    def estimate_mle(self, combined_bytes: np.ndarray, universe_size: int) -> float:
        """Exact 1D log-likelihood maximization over ``Pr[b_j = 1 | W] = (1 - (1 - 2p_d)^W)/2``."""
        bits = np.unpackbits(np.asarray(combined_bytes, dtype=np.uint8), bitorder="little")[
            : self.total_bits
        ].reshape(len(self.levels), self.bits_per_level)
        ks = bits.sum(axis=1).astype(np.float64)
        if float(ks.sum()) == 0.0:
            return 0.0

        ps = np.array([2.0 ** (-d) for d in self.levels], dtype=np.float64)
        ns = np.full(len(self.levels), float(self.bits_per_level), dtype=np.float64)
        log1m2p = np.log1p(-2.0 * ps)

        def log_lik(w_arr: np.ndarray) -> np.ndarray:
            q = -0.5 * np.expm1(log1m2p[:, None] * w_arr[None, :])
            q = np.clip(q, 1e-15, 1.0 - 1e-15)
            return np.sum(
                ks[:, None] * np.log(q) + (ns[:, None] - ks[:, None]) * np.log1p(-q), axis=0
            )

        w_max = max(float(universe_size), 2.0)
        w_grid = np.geomspace(1.0, w_max, 1200)
        ll = log_lik(w_grid)
        best_i = int(np.argmax(ll))
        lo = w_grid[max(0, best_i - 2)]
        hi = w_grid[min(len(w_grid) - 1, best_i + 2)]

        invphi = (math.sqrt(5.0) - 1.0) / 2.0
        a_l, b_l = math.log(lo), math.log(hi)
        c_l = b_l - invphi * (b_l - a_l)
        d_l = a_l + invphi * (b_l - a_l)
        fc = float(log_lik(np.array([math.exp(c_l)]))[0])
        fd = float(log_lik(np.array([math.exp(d_l)]))[0])
        for _ in range(30):
            if fc < fd:
                a_l = c_l
                c_l = d_l
                fc = fd
                d_l = a_l + invphi * (b_l - a_l)
                fd = float(log_lik(np.array([math.exp(d_l)]))[0])
            else:
                b_l = d_l
                d_l = c_l
                fd = fc
                c_l = b_l - invphi * (b_l - a_l)
                fc = float(log_lik(np.array([math.exp(c_l)]))[0])
        return math.exp(0.5 * (a_l + b_l))

    @classmethod
    def query(
        cls,
        shard_a: np.ndarray,
        shard_b: np.ndarray,
        shard_c: Optional[np.ndarray] = None,
        *,
        private: bool = True,
        seed: int = 0,
        pairwise_keys: Optional[tuple[bytes, bytes, bytes]] = None,
        parallel: bool = True,
        executor: Optional[ThreadPoolExecutor] = None,
        validate_parity: bool = True,
    ) -> CardinalityResult:
        """End-to-end private ``COUNT(*)`` / ``|A cap B|`` across 3 RAID-5 shards."""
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

        sketcher = cls(seed=seed + 31)
        if executor is not None:
            fa = executor.submit(sketcher.sketch_share, mpc.z_a)
            fb = executor.submit(sketcher.sketch_share, mpc.z_b)
            fc = executor.submit(sketcher.sketch_share, mpc.z_c)
            sketches = [fa.result(), fb.result(), fc.result()]
        elif parallel:
            with ThreadPoolExecutor(max_workers=3) as pool:
                fa = pool.submit(sketcher.sketch_share, mpc.z_a)
                fb = pool.submit(sketcher.sketch_share, mpc.z_b)
                fc = pool.submit(sketcher.sketch_share, mpc.z_c)
                sketches = [fa.result(), fb.result(), fc.result()]
        else:
            sketches = [
                sketcher.sketch_share(mpc.z_a),
                sketcher.sketch_share(mpc.z_b),
                sketcher.sketch_share(mpc.z_c),
            ]
        t2 = time.perf_counter()

        comb = cls.combine(sketches)
        est = sketcher.estimate_mle(comb, universe_size=max(n, 1))
        t3 = time.perf_counter()

        return CardinalityResult(
            universe_size=n,
            estimate=est,
            inter_shard_bits=mpc.broadcast_bits,
            client_bytes_per_shard=sketcher.bytes_per_shard,
            client_bytes_total=3 * sketcher.bytes_per_shard,
            step1_mpc_ms=(t1 - t0) * 1e3,
            step2_sketch_ms=(t2 - t1) * 1e3,
            step3_mle_ms=(t3 - t2) * 1e3,
            total_ms=(t3 - t0) * 1e3,
        )
