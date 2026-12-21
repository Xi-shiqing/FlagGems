"""Select interleaved BF16 corrections by extra active prefix additions.

The screen computes one FP32 merge per 32 products. The emulator uses
a carry after each octet. Use the same relative budget as carrylimit20,
charging only the extra possible nonempty merges inside each slab.
This is a dispatch heuristic. Midpoint bands and the full octet emulation
are unchanged. Ordinary and square products keep their existing route.
"""

from contextlib import contextmanager
from unittest.mock import patch

import triton
import triton.language as tl

from . import broad_product19, odd_stream19
from .carrylimit20 import extra_check
from .tileroute20 import bind as original_bind


def could_exceed(k):
    return k > 0 and extra_check((k + 7) // 8 - (k + 31) // 32, 1)


@triton.jit
def _screen(
    A,
    B,
    C,
    F,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    SA: tl.constexpr,
    SB: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    batch = tl.program_id(2).to(tl.int64)
    row = tl.program_id(0) * BM + tl.arange(0, BM)
    col = tl.program_id(1) * BN + tl.arange(0, BN)
    lane = tl.arange(0, BK)
    tl.static_assert(BK == 32)
    extra = tl.zeros((BM, BN), tl.int32)
    acc = tl.full((BM, BN), 0.0, tl.float32)
    radius = tl.full((BM, BN), 0.0, tl.float32)
    total = tl.full((BM, BN), 0.0, tl.float32)
    # First consume the leading residue, using one full block
    # when the reduction length is divisible by the tile size.
    first: tl.constexpr = ((K - 1) % BK) + 1
    for block in range(tl.cdiv(K, BK)):
        k = tl.where(block == 0, lane, first + (block - 1) * BK + lane)
        live = (block != 0) | (lane < first)
        x = tl.load(
            A + batch * SA[0] + row[:, None] * SA[1] + k[None, :] * SA[2],
            (row[:, None] < M) & live[None, :],
            0.0,
        )
        y = tl.load(
            B + batch * SB[0] + k[:, None] * SB[1] + col[None, :] * SB[2],
            live[:, None] & (col[None, :] < N),
            0.0,
        )
        # In a 32-wide slab there is already one prefix merge. Only
        # additional active subgroups can add internal prefix merges.
        # A live octet needs contributions on both sides. The smaller
        # support count is an upper bound even under disjoint sparsity.
        left = tl.reshape(x != 0, (BM, BK // 8, 8)).to(tl.int32)
        right = tl.reshape(y != 0, (BK // 8, 8, BN)).to(tl.int32)
        left_count = tl.sum(tl.max(left, 2), 1)
        r = tl.sum(tl.max(right, 1), 0)
        extra += tl.maximum(0, tl.minimum(left_count[:, None], r[None, :]) - 1)
        part = tl.dot(x, y)
        mass = tl.dot(tl.abs(x), tl.abs(y))
        # Bound individual carries using this tile's own mass and the arriving
        # prefix. Using the full reduction's mass for each carry overcounts
        # later products and broadens the correction region under cancellation.
        radius += (4 * tl.cdiv(BK, 8) + 6) * (tl.abs(acc) + mass)
        total += mass
        acc = acc + part
    value = tl.abs(acc)
    top = value.to(tl.uint32, bitcast=True) >> 16
    above = ((top << 16) | 0x8000).to(tl.float32, bitcast=True)
    below = ((tl.maximum(top, 1) - 1) << 16 | 0x8000).to(tl.float32, bitcast=True)
    distance = tl.minimum(tl.abs(value - above), tl.abs(value - below))
    band = tl.minimum(radius, total * ((2 * tl.cdiv(K, 8) + 16))) * (
        1.1920928955078125e-7 * 1.001
    )
    need = (
        (extra * (1 << 10) > (1 << (24 - 8)))
        & (total > 0.0)
        & (distance <= band)
        & (col[None, :] < N)
    )
    tl.store(
        C + (batch * M + row[:, None]) * N + col[None, :],
        acc,
        (row[:, None] < M) & (col[None, :] < N),
    )
    mask = tl.sum(
        tl.reshape(need, (BM, BN // 32, 32)).to(tl.uint32)
        << tl.arange(0, 32)[None, None, :],
        2,
    )
    word = tl.program_id(1) * (BN // 32) + tl.arange(0, BN // 32)
    tl.store(
        F + (batch * M + row[:, None]) * tl.cdiv(N, 32) + word[None, :],
        mask,
        (row[:, None] < M) & (word[None, :] < tl.cdiv(N, 32)),
    )


@contextmanager
def install(probe=None):
    def test(a, b, out):
        return broad_product19.layout(a, b, out) and could_exceed(a.size(2))

    with odd_stream19.install(
        limit=test, words=16, lanes=16, depth=32, screen=_screen
    ) as counts:
        yield counts


def bind(st, bf, floating):
    st.enter_context(patch.object(broad_product19, "install", install))
    return original_bind(st, bf, floating)
