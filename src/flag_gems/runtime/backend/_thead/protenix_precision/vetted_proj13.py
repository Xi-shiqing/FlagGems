import triton
import triton.language as tl
from triton.language.extra import libdevice

from .group_rz13 import _aligned
from .vetted_group13 import regular


@triton.jit
def _repair_bits(
    A,
    B,
    C,
    BITS,
    BAD,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    LANES: tl.constexpr,
):
    # Treat each word as a sorted set of up to 32 indices. Find the word
    # containing each requested rank, then descend its five bit partitions.
    begin = tl.program_id(0) * BLOCK
    word = tl.arange(0, BLOCK // 32)
    packed = tl.load(BITS + begin // 32 + word, begin + 32 * word < M * N, 0)
    pop = libdevice.popc(packed).to(tl.int32)
    count = tl.sum(pop, 0)
    if count > 0:
        fallback = tl.load(BAD) != 0
        end = tl.cumsum(pop, 0)
        lane = tl.arange(0, LANES)
        k = tl.arange(0, 16)
        for batch in range(tl.cdiv(count, LANES)):
            q = batch * LANES + lane
            loc = tl.minimum(q, count - 1)
            column = tl.sum((end[None, :] <= loc[:, None]).to(tl.int32), 1)
            rank = loc - tl.gather(end - pop, column, 0)
            b = tl.gather(packed, column, 0).to(tl.uint32)
            bit = tl.full((LANES,), 0, tl.int32)
            for shift in tl.static_range(4, -1, -1):
                n = 1 << shift
                low = b & ((1 << n) - 1)
                amount = libdevice.popc(low.to(tl.int32)).to(tl.int32)
                skip = rank >= amount
                bit += tl.where(skip, n, 0)
                b = tl.where(skip, b >> n, low).to(tl.uint32)
                rank -= tl.where(skip, amount, 0)
            pos = begin + column * 32 + bit
            acc = tl.full((LANES,), 0.0, tl.float32)
            if fallback:
                for group in range(K // 16):
                    t = group * 16 + k
                    x = tl.load(
                        A + (pos // N)[:, None] * K + t[None, :],
                        q[:, None] < count,
                        0.0,
                    )
                    y = tl.load(
                        B + (pos % N)[:, None] * K + t[None, :], q[:, None] < count, 0.0
                    )
                    acc = _aligned(acc, x, y)
            else:
                for group in range(K // 16):
                    t = group * 16 + k
                    x = tl.load(
                        A + (pos // N)[:, None] * K + t[None, :],
                        q[:, None] < count,
                        0.0,
                    )
                    y = tl.load(
                        B + (pos % N)[:, None] * K + t[None, :], q[:, None] < count, 0.0
                    )
                    acc = regular(acc, x, y)
            tl.store(C + pos, acc, q < count)
