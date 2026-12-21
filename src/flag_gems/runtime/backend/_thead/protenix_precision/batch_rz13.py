import triton
import triton.language as tl
from triton.language.extra import libdevice

from .group_rz13 import _aligned


@triton.jit
def _select(
    A,
    B,
    C,
    F,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    SA: tl.constexpr,
    SB: tl.constexpr,
    WORDS: tl.constexpr,
    LANES: tl.constexpr,
    TILE: tl.constexpr,
):
    batch = tl.program_id(1).to(tl.int64)
    begin = tl.program_id(0) * WORDS
    w = begin + tl.arange(0, WORDS)
    pitch: tl.constexpr = (N + 31) // 32
    packed = tl.load(F + batch * M * pitch + w, w < M * pitch, 0)
    residue: tl.constexpr = K % TILE
    padding: tl.constexpr = (-K) % 16
    pop = libdevice.popc(packed).to(tl.int32)
    count = tl.sum(pop, 0)
    if count > 0:
        end = tl.cumsum(pop, 0)
        lane = tl.arange(0, LANES)
        group = tl.arange(0, 16)
        for wave in range(tl.cdiv(count, LANES)):
            q = wave * LANES + lane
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
            pos = (begin + column) * 32 + bit
            r = pos // (pitch * 32)
            c = pos % (pitch * 32)
            target = r * N + c
            head = tl.full((LANES,), 0.0, tl.float32)
            for j in range(tl.cdiv(K, 16)):
                t = j * 16 + group
                k = tl.where(t < residue, t, t - padding)
                present = (t < residue) | (t >= residue + padding)
                valid = (q[:, None] < count) & present[None, :]
                x = tl.load(
                    A + batch * SA[0] + r[:, None] * SA[1] + k[None, :] * SA[2],
                    valid,
                    0.0,
                )
                y = tl.load(
                    B + batch * SB[0] + k[None, :] * SB[1] + c[:, None] * SB[2],
                    valid,
                    0.0,
                )
                head = _aligned(head, x, y)
            tl.store(C + batch * M * N + target, head, q < count)
