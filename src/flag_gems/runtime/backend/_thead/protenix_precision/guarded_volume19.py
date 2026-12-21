"""Use the original path below 2**27 products per dispatch.
Guard BF16 operand ranges once per buffer before refining 16-term groups.
Preserve the original screening condition, order, layouts and edge handling.
"""

from collections import Counter
from contextlib import contextmanager
from unittest.mock import patch

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from .group_rz13 import _aligned
from .row_shift13 import regular
from .vetted_group13 import check_range
from .warp_mask13 import Select


@triton.jit
def _select(
    A,
    B,
    C,
    F,
    BAD,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    SA: tl.constexpr,
    SB: tl.constexpr,
    WORDS: tl.constexpr,
    LANES: tl.constexpr,
    TILE: tl.constexpr,
    FAST: tl.constexpr,
):
    if (tl.load(BAD) == 0) != FAST:
        return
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
                if FAST:
                    head = regular(head, x, y)
                else:
                    head = _aligned(head, x, y)
            tl.store(C + batch * M * N + target, head, q < count)


class Guarded:
    def __init__(self, words=32, lanes=16):
        self.delegate = Select()
        self.words = words
        self.lanes = lanes
        self.hits = Counter()

    def __getitem__(self, grid):
        def kernel(a, b, c, f, m, n, k, sa, sb, page, lanes, group, tile, **kw):
            batch = int(a.size(0))
            if (
                batch * m * n * k < 2**27
                or (group, page, lanes) != (16, 256, 16)
                or grid != (triton.cdiv(m * n, page), batch)
                or k % 32 == 0
                or not (a.is_contiguous() and b.mT.is_contiguous())
                or any(t.dtype != torch.bfloat16 for t in (a, b, c))
            ):
                return self.delegate[grid](
                    a, b, c, f, m, n, k, sa, sb, page, lanes, group, tile, **kw
                )
            words = self.words
            self.hits[(batch, m, n, k, tile, words, self.lanes)] += 1
            bad = torch.zeros(1, device=a.device, dtype=torch.int32)
            for x in (a, b):
                check_range[(triton.cdiv(x.numel(), 4096),)](
                    x, bad, x.numel(), 4096, num_warps=4
                )
            launch = (triton.cdiv(m * triton.cdiv(n, 32), words), batch)
            kw["num_warps"] = 1
            for fast in (True, False):
                _select[launch](
                    a,
                    b,
                    c,
                    f,
                    bad,
                    m,
                    n,
                    k,
                    sa,
                    sb,
                    words,
                    self.lanes,
                    tile,
                    fast,
                    **kw,
                )

        return kernel


@contextmanager
def install(**options):
    from . import incoming_rz13, outgoing_rz13

    checked = Guarded(**options)
    with (
        patch.object(incoming_rz13, "_repair_scaled", checked),
        patch.object(outgoing_rz13, "_repair_scaled", checked),
    ):
        yield checked.hits
