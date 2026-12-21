"""Batched odd-width reductions. Recompute only BF16 midpoint intervals, in groups of eight."""

from collections import Counter
from contextlib import ExitStack, contextmanager
from importlib import import_module
from unittest.mock import patch

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from . import fulltile_screen13
from .irregular_gemm19 import _eight
from .odd_large12 import eligible
from .scaled_product_group import _aligned
from .vetted_group13 import check_range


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
    REGULAR: tl.constexpr,
):
    if (tl.load(BAD) == 0) != REGULAR:
        return
    batch = tl.program_id(1).to(tl.int64)
    begin = tl.program_id(0) * WORDS
    w = begin + tl.arange(0, WORDS)
    pitch: tl.constexpr = (N + 31) // 32
    packed = tl.load(F + batch * M * pitch + w, w < M * pitch, 0)
    residue: tl.constexpr = K % TILE
    padding: tl.constexpr = (-K) % 8
    pop = libdevice.popc(packed).to(tl.int32)
    count = tl.sum(pop, 0)
    if count > 0:
        end = tl.cumsum(pop, 0)
        lane = tl.arange(0, LANES)
        group = tl.arange(0, 8)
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
            for j in range(tl.cdiv(K, 8)):
                t = j * 8 + group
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
                if REGULAR:
                    head = _eight(head, x, y)
                else:
                    head = _aligned(head, x, y)
            tl.store(C + batch * M * N + target, head, q < count)


def compute(a, b, out, words=8, lanes=16, depth=32, screen=None):
    batch, m, k = a.shape
    n = b.shape[2]
    assert k % 2 and 64 <= k <= 1024 and 0 < batch <= 65535
    with torch.cuda.device(a.device):
        bad = torch.zeros(1, device=a.device, dtype=torch.int32)
        pitch = triton.cdiv(n, 32)
        flags = torch.empty((batch, m, pitch), device=a.device, dtype=torch.int32)
        if screen is None:
            screen = fulltile_screen13._screen
        screen[(triton.cdiv(m, 32), triton.cdiv(n, 64), batch)](
            a,
            b,
            out,
            flags,
            m,
            n,
            k,
            a.stride(),
            b.stride(),
            32,
            64,
            32,
            num_warps=4,
            num_stages=2,
            enable_fp_fusion=False,
        )
        left = a.contiguous()
        right = b.mT.contiguous().mT
        for x in (left, right):
            check_range[(triton.cdiv(x.numel(), 4096),)](
                x, bad, x.numel(), 4096, num_warps=4
            )
        for regular in (True, False):
            _select[(triton.cdiv(m * pitch, words), batch)](
                left,
                right,
                out,
                flags,
                bad,
                m,
                n,
                k,
                left.stride(),
                right.stride(),
                words,
                lanes,
                depth,
                regular,
                num_warps=1,
                num_stages=1,
                enable_fp_fusion=False,
            )
    return out


def product(a, b, out, **kw):
    batch, m, k = a.shape
    n = b.shape[2]
    step = max(1, (64 * 1024**2) // (2 * k * (m + n) + 4 * m * ((n + 31) // 32)))
    for start in range(0, batch, step):
        s = slice(start, min(batch, start + step))
        compute(a[s], b[s], out[s], **kw)
    return out


@contextmanager
def install(limit=None, **config):
    backend = import_module("flag_gems.runtime.backend._thead.ops.bmm_interleaved")
    hits = Counter()

    def wrap(original):
        def dispatch(a, b, out, kernel, **kw):
            if (
                kw.get("bias") is not None
                or kw.get("alpha", 1) != 1
                or kw.get("beta", 0) != 0
                or not eligible(a, b, out)
            ):
                return original(a, b, out, kernel, **kw)
            batch, m, k = a.shape
            n = b.size(2)
            if limit and not limit(a, b, out):
                return original(a, b, out, kernel, **kw)
            product(a, b, out, **config)
            hits[(batch, m, k, n, tuple(a.stride()), tuple(b.stride()))] += 1
            return out

        return dispatch

    with ExitStack() as stack:
        for n in ("try_dense_transposed_bf16_bmm", "try_interleaved_bf16_bmm"):
            stack.enter_context(patch.object(backend, n, wrap(getattr(backend, n))))
        yield hits
