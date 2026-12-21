"""Use tensor-core BF16 MM, revisit outputs near a BF16 rounding midpoint."""

import sys
from collections import Counter
from contextlib import ExitStack, contextmanager
from importlib import import_module
from unittest.mock import patch

import torch
import triton
import triton.language as tl


@triton.jit
def _fast(
    A,
    B,
    C,
    R,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    SA: tl.constexpr,
    SB: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    row = tl.program_id(0) * BM + tl.arange(0, BM)
    col = tl.program_id(1) * BN + tl.arange(0, BN)
    lane = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0, tl.float32)
    absolute = tl.full((BM, BN), 0, tl.float32)
    for p in range(tl.cdiv(K, BK)):
        k = p * BK + lane
        a = tl.load(
            A + row[:, None] * SA + k[None, :],
            (row[:, None] < M) & (k[None, :] < K),
            0.0,
        )
        b = tl.load(
            B + col[:, None] * SB + k[None, :],
            (col[:, None] < N) & (k[None, :] < K),
            0.0,
        )
        acc = tl.dot(a, tl.trans(b), acc)
        absolute = tl.dot(tl.abs(a), tl.trans(tl.abs(b)), absolute)
    mag = tl.abs(acc)
    bits = mag.to(tl.uint32, bitcast=True)
    middle = ((bits & 0xFFFF0000) | 0x8000).to(tl.float32, bitcast=True)
    changed = tl.abs(middle - mag) <= absolute * (
        (2 * tl.cdiv(K, 8) + 8) * 1.1920928955078125e-7
    )
    offset = row[:, None] * N + col[None, :]
    valid = (row[:, None] < M) & (col[None, :] < N)
    tl.store(C + offset, acc, valid)
    tl.store(R + offset, changed.to(tl.uint8), valid)


@triton.jit
def _fix(
    A,
    B,
    C,
    R,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    SA: tl.constexpr,
    SB: tl.constexpr,
    BATCH: tl.constexpr,
):
    i = tl.program_id(0) * BATCH + tl.arange(0, BATCH)
    take = tl.load(R + i, i < M * N, 0) != 0
    if tl.sum(take.to(tl.int32), 0) > 0:
        row = i // N
        col = i % N
        d = tl.arange(0, 8)
        acc = tl.full((BATCH,), 0, tl.float32)
        for p in range(tl.cdiv(K, 8)):
            k = p * 8 + d
            mask = take[:, None] & (k[None, :] < K)
            a = tl.load(A + row[:, None] * SA + k[None, :], mask, 0.0).to(tl.float64)
            b = tl.load(B + col[:, None] * SB + k[None, :], mask, 0.0).to(tl.float64)
            y = acc.to(tl.float64) + tl.sum(a * b, 1)
            near = y.to(tl.float32)
            over = tl.abs(near.to(tl.float64)) > tl.abs(y)
            acc = (near.to(tl.uint32, bitcast=True) - over.to(tl.uint32)).to(
                tl.float32, bitcast=True
            )
        tl.store(C + i, acc, take)


def eligible(a, b, c):
    if (
        not a.is_cuda
        or a.ndim != 2
        or b.ndim != 2
        or c.ndim != 2
        or a.dtype != torch.bfloat16
        or a.dtype != b.dtype
        or c.dtype != a.dtype
    ):
        return False
    m, k = a.shape
    n = b.size(1)
    # Compact projections: cap temporary bytes and serial group count separately.
    return (
        b.size(0) == k
        and 0 < m
        and 16 <= n
        and 16 <= k <= 1024
        and m * n <= 1 << 20
        and a.device == b.device == c.device
        and a.is_contiguous()
        and b.stride(0) == 1
        and b.stride(1) >= k
        and c.is_contiguous()
        and c.shape == (m, n)
        and max(m * k, n * b.stride(1)) < 2**31
    )


def compute(a, b, c):
    m, k = a.shape
    n = b.size(1)
    flags = torch.empty((m, n), device=a.device, dtype=torch.uint8)
    _fast[(triton.cdiv(m, 32), triton.cdiv(n, 64))](
        a,
        b,
        c,
        flags,
        m,
        n,
        k,
        a.stride(0),
        b.stride(1),
        32,
        64,
        32,
        num_warps=4,
        num_stages=2,
        enable_fp_fusion=False,
    )
    _fix[(triton.cdiv(m * n, 16),)](
        a,
        b,
        c,
        flags,
        m,
        n,
        k,
        a.stride(0),
        b.stride(1),
        16,
        num_warps=4,
        num_stages=1,
        enable_fp_fusion=False,
    )
    return c


@contextmanager
def install():
    hits = Counter()

    def route(old):
        def call(a, b, c, *args, **kw):
            if eligible(a, b, c):
                result = compute(a, b, c)
                hits[(a.size(0), a.size(1), b.size(1))] += 1
                return result
            return old(a, b, c, *args, **kw)

        return call

    generic = import_module("flag_gems.ops.mm")
    modules = {
        m
        for m in tuple(sys.modules.values())
        if str(getattr(m, "__file__", "")).endswith("/_thead/ops/mm.py")
        and hasattr(m, "_dispatch_ppu_mm")
    }
    with ExitStack() as stack:
        for mod, key in [(generic, "general_mm")] + [
            (m, "_dispatch_ppu_mm") for m in modules
        ]:
            stack.enter_context(patch.object(mod, key, route(getattr(mod, key))))
        yield hits
