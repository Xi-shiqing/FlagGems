"""Experimental PPU BF16 matmul for unaligned reduction tails."""

import sys
from collections import Counter
from contextlib import ExitStack, contextmanager
from importlib import import_module
from unittest.mock import patch

import torch
import triton
import triton.language as tl


@triton.jit
def _sum_groups(
    A,
    B,
    C,
    N: tl.constexpr,
    K: tl.constexpr,
    SA: tl.constexpr,
    SB: tl.constexpr,
    SC: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    lane = tl.arange(0, 8)
    acc = tl.full((BLOCK,), 0, tl.float32)
    for q in range(tl.cdiv(K, 8)):
        k = q * 8 + lane
        a = tl.load(A + row * SA + k, k < K, 0.0).to(tl.float64)
        b = tl.load(
            B + col[:, None] * SB + k[None, :],
            (col[:, None] < N) & (k[None, :] < K),
            0.0,
        ).to(tl.float64)
        exact = acc.to(tl.float64) + tl.sum(b * a[None, :], 1)
        nearest = exact.to(tl.float32)
        over = tl.abs(nearest.to(tl.float64)) > tl.abs(exact)
        acc = (nearest.to(tl.uint32, bitcast=True) - over.to(tl.uint32)).to(
            tl.float32, bitcast=True
        )
    tl.store(C + row * SC + col, acc, col < N)


def eligible(a, b, c):
    if (
        a.ndim != 2
        or b.ndim != 2
        or c.ndim != 2
        or a.dtype != torch.bfloat16
        or b.dtype != a.dtype
        or c.dtype != a.dtype
    ):
        return False
    m, k = a.shape
    return (
        a.is_cuda
        and a.device == b.device == c.device
        and a.is_contiguous()
        and b.stride(0) == 1
        and b.stride(1) >= k
        and c.is_contiguous()
        and 8 <= k <= 1024
        and k % 8 != 0
        and b.size(0) == k
        and c.shape == (m, b.size(1))
        and min(m, b.size(1)) > 0
        and max(m * k, b.size(1) * b.stride(1), m * b.size(1)) < 2**31
    )


@contextmanager
def install():
    counts = Counter()

    def route(old):
        def call(a, b, c, *args, **kw):
            if eligible(a, b, c):
                m, k = a.shape
                n = b.size(1)
                _sum_groups[(m, triton.cdiv(n, 32))](
                    a,
                    b,
                    c,
                    n,
                    k,
                    a.stride(0),
                    b.stride(1),
                    c.stride(0),
                    32,
                    num_warps=4,
                    num_stages=1,
                    enable_fp_fusion=False,
                )
                counts[(m, n, k)] += 1
                return c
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
        yield counts
