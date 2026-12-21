"""Expanding BF16 projections. Recompute ambiguous rounding cells with aligned integer products."""

import sys
from collections import Counter
from contextlib import ExitStack, contextmanager
from importlib import import_module
from unittest.mock import patch

import torch
import triton
import triton.language as tl

from .narrow_projection_bf16 import _project
from .packed_group_bits import _aligned


@triton.jit
def _repair(
    A,
    B,
    C,
    BITS,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    LANES: tl.constexpr,
):
    begin = tl.program_id(0) * BLOCK
    ix = tl.arange(0, BLOCK)
    words = tl.load(BITS + (begin + ix) // 32, begin + ix < M * N, 0).to(tl.uint32)
    live = (words >> (ix % 32).to(tl.uint32)) & 1
    count = tl.sum(live.to(tl.int32), 0)
    if count > 0:
        indices = tl.sort(tl.where(live != 0, ix, BLOCK), descending=False)
        lane = tl.arange(0, LANES)
        k = tl.arange(0, 16)
        for batch in range(tl.cdiv(count, LANES)):
            q = batch * LANES + lane
            pos = begin + tl.gather(indices, q, 0)
            acc = tl.full((LANES,), 0.0, tl.float32)
            for group in range(K // 16):
                t = group * 16 + k
                x = tl.load(
                    A + (pos // N)[:, None] * K + t[None, :], q[:, None] < count, 0.0
                )
                y = tl.load(
                    B + (pos % N)[:, None] * K + t[None, :], q[:, None] < count, 0.0
                )
                acc = _aligned(acc, x, y)
            tl.store(C + pos, acc, q < count)


def eligible(a, b, c):
    if (
        torch.is_grad_enabled()
        or torch.autograd.forward_ad._current_level >= 0
        or torch._C._are_functorch_transforms_active()
    ):
        return False
    if any(
        t.ndim != 2
        or t.layout != torch.strided
        or not t.is_cuda
        or t.dtype != torch.bfloat16
        or t.is_neg()
        or t.has_names()
        for t in (a, b, c)
    ):
        return False
    m, k = a.shape
    n = b.size(1)
    return (
        a.device == b.device == c.device
        and k % 16 == 0
        and 256 < k <= 1024
        and n > k
        and n % 32 == 0
        and b.size(0) == k
        and c.shape == (m, n)
        and m > 0
        and max(m * n, m * k, n * k) < 2**31
        and a.is_contiguous()
        and b.T.is_contiguous()
        and c.is_contiguous()
        and not any(torch._C._overlaps(c, t) for t in (a, b))
    )


@contextmanager
def install():
    hits = Counter()

    def adapt(old):
        def call(a, b, c, *args, **kw):
            if (
                kw
                or not eligible(a, b, c)
                or (args and args != (a.size(0), b.size(1), a.size(1)))
            ):
                return old(a, b, c, *args, **kw)
            m, k = a.shape
            n = b.size(1)
            # Each flag word represents 32 output channels. Bound workspace for tall matrices.
            slab = max(1, (8 * 1024**2) // (n // 8))
            for start in range(0, m, slab):
                rows = min(slab, m - start)
                x = a[start : start + rows]
                y = c[start : start + rows]
                flags = torch.empty((rows, n // 32), dtype=torch.int32, device=a.device)
                _project[(triton.cdiv(rows, 32), triton.cdiv(n, 64))](
                    x,
                    b,
                    y,
                    flags,
                    rows,
                    n,
                    k,
                    32,
                    64,
                    32,
                    num_warps=4,
                    num_stages=2,
                    enable_fp_fusion=False,
                )
                _repair[(triton.cdiv(rows * n, 256),)](
                    x,
                    b,
                    y,
                    flags,
                    rows,
                    n,
                    k,
                    256,
                    16,
                    num_warps=4,
                    num_stages=1,
                    enable_fp_fusion=False,
                )
            hits[(m, n, k)] += 1
            return c

        return call

    generic = import_module("flag_gems.ops.mm")
    mods = {
        m
        for m in tuple(sys.modules.values())
        if str(getattr(m, "__file__", "")).endswith("/_thead/ops/mm.py")
        and hasattr(m, "_dispatch_ppu_mm")
    }
    with ExitStack() as stack:
        for mod, name in [(generic, "general_mm")] + [
            (m, "_dispatch_ppu_mm") for m in mods
        ]:
            stack.enter_context(patch.object(mod, name, adapt(getattr(mod, name))))
        yield hits
