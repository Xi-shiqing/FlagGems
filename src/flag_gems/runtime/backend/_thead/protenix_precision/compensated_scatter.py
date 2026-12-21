"""Compensated FP32 scatter addition over feature-contiguous batched rows."""

from collections import Counter
from contextlib import ExitStack, contextmanager
from importlib import import_module
from unittest.mock import patch

import torch
import triton
import triton.language as tl

from .fp32_scatter_rounds import _bounds, eligible


@triton.jit
def _sum_rows(
    X,
    SRC,
    IDX,
    BOUNDS,
    M: tl.constexpr,
    N: tl.constexpr,
    D: tl.constexpr,
    BATCH_STRIDE: tl.constexpr,
    ROW_STRIDE: tl.constexpr,
    SHARED: tl.constexpr,
):
    dest = tl.program_id(0)
    col = tl.program_id(1) * 128 + tl.arange(0, 128)
    batch = tl.program_id(2)
    bounds = BOUNDS if SHARED else BOUNDS + batch * 2 * N
    first = tl.load(bounds + dest)
    last = M - 1 - tl.load(bounds + N + dest)
    if first <= last:
        address = X + (batch * N + dest) * D + col
        total = tl.load(address)
        correction = tl.full((128,), 0, tl.float32)
        for row in range(first, last + 1):
            if tl.load(IDX + batch * BATCH_STRIDE + row * ROW_STRIDE) == dest:
                term = tl.load(SRC + (batch * M + row) * D + col)
                updated = total + term
                # FastTwoSum with the larger-magnitude operand first computes
                # the low part discarded by this addition.
                larger = tl.abs(total) >= tl.abs(term)
                large = tl.where(larger, total, term)
                small = tl.where(larger, term, total)
                residual = (large - updated) + small
                correction = tl.where(
                    tl.abs(updated) < float("inf"), correction + residual, 0.0
                )
                total = updated
        tl.store(address, total + correction)


def apply(x, dim, index, src):
    if not eligible(x, dim, index, src):
        raise ValueError("unsupported scatter layout")
    batch, m, d = src.shape
    n = x.size(1)
    maps = 1 if index.stride(0) == 0 else batch
    with torch.cuda.device(x.device):
        bounds = torch.full((maps * 2 * n + 1,), m, dtype=torch.int32, device=x.device)
        _bounds[(triton.cdiv(m, 256), maps)](
            index,
            bounds,
            m,
            n,
            maps,
            index.stride(0),
            index.stride(1),
            256,
            num_warps=4,
        )
        torch._assert_async(bounds[-1], "scatter index out of bounds")
        _sum_rows[(n, d // 128, batch)](
            x,
            src,
            index,
            bounds,
            m,
            n,
            d,
            index.stride(0),
            index.stride(1),
            maps == 1,
            num_warps=4,
            num_stages=1,
            enable_fp_fusion=False,
        )
    return x


@contextmanager
def install():
    module = import_module("flag_gems.ops.scatter_add")
    hits = Counter()

    def select(original):
        def scatter(x, dim, index, src):
            if not eligible(x, dim, index, src):
                return original(x, dim, index, src)
            hits[(tuple(src.shape), x.size(1))] += 1
            return apply(x, dim, index, src)

        return scatter

    with ExitStack() as stack:
        for name in (
            "scatter_add_0",
            "scatter_add_1",
            "_scatter_add_sorted_dim0_deterministic",
        ):
            stack.enter_context(
                patch.object(module, name, select(getattr(module, name)))
            )
        yield hits
