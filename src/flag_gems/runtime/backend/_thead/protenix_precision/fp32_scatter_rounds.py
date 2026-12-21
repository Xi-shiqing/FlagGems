"""FP32 scatter_add_ for feature-contiguous batched rows with broadcast indices."""

from collections import Counter
from contextlib import ExitStack, contextmanager
from importlib import import_module
from math import gcd
from unittest.mock import patch

import torch
import triton
import triton.language as tl


@triton.jit
def _bounds(
    IDX,
    BOUNDS,
    M: tl.constexpr,
    N: tl.constexpr,
    MAPS: tl.constexpr,
    IB: tl.constexpr,
    IR: tl.constexpr,
    TILE: tl.constexpr,
):
    b = tl.program_id(1)
    row = tl.program_id(0) * TILE + tl.arange(0, TILE)
    idx = IDX + b * IB
    ids = tl.load(idx + row * IR, row < M, -1)
    prev = tl.load(idx + (row - 1) * IR, (row > 0) & (row < M), -1)
    nxt = tl.load(idx + (row + 1) * IR, row + 1 < M, -1)
    valid = (row < M) & (ids >= 0) & (ids < N)
    if tl.sum(((row < M) & ~valid).to(tl.int32), 0) > 0:
        tl.atomic_min(BOUNDS + MAPS * 2 * N, 0, sem="relaxed")
    bounds = BOUNDS + b * 2 * N
    tl.atomic_min(bounds + ids, row, mask=valid & (prev != ids), sem="relaxed")
    tl.atomic_min(
        bounds + N + ids, M - 1 - row, mask=valid & (nxt != ids), sem="relaxed"
    )


@triton.jit
def _scatter(
    X,
    SRC,
    IDX,
    BOUNDS,
    M: tl.constexpr,
    N: tl.constexpr,
    D: tl.constexpr,
    IB: tl.constexpr,
    IR: tl.constexpr,
    BROADCAST: tl.constexpr,
    STEP: tl.constexpr,
    GCD: tl.constexpr,
    INV: tl.constexpr,
    ROUND_GROUPS: tl.constexpr,
):
    dest, cg, b = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    bounds = BOUNDS if BROADCAST else BOUNDS + b * 2 * N
    first = tl.load(bounds + dest)
    last = M - 1 - tl.load(bounds + N + dest)
    col = cg * 128 + tl.arange(0, 128)
    acc = tl.load(X + (b * N + dest) * D + col)
    if last >= first:
        units: tl.constexpr = D // 128
        phase = b * M * units + cg
        for wave in range(
            (first * units + phase) // ROUND_GROUPS,
            (last * units + phase) // ROUND_GROUPS + 1,
        ):
            lo = tl.maximum(first, (wave * ROUND_GROUPS - phase + units - 1) // units)
            hi = tl.minimum(last, ((wave + 1) * ROUND_GROUPS - 1 - phase) // units)
            for issue in tl.static_range(8):
                if ((issue - (phase % 8)) % GCD) == 0:
                    residue = (((issue + 8 - (phase % 8)) // GCD) * INV) % STEP
                    row = lo + ((residue - (lo % STEP) + STEP) % STEP)
                    while row <= hi:
                        token = tl.load(IDX + b * IB + row * IR)
                        if token == dest:
                            acc += tl.load(SRC + (b * M + row) * D + col)
                        row += STEP
    tl.store(X + (b * N + dest) * D + col, acc)


def eligible(x, dim, index, src):
    if not (
        x.ndim == src.ndim == 3
        and dim in (1, -2)
        and x.size(0) == src.size(0)
        and x.size(2) == src.size(2)
    ):
        return False
    if not (
        src.dtype == x.dtype == torch.float32
        and x.is_cuda
        and src.device == x.device == index.device
        and index.dtype == torch.long
    ):
        return False
    if not (
        index.shape == src.shape
        and index.stride(2) == 0
        and src.is_contiguous()
        and x.is_contiguous()
    ):
        return False
    if (
        min(*x.shape, *src.shape) < 1
        or x.size(0) > 65535
        or x.size(2) % 128
        or max(x.numel(), src.numel()) >= 2**29
    ):
        return False
    if (
        x.requires_grad
        or src.requires_grad
        or any(t.layout != torch.strided or t.is_neg() for t in (x, index, src))
    ):
        return False
    index_span = sum((k - 1) * v for k, v in zip(index.shape, index.stride()))
    return (
        index_span < 2**29
        and not torch._C._overlaps(x, src)
        and not torch._C._overlaps(x, index)
    )


def apply(x, dim, index, src):
    if not eligible(x, dim, index, src):
        raise ValueError("unsupported FP32 scatter layout")
    batch, m, d = src.shape
    n = x.size(1)
    maps = 1 if index.stride(0) == 0 else batch
    g = gcd(d // 128, 8)
    step = 8 // g
    inv = pow(d // 128 // g, -1, step) if step > 1 else 0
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
        _scatter[(n, d // 128, batch)](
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
            step,
            g,
            inv,
            132 * 16 * 8,
            num_warps=4,
            num_stages=1,
            enable_fp_fusion=False,
        )
    return x


@contextmanager
def install():
    ops = import_module("flag_gems.ops.scatter_add")
    counts = Counter()

    def select(old):
        def run(x, dim, index, src):
            if not eligible(x, dim, index, src):
                return old(x, dim, index, src)
            counts[(tuple(src.shape), x.size(1))] += 1
            return apply(x, dim, index, src)

        return run

    with ExitStack() as st:
        for n in (
            "scatter_add_0",
            "scatter_add_1",
            "_scatter_add_sorted_dim0_deterministic",
        ):
            st.enter_context(patch.object(ops, n, select(getattr(ops, n))))
        yield counts
