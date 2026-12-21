"""BF16 scatter addition in thread-iteration order for feature-contiguous rows."""

from collections import Counter
from contextlib import ExitStack, contextmanager
from importlib import import_module
from math import gcd
from unittest.mock import patch

import torch
import triton
import triton.language as tl


@triton.jit
def _find_bounds(
    IDX,
    BOUNDS,
    M: tl.constexpr,
    N: tl.constexpr,
    STRIDE: tl.constexpr,
    TILE: tl.constexpr,
):
    row = tl.program_id(0) * TILE + tl.arange(0, TILE)
    ids = tl.load(IDX + row * STRIDE, row < M, -1)
    prev = tl.load(IDX + (row - 1) * STRIDE, (row > 0) & (row < M), -1)
    nxt = tl.load(IDX + (row + 1) * STRIDE, row + 1 < M, -1)
    valid = (row < M) & (ids >= 0) & (ids < N)
    # M is the sentinel for both vectors. Only the endpoints of each run issue atomics.
    tl.atomic_min(BOUNDS + ids, row, mask=valid & (prev != ids), sem="relaxed")
    tl.atomic_min(
        BOUNDS + N + ids, M - 1 - row, mask=valid & (nxt != ids), sem="relaxed"
    )


@triton.jit
def _scatter(
    X,
    IDX,
    SRC,
    BOUNDS,
    M: tl.constexpr,
    N: tl.constexpr,
    D: tl.constexpr,
    IDX_STRIDE: tl.constexpr,
    ROUND_GROUPS: tl.constexpr,
    STEP: tl.constexpr,
    GCD: tl.constexpr,
    INV: tl.constexpr,
):
    dest = tl.program_id(0)
    cg = tl.program_id(1)
    col = cg * 128 + tl.arange(0, 128)
    first = tl.load(BOUNDS + dest)
    last = M - 1 - tl.load(BOUNDS + N + dest)
    acc = tl.load(X + dest * D + col).to(tl.float32)
    if last >= first:
        # Each reference block issues eight consecutive groups of 128 lanes.
        # For a fixed channel, the group is (row * (D / 128) + cg) modulo eight.
        units: tl.constexpr = D // 128
        first_wave = (first * units + cg) // ROUND_GROUPS
        last_wave = (last * units + cg) // ROUND_GROUPS
        for wave in range(first_wave, last_wave + 1):
            lo = tl.maximum(first, (wave * ROUND_GROUPS - cg + units - 1) // units)
            hi = tl.minimum(last, ((wave + 1) * ROUND_GROUPS - 1 - cg) // units)
            for issue in tl.static_range(8):
                if ((issue - cg) % GCD) == 0:
                    # Visit ties in descending block order. General scatter inputs can
                    # interleave destination indices, so recheck the index before adding.
                    residue = (((issue + 8 - (cg % 8)) // GCD) * INV) % STEP
                    row = hi - ((hi - residue + 8) % STEP)
                    while row >= lo:
                        idx = tl.load(IDX + row * IDX_STRIDE)
                        if idx == dest:
                            src = tl.load(SRC + row * D + col)
                            acc = (
                                (acc + src.to(tl.float32))
                                .to(tl.bfloat16)
                                .to(tl.float32)
                            )
                        row -= STEP
    tl.store(X + dest * D + col, acc)


def eligible(x, dim, index, src):
    if not (
        x.ndim == src.ndim == 2
        and dim in (-2, 0)
        and x.size(1) == src.size(1)
        and index.shape == src.shape
    ):
        return False
    if not (
        x.device == src.device == index.device
        and x.is_cuda
        and x.dtype == src.dtype == torch.bfloat16
        and index.dtype == torch.int64
    ):
        return False
    if not (
        x.is_contiguous()
        and src.is_contiguous()
        and index.stride(1) == 0
        and min(*x.shape, *src.shape) > 0
    ):
        return False
    if (
        x.requires_grad
        or src.requires_grad
        or any(t.layout != torch.strided or t.is_neg() for t in (src, x, index))
    ):
        return False
    if torch._C._overlaps(x, src) or torch._C._overlaps(x, index):
        return False
    return (
        src.size(1) % 128 == 0
        and max(src.numel(), x.numel(), (src.size(0) - 1) * index.stride(0)) < 2**29
    )


def apply(x, dim, index, src):
    if not eligible(x, dim, index, src):
        raise ValueError("Unsupported feature layout")
    # Reference kernel: 128 threads, 32 registers/thread, no shared memory.
    # 132 H100 SMs * min(2048/128, 65536/(128*32)) blocks * eight issue rounds.
    round_groups = 132 * 16 * 8
    m, d = src.shape
    units = d // 128
    common = gcd(units, 8)
    step = 8 // common
    inv = pow(units // common, -1, step) if step > 1 else 0
    with torch.cuda.device(x.device):
        n = x.size(0)
        ids = index[:, 0]
        torch._assert_async(
            torch.all((ids >= 0) & (ids < n)), "scatter index out of bounds"
        )
        bounds = torch.full((2 * n,), m, dtype=torch.int32, device=x.device)
        _find_bounds[(triton.cdiv(m, 256),)](
            index, bounds, m, n, index.stride(0), 256, num_warps=4
        )
        _scatter[(n, units)](
            x,
            index,
            src,
            bounds,
            m,
            n,
            d,
            index.stride(0),
            round_groups,
            step,
            common,
            inv,
            num_warps=4,
            num_stages=1,
            enable_fp_fusion=False,
        )
    return x


@contextmanager
def install():
    mod = import_module("flag_gems.ops.scatter_add")
    hits = Counter()

    def select(old):
        def fn(x, dim, index, src):
            if not eligible(x, dim, index, src):
                return old(x, dim, index, src)
            hits[(tuple(src.shape), x.size(0))] += 1
            return apply(x, dim, index, src)

        return fn

    with ExitStack() as st:
        for n in (
            "scatter_add_0",
            "scatter_add_1",
            "_scatter_add_sorted_dim0_deterministic",
        ):
            st.enter_context(patch.object(mod, n, select(getattr(mod, n))))
        yield hits
