"""Re-evaluate BF16 roundoff-sensitive outputs with a partitioned FP32 accumulation."""

import sys
from collections import Counter
from contextlib import ExitStack, contextmanager
from importlib import import_module
from unittest.mock import patch

import torch
import triton
import triton.language as tl

from .midpoint_mm import _fast


@triton.jit
def _correct(
    A,
    B,
    C,
    FLAG,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    SA: tl.constexpr,
    SB: tl.constexpr,
    PART: tl.constexpr,
    WIDTH: tl.constexpr,
    ROWS: tl.constexpr,
):
    ids = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    select = tl.load(FLAG + ids, ids < M * N, 0) != 0
    if tl.sum(select.to(tl.int32), 0) > 0:
        row = ids // N
        col = ids % N
        lanes = tl.arange(0, WIDTH)
        total = tl.full((ROWS,), 0, tl.float32)
        for part in range(tl.cdiv(K, PART)):
            start = part * PART
            length = tl.minimum(PART, K - start)
            pad = (WIDTH - length % WIDTH) % WIDTH
            acc = tl.full((ROWS,), 0.0, tl.float32)
            for g in range(tl.cdiv(length, WIDTH)):
                k = start + g * WIDTH + lanes - pad
                live = (
                    select[:, None]
                    & (k[None, :] >= start)
                    & (k[None, :] < start + length)
                )
                a = tl.load(A + row[:, None] * SA + k[None, :], live, 0.0).to(
                    tl.float64
                )
                b = tl.load(B + col[:, None] * SB + k[None, :], live, 0.0).to(
                    tl.float64
                )
                product = a * b
                prev = acc.to(tl.float64)
                mag = tl.maximum(tl.abs(prev), tl.max(tl.abs(product), 1))
                exponent = (mag.to(tl.uint64, bitcast=True) >> 52).to(tl.int32)
                unit = ((tl.maximum(exponent - 25, 1).to(tl.uint64)) << 52).to(
                    tl.float64, bitcast=True
                )
                unit = tl.where(mag == 0.0, 1.0, unit)
                terms = (product / unit[:, None]).to(tl.int32)
                head = (prev / unit).to(tl.int32)
                aligned = (head.to(tl.float64) + tl.sum(terms.to(tl.float64), 1)) * unit
                exact = tl.where(mag < float("inf"), aligned, prev + tl.sum(product, 1))
                nearest = exact.to(tl.float32)
                over = tl.abs(nearest.to(tl.float64)) > tl.abs(exact)
                acc = (nearest.to(tl.uint32, bitcast=True) - over.to(tl.uint32)).to(
                    tl.float32, bitcast=True
                )
            total += acc
        tl.store(C + ids, total, select)


def partition(m, n, k):
    # Bound serial K depth and provide enough independently schedulable output tiles.
    tiles = triton.cdiv(m, 64) * triton.next_power_of_2(triton.cdiv(n, 64))
    parts = min(max(k // 64, 1), max(triton.cdiv(264, tiles), 1))
    return triton.cdiv(k, 8 * parts) * 8


def compute(a, b, c):
    m, k = a.shape
    n = b.shape[1]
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
    part = partition(m, n, k)
    _correct[(triton.cdiv(m * n, 16),)](
        a,
        b,
        c,
        flags,
        m,
        n,
        k,
        a.stride(0),
        b.stride(1),
        part,
        8,
        16,
        num_warps=4,
        num_stages=1,
        enable_fp_fusion=False,
    )
    return c


@contextmanager
def install():
    from . import tail_mm

    hits = Counter()

    def adapt(original):
        def call(a, b, c, *args, **kw):
            if (
                tail_mm.eligible(a, b, c)
                and a.shape[0] * b.shape[1] <= 1 << 20
                and b.shape[1] >= 16
            ):
                result = compute(a, b, c)
                hits[(a.shape[0], b.shape[1], a.shape[1])] += 1
                return result
            return original(a, b, c, *args, **kw)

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
