"""PPU kernels for matrix products with a short inner or output dimension."""

import sys
from collections import Counter
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch
import triton
import triton.language as tl

from .narrow_ieee import _thin_k
from .narrow_ieee import compute as short_fma
from .narrow_ieee import supported
from .short_inner_projection2 import _one_group
from .tf32_operand_exponents import product


@triton.jit
def _serial_columns(
    A, W, Y, M: tl.constexpr, K: tl.constexpr, N: tl.constexpr, B: tl.constexpr
):
    rows = tl.program_id(0) * B + tl.arange(0, B)
    c = tl.program_id(1)
    total = tl.full((B,), 0.0, tl.float32)
    for tile in range(K // 8):
        for j in tl.static_range(8):
            i = tile * 8 + j
            x = tl.load(A + rows * K + i, rows < M, 0.0)
            w = tl.load(W + c * K + i)
            total = tl.fma(x, w, total)
    tl.store(Y + rows * N + c, total, rows < M)


def classify(m, k, n):
    if k in (2, 3, 4) and n >= 8 and n % 8 == 0:
        if 16 < n < 64 and m > 2**16:
            return None
        if m * n <= 2**22:
            return "short_tensor"
        if k % 4:
            return "short_ieee"
    if 1 < n < 8 and n % 4 and 64 <= k <= 128 and k % 32 == 0:
        if 8192 <= m < 32768 and m * n * k >= 2**21:
            return "long_ieee"
        if (m < 8192 and m * n < 16384) or m >= 32768:
            return "long_tensor"
    return None


ROW_LIMIT = 32 * (2**15 - 1)


def dispatch(a, b):
    m, k = a.shape
    n = b.shape[1]
    if m <= ROW_LIMIT:
        return classify(m, k, n)
    if k == 3 and n in (8, 16) and m % ROW_LIMIT:
        remainder = classify(m % ROW_LIMIT, k, n)
        if remainder:
            return "segmented_" + remainder
    return None


def compute(a, b, route):
    m, k = a.shape
    n = b.shape[1]
    if route.startswith("segmented_"):
        end = m - m % ROW_LIMIT
        # Contiguous output rows allow both paths to write directly into the result.
        out = a.new_empty((m, n))
        _thin_k[(triton.cdiv(end * n, 128),)](
            a,
            b,
            out,
            end,
            n,
            k,
            *a.stride(),
            *b.stride(),
            128,
            num_warps=4,
            num_stages=1,
            enable_fp_fusion=False,
        )
        remaining = m - end
        tail = a[end:]
        dest = out[end:]
        if route == "segmented_short_tensor":
            _one_group[(triton.cdiv(remaining * n, 128),)](
                tail,
                b,
                dest,
                remaining,
                n,
                k,
                128,
                num_warps=4,
                num_stages=1,
                enable_fp_fusion=False,
            )
        else:
            _thin_k[(triton.cdiv(remaining * n, 128),)](
                tail,
                b,
                dest,
                remaining,
                n,
                k,
                *a.stride(),
                *b.stride(),
                128,
                num_warps=4,
                num_stages=1,
                enable_fp_fusion=False,
            )
        return out
    if route == "long_tensor":
        tiles = triton.cdiv(m, 128) * triton.cdiv(n, 64)
        parts = max(1, 132 // tiles)
        width = 32 * triton.cdiv(k // 32, parts)
        return product(a, b.T, part=width)
    if route == "long_ieee":
        out = a.new_empty((m, n))
        _serial_columns[(triton.cdiv(m, 32), n)](
            a, b, out, m, k, n, 32, num_warps=1, num_stages=1, enable_fp_fusion=False
        )
        return out
    if route == "short_ieee":
        return short_fma(a, b)
    if route == "short_tensor":
        out = a.new_empty((m, n))
        _one_group[(triton.cdiv(m * n, 128),)](
            a, b, out, m, n, k, 128, num_warps=4, num_stages=1, enable_fp_fusion=False
        )
        return out
    raise ValueError(route)


@contextmanager
def install():
    hits = Counter()

    def adapt(old):
        def call(a, b):
            if (
                not torch.backends.cuda.matmul.allow_tf32
                or a.ndim != 2
                or b.ndim != 2
                or not supported(a, b)
                or not a.is_contiguous()
                or not b.T.is_contiguous()
            ):
                return old(a, b)
            m, k = a.shape
            n = b.shape[1]
            route = dispatch(a, b)
            if route is None:
                return old(a, b)
            hits[(route, m, k, n)] += 1
            return compute(a, b, route)

        return call

    modules = {
        m
        for m in tuple(sys.modules.values())
        if str(getattr(m, "__file__", "")).endswith("/_thead/ops/mm.py")
        and hasattr(m, "_project_mm")
    }
    if not modules:
        raise RuntimeError("PPU GEMM entry not loaded")
    with ExitStack() as stack:
        for m in modules:
            stack.enter_context(patch.object(m, "_project_mm", adapt(m._project_mm)))
        yield hits
