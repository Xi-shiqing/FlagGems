"""FP32 MM with a reduction shorter than one tensor instruction."""

import sys
from collections import Counter
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch
import triton
import triton.language as tl

from flag_gems.ops.tf32_precision import round_tf32_rne

from .narrow_ieee import compute as ieee
from .narrow_ieee import supported as admissible
from .tf32_operand_exponents import _group


@triton.jit
def _one_group(
    A, B, C, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, ROWS: tl.constexpr
):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    k = tl.arange(0, 8)
    valid = (row[:, None] < M * N) & (k[None, :] < K)
    x = round_tf32_rne(
        tl.load(A + (row // N)[:, None] * K + k[None, :], valid, 0.0), True
    )
    w = round_tf32_rne(
        tl.load(B + (row % N)[:, None] * K + k[None, :], valid, 0.0), True
    )
    xb = x.to(tl.uint32, bitcast=True)
    wb = w.to(tl.uint32, bitcast=True)
    xe = ((xb >> 23) & 255).to(tl.int32)
    we = ((wb >> 23) & 255).to(tl.int32)
    nonzero = (xe != 0) & (we != 0)
    e = xe + we - 254
    lead = tl.max(tl.where(nonzero, e, -510), axis=1)
    exceptional = (
        (xe == 255)
        | (we == 255)
        | ((xe == 0) & ((xb & 0x7FFFFF) != 0))
        | ((we == 0) & ((wb & 0x7FFFFF) != 0))
    )
    exceptional_tile = tl.max(tl.max(exceptional.to(tl.int32), axis=1), axis=0)
    extreme_tile = tl.max(
        ((lead != -510) & ((lead < -100) | (lead > 100))).to(tl.int32), axis=0
    )
    if (exceptional_tile | extreme_tile) != 0:
        out = _group(tl.full((ROWS,), 0.0, tl.float32), x, w)
    else:
        xm = 1024 + ((xb >> 13) & 1023)
        wm = 1024 + ((wb >> 13) & 1023)
        shift = tl.maximum(0, lead[:, None] - e)
        aligned = ((xm * wm) << 5) >> tl.minimum(31, shift).to(tl.uint32)
        term = tl.where(nonzero, aligned, 0).to(tl.int32)
        term = tl.where(((xb ^ wb) >> 31) != 0, -term, term)
        summed = tl.sum(term, axis=1)
        mag = tl.abs(summed)
        nearest = mag.to(tl.float32)
        down = nearest.to(tl.int32) > mag
        away = (nearest.to(tl.uint32, bitcast=True) - down.to(tl.uint32)).to(
            tl.float32, bitcast=True
        )
        scale = ((tl.maximum(1, lead + 102).to(tl.uint32)) << 23).to(
            tl.float32, bitcast=True
        )
        out = tl.where(summed < 0, -away, away) * scale
    tl.store(C + row, out, row < M * N)


def mode(a, b):
    if (
        not torch.backends.cuda.matmul.allow_tf32
        or a.ndim != 2
        or b.ndim != 2
        or not admissible(a, b)
    ):
        return None
    m, k = a.shape
    n = b.size(1)
    if not (2 <= k < 8 and a.is_contiguous() and b.T.is_contiguous() and n >= 8):
        return None
    if m * n > 2**22:
        return "ieee" if k % 4 else None
    if m * n <= 2**20 and n >= 64 and n % 32 == 0 and k <= 4:
        return "tensor"
    return None


@contextmanager
def install():
    hits = Counter()

    def adapt(old):
        def call(a, b):
            route = mode(a, b)
            if route is None:
                return old(a, b)
            m, k = a.shape
            n = b.size(1)
            hits[(route, m, k, n)] += 1
            if route == "ieee":
                return ieee(a, b)
            c = a.new_empty((m, n))
            _one_group[(triton.cdiv(m * n, 128),)](
                a, b, c, m, n, k, 128, num_warps=4, num_stages=1, enable_fp_fusion=False
            )
            return c

        return call

    mods = {
        m
        for m in tuple(sys.modules.values())
        if str(getattr(m, "__file__", "")).endswith("/_thead/ops/mm.py")
        and hasattr(m, "_project_mm")
    }
    if not mods:
        raise RuntimeError("missing PPU GEMM entry")
    with ExitStack() as stack:
        for mod in mods:
            stack.enter_context(
                patch.object(mod, "_project_mm", adapt(mod._project_mm))
            )
        yield hits
