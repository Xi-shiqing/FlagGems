"""Repair BF16 matrix results near rounding boundaries using a packed correction mask."""

import sys
from collections import Counter
from contextlib import ExitStack, contextmanager
from importlib import import_module
from unittest.mock import patch

import torch
import triton
import triton.language as tl

from .bf_operand_scale_group import _group


@triton.jit
def _project(
    A,
    B,
    C,
    BITS,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    r = tl.program_id(0) * BM + tl.arange(0, BM)
    c = tl.program_id(1) * BN + tl.arange(0, BN)
    inner = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0, tl.float32)
    magnitude = tl.full((BM, BN), 0, tl.float32)
    for p in range(tl.cdiv(K, BK)):
        k = p * BK + inner
        a = tl.load(
            A + r[:, None] * K + k[None, :], (r[:, None] < M) & (k[None, :] < K), 0.0
        )
        b = tl.load(
            B + c[:, None] * K + k[None, :], (c[:, None] < N) & (k[None, :] < K), 0.0
        )
        acc = tl.dot(a, tl.trans(b), acc)
        magnitude = tl.dot(tl.abs(a), tl.trans(tl.abs(b)), magnitude)
    abs_acc = tl.abs(acc)
    mid = ((abs_acc.to(tl.uint32, bitcast=True) & 0xFFFF0000) | 0x8000).to(
        tl.float32, bitcast=True
    )
    need = (magnitude > 0) & (
        tl.abs(abs_acc - mid)
        <= magnitude * ((2 * tl.cdiv(K, 8) + 8) * 1.1920928955078125e-7)
    )
    tl.store(C + r[:, None] * N + c[None, :], acc, (r[:, None] < M) & (c[None, :] < N))
    lane = tl.arange(0, 32)
    bits = tl.sum(
        tl.reshape(need, (BM, BN // 32, 32)).to(tl.uint32) << lane[None, None, :], 2
    )
    word = tl.program_id(1) * (BN // 32) + tl.arange(0, BN // 32)
    tl.store(
        BITS + r[:, None] * (N // 32) + word[None, :],
        bits,
        (r[:, None] < M) & (word[None, :] < N // 32),
    )


@triton.jit
def _refine(
    A,
    B,
    C,
    BITS,
    LENGTH: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    ROWS: tl.constexpr,
):
    start = tl.program_id(0) * BLOCK
    lanes = tl.arange(0, BLOCK)
    word = tl.load(BITS + (start + lanes) // 32, start + lanes < LENGTH, 0).to(
        tl.uint32
    )
    active = (word >> (lanes % 32).to(tl.uint32)) & 1
    count = tl.sum(active.to(tl.int32))
    if count:
        # Sorting puts active offsets first, with no global atomic or intermediate CPU read.
        indices = tl.sort(tl.where(active != 0, lanes, BLOCK), descending=False)
        j = tl.arange(0, ROWS)
        k = tl.arange(0, 16)
        for batch in range(tl.cdiv(count, ROWS)):
            pos = batch * ROWS + j
            idx = start + tl.gather(indices, pos, axis=0)
            r = idx // N
            c = idx % N
            acc = tl.full((ROWS,), 0.0, tl.float32)
            for g in range(K // 16):
                col = g * 16 + k
                a = tl.load(
                    A + r[:, None] * K + col[None, :], pos[:, None] < count, 0.0
                ).to(tl.float64)
                b = tl.load(
                    B + c[:, None] * K + col[None, :], pos[:, None] < count, 0.0
                ).to(tl.float64)
                acc = _group(acc, a, b)
            tl.store(C + idx, acc, pos < count)


def supported(a, b, c):
    if torch.is_grad_enabled() or any(
        t.ndim != 2
        or t.layout != torch.strided
        or not t.is_cuda
        or t.dtype != torch.bfloat16
        or t.is_neg()
        for t in (a, b, c)
    ):
        return False
    m, k = a.shape
    n = b.size(1)
    return (
        a.device == b.device == c.device
        and a.is_contiguous()
        and b.T.is_contiguous()
        and c.is_contiguous()
        and c.shape == (m, n)
        and b.size(0) == k
        and 32 <= n <= 128
        and n % 32 == 0
        and n * 2 <= k <= 512
        and k % 16 == 0
        and 0 < m
        and max(m * k, m * n, n * k) < 2**31
    )


def compute(a, b, c):
    m, k = a.shape
    n = b.size(1)
    flags = torch.empty((m, n // 32), dtype=torch.int32, device=a.device)
    _project[(triton.cdiv(m, 32), triton.cdiv(n, 64))](
        a,
        b,
        c,
        flags,
        m,
        n,
        k,
        32,
        64,
        32,
        num_warps=4,
        num_stages=2,
        enable_fp_fusion=False,
    )
    _refine[(triton.cdiv(m * n, 256),)](
        a,
        b,
        c,
        flags,
        m * n,
        n,
        k,
        256,
        16,
        num_warps=4,
        num_stages=1,
        enable_fp_fusion=False,
    )
    return c


@contextmanager
def install():
    counts = Counter()

    def adapt(old):
        def call(a, b, c, *args, **kwargs):
            if not supported(a, b, c):
                return old(a, b, c, *args, **kwargs)
            counts[tuple(a.shape) + (b.size(1),)] += 1
            return compute(a, b, c)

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
        yield counts
