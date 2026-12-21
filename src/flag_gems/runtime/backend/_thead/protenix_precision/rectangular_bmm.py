"""BF16 batch products with a packed uncertainty mask and eight-term residual-first reduction."""

from collections import Counter
from contextlib import contextmanager
from importlib import import_module
from unittest.mock import patch

import torch
import triton
import triton.language as tl

from .packed_group_bits import _aligned


@triton.jit
def _screen(
    A,
    B,
    C,
    F,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    SA: tl.constexpr,
    SB: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    batch = tl.program_id(2).to(tl.int64)
    row = tl.program_id(0) * BM + tl.arange(0, BM)
    col = tl.program_id(1) * BN + tl.arange(0, BN)
    lane = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0.0, tl.float32)
    mag = tl.full((BM, BN), 0.0, tl.float32)
    for block in range(tl.cdiv(K, BK)):
        k = block * BK + lane
        x = tl.load(
            A + batch * SA[0] + row[:, None] * SA[1] + k[None, :] * SA[2],
            (row[:, None] < M) & (k[None, :] < K),
            0.0,
        )
        y = tl.load(
            B + batch * SB[0] + k[:, None] * SB[1] + col[None, :] * SB[2],
            (k[:, None] < K) & (col[None, :] < N),
            0.0,
        )
        acc = tl.dot(x, y, acc)
        mag = tl.dot(tl.abs(x), tl.abs(y), mag)
    value = tl.abs(acc)
    top = value.to(tl.uint32, bitcast=True) >> 16
    above = ((top << 16) | 0x8000).to(tl.float32, bitcast=True)
    below = ((tl.maximum(top, 1) - 1) << 16 | 0x8000).to(tl.float32, bitcast=True)
    distance = tl.minimum(tl.abs(value - above), tl.abs(value - below))
    uncertain = (mag > 0.0) & (
        distance <= mag * ((2 * tl.cdiv(K, 8) + 16) * 1.1920928955078125e-7)
    )
    tl.store(
        C + (batch * M + row[:, None]) * N + col[None, :],
        acc,
        (row[:, None] < M) & (col[None, :] < N),
    )
    valid = uncertain & (col[None, :] < N)
    mask = tl.sum(
        tl.reshape(valid, (BM, BN // 32, 32)).to(tl.uint32)
        << tl.arange(0, 32)[None, None, :],
        2,
    )
    word = tl.program_id(1) * (BN // 32) + tl.arange(0, BN // 32)
    tl.store(
        F + (batch * M + row[:, None]) * tl.cdiv(N, 32) + word[None, :],
        mask,
        (row[:, None] < M) & (word[None, :] < tl.cdiv(N, 32)),
    )


@triton.jit
def _repair(
    A,
    B,
    C,
    F,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    SA: tl.constexpr,
    SB: tl.constexpr,
    PAGE: tl.constexpr,
    LANES: tl.constexpr,
):
    batch = tl.program_id(1).to(tl.int64)
    i = tl.arange(0, PAGE)
    pos = tl.program_id(0) * PAGE + i
    row = pos // N
    col = pos % N
    word = tl.load(F + (batch * M + row) * tl.cdiv(N, 32) + col // 32, row < M, 0).to(
        tl.uint32
    )
    flag = ((word >> (col % 32).to(tl.uint32)) & 1) != 0
    count = tl.sum(flag.to(tl.int32), 0)
    if count > 0:
        indices = tl.sort(tl.where(flag, i, PAGE))
        lane = tl.arange(0, LANES)
        group = tl.arange(0, 8)
        for block in range(tl.cdiv(count, LANES)):
            at = block * LANES + lane
            target = tl.program_id(0) * PAGE + tl.gather(indices, at, 0)
            r = target // N
            c = target % N
            head = tl.full((LANES,), 0.0, tl.float32)
            for j in range(tl.cdiv(K, 8)):
                k = j * 8 + group - (8 - K % 8) % 8
                valid = (at[:, None] < count) & (k[None, :] >= 0) & (k[None, :] < K)
                x = tl.load(
                    A + batch * SA[0] + r[:, None] * SA[1] + k[None, :] * SA[2],
                    valid,
                    0.0,
                )
                y = tl.load(
                    B + batch * SB[0] + k[None, :] * SB[1] + c[:, None] * SB[2],
                    valid,
                    0.0,
                )
                head = _aligned(head, x, y)
            tl.store(C + batch * M * N + target, head, at < count)


def supported(a, b, out):
    if (
        torch.is_grad_enabled()
        or torch.autograd.forward_ad._current_level >= 0
        or torch._C._are_functorch_transforms_active()
    ):
        return False
    if any(
        t.ndim != 3
        or t.layout != torch.strided
        or not t.is_cuda
        or t.dtype != torch.bfloat16
        or t.has_names()
        or t.is_neg()
        for t in (a, b, out)
    ):
        return False
    batch, m, k = a.shape
    n = b.size(2)
    return (
        0 < batch <= 65535
        and 64 <= k <= 1024
        and k % 2 == 1
        and min(m, n) >= 32
        and max(m, n) >= 4 * min(m, n)
        and b.shape[:2] == (batch, k)
        and out.shape == (batch, m, n)
        and out.is_contiguous()
        and a.device == b.device == out.device
        and all(
            0 < t.numel() < 2**31
            and sum((d - 1) * s for d, s in zip(t.shape, t.stride())) < 2**31
            for t in (a, b, out)
        )
        and not any(torch._C._overlaps(out, t) for t in (a, b))
    )


def compute(a, b, c):
    batch, m, k = a.shape
    n = b.size(2)
    flags = torch.empty(
        (batch, m, triton.cdiv(n, 32)), device=a.device, dtype=torch.int32
    )
    with torch.cuda.device(a.device):
        _screen[(triton.cdiv(m, 32), triton.cdiv(n, 64), batch)](
            a,
            b,
            c,
            flags,
            m,
            n,
            k,
            a.stride(),
            b.stride(),
            32,
            64,
            32,
            num_warps=4,
            num_stages=2,
            enable_fp_fusion=False,
        )
        _repair[(triton.cdiv(m * n, 256), batch)](
            a,
            b,
            c,
            flags,
            m,
            n,
            k,
            a.stride(),
            b.stride(),
            256,
            16,
            num_warps=4,
            num_stages=1,
            enable_fp_fusion=False,
        )
    return c


@contextmanager
def install():
    mod = import_module("flag_gems.runtime.backend._thead.ops.bmm_interleaved")
    original = mod.try_interleaved_bf16_bmm
    hits = Counter()

    def dispatch(a, b, out, kernel, **kw):
        if not supported(a, b, out):
            return original(a, b, out, kernel, **kw)
        result = compute(a, b, out)
        hits[(a.size(0), a.size(1), a.size(2), b.size(2))] += 1
        return result

    with patch.object(mod, "try_interleaved_bf16_bmm", dispatch):
        yield hits
