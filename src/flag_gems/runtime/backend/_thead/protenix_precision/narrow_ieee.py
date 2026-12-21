"""IEEE FP32 for thin contractions that underfill a tensor-core tile."""

import sys
from collections import Counter
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch
import triton
import triton.language as tl


@triton.jit
def _thin_k(
    A,
    B,
    C,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    AM: tl.constexpr,
    AK: tl.constexpr,
    BK: tl.constexpr,
    BN: tl.constexpr,
    BLOCK: tl.constexpr,
):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = idx // N
    col = idx % N
    acc = tl.full((BLOCK,), 0.0, tl.float32)
    for k in tl.static_range(K):
        x = tl.load(A + row * AM + k * AK, idx < M * N, 0.0)
        w = tl.load(B + k * BK + col * BN, idx < M * N, 0.0)
        acc = tl.fma(x, w, acc)
    tl.store(C + idx, acc, idx < M * N)


@triton.jit
def _narrow_output(
    A,
    B,
    C,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    AB: tl.constexpr,
    AM: tl.constexpr,
    AK: tl.constexpr,
    BB: tl.constexpr,
    BK: tl.constexpr,
    BN: tl.constexpr,
    TOTAL: tl.constexpr,
    TILE: tl.constexpr,
    DEPTH: tl.constexpr,
):
    idx = tl.program_id(0) * TILE + tl.arange(0, TILE)
    batch = idx // (M * N)
    row = (idx // N) % M
    col = idx % N
    k = tl.arange(0, DEPTH)
    live = (idx[:, None] < TOTAL) & (k[None, :] < K)
    x = tl.load(A + (batch * AB + row * AM)[:, None] + k[None, :] * AK, live, 0.0)
    w = tl.load(B + (batch * BB + col * BN)[:, None] + k[None, :] * BK, live, 0.0)
    out = tl.sum(x * w, axis=1)
    tl.store(C + idx, out, idx < TOTAL)


def supported(a, b):
    if (
        a.ndim not in (2, 3)
        or a.ndim != b.ndim
        or a.dtype != torch.float32
        or a.dtype != b.dtype
        or not a.is_cuda
        or a.device != b.device
        or a.layout != torch.strided
        or b.layout != torch.strided
        or torch.is_grad_enabled()
        and (a.requires_grad or b.requires_grad)
    ):
        return False
    m, k = a.shape[-2:]
    n = b.size(-1)
    batch = a.size(0) if a.ndim == 3 else 1
    if (
        min(m, n, k, batch) <= 0
        or k != b.size(-2)
        or a.shape[:-2] != b.shape[:-2]
        or not (a.ndim == 2 and min(k, n) < 8 or a.ndim == 3 and m == 1)
        or k > 1024
        or batch * m * n >= 2**31
    ):
        return False
    return all(
        not x.is_neg()
        and all(t >= 0 for t in x.stride())
        and sum((s - 1) * t for s, t in zip(x.shape, x.stride())) < 2**31
        for x in (a, b)
    )


def compute(a, b):
    m, k = a.shape[-2:]
    n = b.size(-1)
    out = torch.empty((*a.shape[:-2], m, n), dtype=a.dtype, device=a.device)
    if a.ndim == 2 and k < 8:
        _thin_k[(triton.cdiv(m * n, 128),)](
            a,
            b,
            out,
            m,
            n,
            k,
            *a.stride(),
            *b.stride(),
            128,
            num_warps=4,
            num_stages=1,
            enable_fp_fusion=False,
        )
    else:
        total = out.numel()
        _narrow_output[(triton.cdiv(total, 8),)](
            a,
            b,
            out,
            m,
            n,
            k,
            a.stride(0) if a.ndim == 3 else 0,
            *a.stride()[-2:],
            b.stride(0) if b.ndim == 3 else 0,
            *b.stride()[-2:],
            total,
            8,
            triton.next_power_of_2(k),
            num_warps=4,
            num_stages=1,
            enable_fp_fusion=False,
        )
    return out


@contextmanager
def install():
    hits = Counter()

    def adapt(original):
        def call(a, b):
            if not supported(a, b):
                return original(a, b)
            hits[(tuple(a.shape), tuple(b.shape))] += 1
            return compute(a, b)

        return call

    with ExitStack() as stack:
        for mod in set(m for m in tuple(sys.modules.values()) if m is not None):
            path = str(getattr(mod, "__file__", ""))
            for name in ("mm", "bmm"):
                attr = "_project_" + name
                if path.endswith("/_thead/ops/" + name + ".py") and hasattr(mod, attr):
                    stack.enter_context(
                        patch.object(mod, attr, adapt(getattr(mod, attr)))
                    )
        yield hits
