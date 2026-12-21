"""Select BF16 dot grouping using leading-dimension alignment and available independent tiles."""

from contextlib import contextmanager
from unittest.mock import patch

import torch
import triton
import triton.language as tl

from . import rectangular_bmm
from .packed_group_bits import _aligned
from .tile_residue_bmm import _screen


def schedule(a, b):
    batch, m, k = a.shape
    n = b.size(2)
    # ATen packs a batch-interleaved operand into row-major planes. Dense
    # transposes keep their physical leading dimension.
    lda = m if a.stride(1) == 1 else k
    ldb = k if b.stride(1) == 1 else n
    odd = (n | lda | ldb) & 1
    blocks64 = batch * triton.cdiv(m, 64) * triton.cdiv(n, 64)
    blocks32 = batch * triton.cdiv(m, 32) * triton.cdiv(n, 32)
    if odd:
        return (8, 32) if blocks64 >= 128 else (16, 32)
    return (16, 64) if blocks32 >= 128 else (16, 128)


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
    G: tl.constexpr,
    TILE: tl.constexpr,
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
        group = tl.arange(0, G)
        residue: tl.constexpr = K % TILE
        padding: tl.constexpr = (-K) % G
        for block in range(tl.cdiv(count, LANES)):
            at = block * LANES + lane
            target = tl.program_id(0) * PAGE + tl.gather(indices, at, 0)
            r = target // N
            c = target % N
            head = tl.full((LANES,), 0.0, tl.float32)
            for j in range(tl.cdiv(K, G)):
                t = j * G + group
                k = tl.where(t < residue, t, t - padding)
                present = (t < residue) | (t >= residue + padding)
                valid = (at[:, None] < count) & present[None, :]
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
        and k % 8 != 0
        and min(m, n) >= 32
        and (m | n | k) & 1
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
    group, tile = schedule(a, b)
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
        # Adjacent lanes now read consecutive reduction terms during refinement.
        aa = a if a.stride(2) == 1 else a.contiguous()
        bb = b if b.stride(1) == 1 else b.transpose(1, 2).contiguous().transpose(1, 2)
        _repair[(triton.cdiv(m * n, 256), batch)](
            aa,
            bb,
            c,
            flags,
            m,
            n,
            k,
            aa.stride(),
            bb.stride(),
            256,
            16,
            group,
            tile,
            num_warps=4,
            num_stages=1,
            enable_fp_fusion=False,
        )
    return c


@contextmanager
def install():
    with (
        patch.object(rectangular_bmm, "supported", supported),
        patch.object(rectangular_bmm, "compute", compute),
        rectangular_bmm.install() as calls,
    ):
        yield calls
