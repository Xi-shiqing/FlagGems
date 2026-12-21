"""Refine rectangular BF16 products in the instruction order of a residual-first 32-term tile."""

from contextlib import contextmanager
from unittest.mock import patch

import torch
import triton
import triton.language as tl

from . import rectangular_bmm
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
    radius = tl.full((BM, BN), 0.0, tl.float32)
    total = tl.full((BM, BN), 0.0, tl.float32)
    for block in range(tl.cdiv(K, BK)):
        # CUTLASS consumes K % BK first; the remaining tiles are full.
        k = tl.where(block == 0, lane, (K % 32) + (block - 1) * BK + lane)
        live = (block != 0) | (lane < K % 32)
        x = tl.load(
            A + batch * SA[0] + row[:, None] * SA[1] + k[None, :] * SA[2],
            (row[:, None] < M) & live[None, :],
            0.0,
        )
        y = tl.load(
            B + batch * SB[0] + k[:, None] * SB[1] + col[None, :] * SB[2],
            live[:, None] & (col[None, :] < N),
            0.0,
        )
        part = tl.dot(x, y)
        mass = tl.dot(tl.abs(x), tl.abs(y))
        # Bound individual carries using this tile's own mass and the arriving
        # prefix. Using the full reduction's mass for each carry overcounts
        # later products and broadens the correction region under cancellation.
        radius += (4 * tl.cdiv(BK, 8) + 6) * (tl.abs(acc) + mass)
        total += mass
        acc = acc + part
    value = tl.abs(acc)
    top = value.to(tl.uint32, bitcast=True) >> 16
    above = ((top << 16) | 0x8000).to(tl.float32, bitcast=True)
    below = ((tl.maximum(top, 1) - 1) << 16 | 0x8000).to(tl.float32, bitcast=True)
    distance = tl.minimum(tl.abs(value - above), tl.abs(value - below))
    band = tl.minimum(radius, total * ((2 * tl.cdiv(K, 8) + 16))) * (
        1.1920928955078125e-7 * 1.001
    )
    need = (total > 0.0) & (distance <= band) & (col[None, :] < N)
    tl.store(
        C + (batch * M + row[:, None]) * N + col[None, :],
        acc,
        (row[:, None] < M) & (col[None, :] < N),
    )
    mask = tl.sum(
        tl.reshape(need, (BM, BN // 32, 32)).to(tl.uint32)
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
        residue: tl.constexpr = K % 32
        padding: tl.constexpr = (-K) % 8
        for block in range(tl.cdiv(count, LANES)):
            at = block * LANES + lane
            target = tl.program_id(0) * PAGE + tl.gather(indices, at, 0)
            r = target // N
            c = target % N
            head = tl.full((LANES,), 0.0, tl.float32)
            for j in range(tl.cdiv(K, 8)):
                t = j * 8 + group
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
            num_warps=4,
            num_stages=1,
            enable_fp_fusion=False,
        )
    return c


@contextmanager
def install():
    with (
        patch.object(rectangular_bmm, "compute", compute),
        rectangular_bmm.install() as calls,
    ):
        yield calls
