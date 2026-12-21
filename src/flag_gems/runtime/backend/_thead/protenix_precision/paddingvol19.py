"""Treat a trailing partial 16-term group as zero-filled, without predicating the main loop."""

from contextlib import ExitStack, contextmanager
from importlib import import_module
from unittest.mock import patch

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from . import fullrange19
from .group_rz13 import _aligned
from .row_shift13 import regular
from .vetted_group13 import check_range


@triton.jit
def _exact(
    A,
    B,
    C,
    F,
    BAD,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    SA: tl.constexpr,
    SB: tl.constexpr,
    WORDS: tl.constexpr,
    LANES: tl.constexpr,
    TILE: tl.constexpr,
    FAST: tl.constexpr,
):
    if (tl.load(BAD) == 0) != FAST:
        return
    batch = tl.program_id(1).to(tl.int64)
    begin = tl.program_id(0) * WORDS
    w = begin + tl.arange(0, WORDS)
    pitch: tl.constexpr = (N + 31) // 32
    packed = tl.load(F + batch * M * pitch + w, w < M * pitch, 0)
    tl.static_assert(K >= 64)
    pop = libdevice.popc(packed).to(tl.int32)
    count = tl.sum(pop, 0)
    if count > 0:
        end = tl.cumsum(pop, 0)
        lane = tl.arange(0, LANES)
        group = tl.arange(0, 16)
        for wave in range(tl.cdiv(count, LANES)):
            q = wave * LANES + lane
            loc = tl.minimum(q, count - 1)
            column = tl.sum((end[None, :] <= loc[:, None]).to(tl.int32), 1)
            rank = loc - tl.gather(end - pop, column, 0)
            b = tl.gather(packed, column, 0).to(tl.uint32)
            bit = tl.full((LANES,), 0, tl.int32)
            for shift in tl.static_range(4, -1, -1):
                n = 1 << shift
                low = b & ((1 << n) - 1)
                amount = libdevice.popc(low.to(tl.int32)).to(tl.int32)
                skip = rank >= amount
                bit += tl.where(skip, n, 0)
                b = tl.where(skip, b >> n, low).to(tl.uint32)
                rank -= tl.where(skip, amount, 0)
            pos = (begin + column) * 32 + bit
            r = pos // (pitch * 32)
            c = pos % (pitch * 32)
            target = r * N + c
            head = tl.full((LANES,), 0.0, tl.float32)
            for j in range(K // 16):
                k = j * 16 + group
                x = tl.load(A + batch * SA[0] + r[:, None] * SA[1] + k[None, :] * SA[2])
                y = tl.load(B + batch * SB[0] + k[None, :] * SB[1] + c[:, None] * SB[2])
                if FAST:
                    head = regular(head, x, y)
                else:
                    head = _aligned(head, x, y)
            if K % 16:
                k = (K // 16) * 16 + group
                rowmask = (r[:, None] < M) & (k[None, :] < K)
                x = tl.load(
                    A + batch * SA[0] + r[:, None] * SA[1] + k[None, :] * SA[2],
                    rowmask,
                    0.0,
                )
                y = tl.load(
                    B + batch * SB[0] + k[None, :] * SB[1] + c[:, None] * SB[2],
                    rowmask,
                    0.0,
                )
                if FAST:
                    head = regular(head, x, y)
                else:
                    head = _aligned(head, x, y)
            tl.store(C + batch * M * N + target, head, q < count)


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
    # First consume the leading residue, using one full block
    # when the reduction length is divisible by the tile size.
    first: tl.constexpr = ((K - 1) % BK) + 1
    for block in range(tl.cdiv(K, BK)):
        k = tl.where(block == 0, lane, first + (block - 1) * BK + lane)
        live = (block != 0) | (lane < first)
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


def compute(a, b, out, config):
    batch, m, k = a.shape
    n = b.size(2)
    assert 64 <= k <= 4096 and n % 8 == 0 and m % 8 == 0
    assert a.stride()[1:] == (1, m) and b.stride()[1:] == (n, 1) and out.is_contiguous()
    assert b.shape == (batch, k, n) and out.shape == (batch, m, n)
    assert all(t.dtype == torch.bfloat16 and t.device == a.device for t in (a, b, out))
    bm, bn, bk, warps, words, lanes, layout = config
    with torch.cuda.device(a.device):
        bad = torch.zeros(1, device=a.device, dtype=torch.int32)
        flags = torch.empty(
            (batch, m, triton.cdiv(n, 32)), dtype=torch.int32, device=a.device
        )
        aa = a.contiguous()
        bb = b.mT.contiguous().mT
        ac, bc = (a, b) if layout else (aa, bb)
        _screen[(triton.cdiv(m, bm), triton.cdiv(n, bn), batch)](
            ac,
            bc,
            out,
            flags,
            m,
            n,
            k,
            ac.stride(),
            bc.stride(),
            bm,
            bn,
            bk,
            num_warps=warps,
            num_stages=2,
            enable_fp_fusion=False,
        )
        for t in (aa, bb):
            check_range[(triton.cdiv(t.numel(), 4096),)](
                t, bad, t.numel(), 4096, num_warps=4
            )
        grid = (triton.cdiv(m * triton.cdiv(n, 32), words), batch)
        for fast in (True, False):
            _exact[grid](
                aa,
                bb,
                out,
                flags,
                bad,
                m,
                n,
                k,
                aa.stride(),
                bb.stride(),
                words,
                lanes,
                16,
                fast,
                num_warps=1,
                num_stages=1,
                enable_fp_fusion=False,
            )
        return out


def eligible(a, b, out):
    if (
        torch.is_grad_enabled()
        or torch.autograd.forward_ad._current_level >= 0
        or torch._C._are_functorch_transforms_active()
    ):
        return False
    if any(
        type(t) is not torch.Tensor
        or t.ndim != 3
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
    if not (
        64 <= k <= 4096
        and min(m, n) >= 32
        and (batch * m * n * k >= 2**27 and m * n >= 2**20)
        and not (m | n) % 8
        and 0 < batch <= 65535
        and a.stride()[1:] == (1, m)
        and b.stride()[1:] == (n, 1)
        and all(
            t.data_ptr() % 16 == 0 and (batch == 1 or t.stride(0) % 8 == 0)
            for t in (a, b, out)
        )
    ):
        return False
    return (
        m * triton.cdiv(n, 32) * 32 < 2**31 - 2048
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


@contextmanager
def install():
    backend = import_module("flag_gems.runtime.backend._thead.ops.bmm_interleaved")

    def wrap(original):
        def dispatch(a, b, out, kernel, **kw):
            if (
                kw.get("bias") is not None
                or kw.get("alpha", 1) != 1
                or kw.get("beta", 0) != 0
                or not eligible(a, b, out)
            ):
                return original(a, b, out, kernel, **kw)
            batch, m, k = a.shape
            n = b.size(2)
            step = max(
                1, (64 * 1024**2) // (2 * k * (m + n) + 4 * m * ((n + 31) // 32))
            )
            for begin in range(0, batch, step):
                s = slice(begin, min(batch, begin + step))
                compute(a[s], b[s], out[s], (64, 64, 32, 4, 64, 32, 1))
            hits[(batch, m, k, n, 16)] += 1
            return out

        return dispatch

    with ExitStack() as stack:
        hits = stack.enter_context(fullrange19.install())
        for key in ("try_dense_transposed_bf16_bmm", "try_interleaved_bf16_bmm"):
            stack.enter_context(patch.object(backend, key, wrap(getattr(backend, key))))
        yield hits
