"""Reduce PPU split-K blocks directly against the original bias vector."""
import torch
import triton
import triton.language as tl

from flag_gems.utils import libentry


def can_read_bias_row(bias, out, splits):
    return (bias.stride() == (0, 1) and out.numel() * splits < 2**31
            and not bias.is_neg() and not torch._C._overlaps(bias, out))


@libentry()
@triton.jit
def _reduce_row(parts, bias, out, SIZE, N: tl.constexpr, ALPHA, BETA, SPLITS: tl.constexpr,
                SM, SN, CONTIGUOUS: tl.constexpr, BLOCK: tl.constexpr):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = offset < SIZE
    acc = tl.full((BLOCK,), 0.0, tl.float32)
    for part in range(SPLITS):
        acc += tl.load(parts + part * SIZE + offset, valid, 0.0)
    column = offset % N
    vec = tl.load(bias + column, valid, 0.0)
    if CONTIGUOUS:
        dest = offset
    else:
        dest = (offset // N).to(tl.int64) * SM + column.to(tl.int64) * SN
    tl.store(out + dest, acc * ALPHA + vec * BETA, valid)


def reduce_row_bias(parts, bias, out, alpha, beta):
    splits, m, n = parts.shape
    _reduce_row[(triton.cdiv(m * n, 256),)](
        parts, bias, out, m * n, n, alpha, beta, splits, *out.stride(),
        out.is_contiguous(), 256, num_warps=4,
    )
    return out
