from functools import lru_cache

import torch
import triton
import triton.language as tl

from flag_gems.ops.tf32_precision import round_tf32_rne
from flag_gems.runtime import torch_device_fn


@lru_cache(maxsize=32)
def _compute_units(device):
    with torch_device_fn.device(device):
        props = torch_device_fn.get_device_properties(torch_device_fn.current_device())
    return int(
        getattr(props, "multi_processor_count", None) or props.multiProcessorCount
    )


@triton.jit
def _round_operands(
    a,
    weight,
    rounded_a,
    rounded_weight,
    a_numel: tl.constexpr,
    w_numel: tl.constexpr,
    a_blocks: tl.constexpr,
    block: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid < a_blocks:
        offsets = pid * block + tl.arange(0, block)
        values = tl.load(a + offsets, offsets < a_numel, 0.0)
        tl.store(rounded_a + offsets, round_tf32_rne(values, True), offsets < a_numel)
    else:
        offsets = (pid - a_blocks) * block + tl.arange(0, block)
        values = tl.load(weight + offsets, offsets < w_numel, 0.0)
        tl.store(
            rounded_weight + offsets, round_tf32_rne(values, True), offsets < w_numel
        )


@triton.jit
def _weight_mm(
    a,
    weight,
    bias,
    out,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    PRE_ROUNDED: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    pid = tl.program_id(0)
    row_tiles = tl.cdiv(M, BM)
    col_tiles = tl.cdiv(N, BN)
    first = (pid // (4 * col_tiles)) * 4
    group_size = tl.minimum(4, row_tiles - first)
    local = pid % (4 * col_tiles)
    rows = (first + local % group_size) * BM + tl.arange(0, BM)
    cols = (local // group_size) * BN + tl.arange(0, BN)
    inner = tl.arange(0, 32)
    acc = tl.full((BM, BN), 0.0, tl.float32)
    # Preserve the public TF32 kernel's sequence of 32-wide partial products.
    for tile in range(K // 32):
        depth = tile * 32 + inner
        av = tl.load(a + rows[:, None] * K + depth[None, :], rows[:, None] < M, 0.0)
        weight_ptrs = weight + cols[:, None] * K + depth[None, :]
        if N % BN == 0:
            wv = tl.load(weight_ptrs)
        else:
            wv = tl.load(weight_ptrs, cols[:, None] < N, 0.0)
        av = round_tf32_rne(av, not PRE_ROUNDED)
        wv = round_tf32_rne(wv, not PRE_ROUNDED)
        acc += tl.dot(av, tl.trans(wv), input_precision="tf32")
    if HAS_BIAS:
        if N % BN == 0:
            acc += tl.load(bias + cols)[None, :]
        else:
            acc += tl.load(bias + cols, cols < N, 0.0)[None, :]
    out_ptrs = out + rows[:, None] * N + cols[None, :]
    if N % BN == 0:
        tl.store(out_ptrs, acc, rows[:, None] < M)
    else:
        tl.store(out_ptrs, acc, (rows[:, None] < M) & (cols[None, :] < N))


def try_weight_tf32(a, b, out, m, n, k, bias=None):
    """Multiply row-contiguous activations by a transposed row-stored weight."""
    if min(m, n, k) < 128 or k % 32 or m * n < 65536:
        return None
    if max(m * n, m * k, n * k) >= 2**31:
        return None
    if (
        a.dtype != torch.float32
        or b.dtype != a.dtype
        or out.dtype != a.dtype
        or not a.is_contiguous()
        or b.stride() != (1, k)
        or not out.is_contiguous()
        or b.device != a.device
        or out.device != a.device
        or a.is_neg()
        or b.is_neg()
        or out.is_neg()
        or torch._C._overlaps(out, a)
        or torch._C._overlaps(out, b)
    ):
        return None
    if bias is not None and (
        bias.stride() != (0, 1)
        or bias.dtype != a.dtype
        or bias.device != a.device
        or bias.is_neg()
        or torch._C._overlaps(out, bias)
    ):
        return None

    row_tiles, col_tiles = triton.cdiv(m, 128), triton.cdiv(n, 128)
    units = _compute_units(a.device)
    # Rounding once is worthwhile only when several tiles reuse both operands.
    # Keep both temporary buffers local to this call, including on concurrent streams.
    pre_round = (
        row_tiles >= 8
        and col_tiles >= 4
        and m * n >= 2**21
        and (m + n) * k * a.element_size() <= 128 * 1024**2
    )
    if pre_round:
        lhs = torch.empty_like(a)
        rhs = b.new_empty((n, k))
        a_blocks = triton.cdiv(m * k, 512)
        _round_operands[(a_blocks + triton.cdiv(n * k, 512),)](
            a,
            b,
            lhs,
            rhs,
            m * k,
            n * k,
            a_blocks,
            512,
            num_warps=4,
        )
        bm = 64 if row_tiles * col_tiles >= 8 * units else 128
        bn = 128
    else:
        lhs, rhs = a, b
        # Subdivide only very small grids. Large tiles reuse a full weight panel.
        bm = bn = 64 if 4 * row_tiles * col_tiles < units else 128

    grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn),)
    _weight_mm[grid](
        lhs,
        rhs,
        bias if bias is not None else out,
        out,
        m,
        n,
        k,
        bias is not None,
        pre_round,
        bm,
        bn,
        num_warps=8 if bm * bn >= 128**2 else 4,
        num_stages=3,
    )
    return out
