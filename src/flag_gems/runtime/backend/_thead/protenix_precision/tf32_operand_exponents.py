"""Align the accumulator and eight rounded TF32 products separately at a common exponent."""

import torch
import triton
import triton.language as tl

from flag_gems.ops.tf32_precision import round_tf32_rne


@triton.jit
def _group(sum0, a, w):
    x = a.to(tl.float64)
    y = w.to(tl.float64)
    products = x * y
    head_abs = tl.abs(sum0.to(tl.float64))
    head_exp = (head_abs.to(tl.uint64, bitcast=True) >> 52).to(tl.int32)
    ax = (tl.abs(x).to(tl.uint64, bitcast=True) >> 52).to(tl.int32)
    bx = (tl.abs(y).to(tl.uint64, bitcast=True) >> 52).to(tl.int32)
    # Products align before normalization. The old FP32 sum has one fewer guard bit.
    product_exp = tl.max(tl.where((ax != 0) & (bx != 0), ax + bx - 1048, -4096), axis=1)
    unit_bits = tl.maximum(1, tl.maximum(head_exp - 25, product_exp))
    unit = (unit_bits.to(tl.uint64) << 52).to(tl.float64, bitcast=True)
    magnitude = tl.maximum(head_abs, tl.max(tl.abs(products), axis=1))
    terms = (products.to(tl.float64) / unit[:, None]).to(tl.int32)
    head = (sum0.to(tl.float64) / unit).to(tl.int32)
    # For eight products plus the running sum, signed 32 bits suffice.
    aligned = (head + tl.sum(terms, axis=1)).to(tl.float64) * unit
    exact = tl.where(
        magnitude < float("inf"),
        aligned,
        sum0.to(tl.float64) + tl.sum(products.to(tl.float64), axis=1),
    )
    nearest = exact.to(tl.float32)
    overshoot = tl.abs(nearest.to(tl.float64)) > tl.abs(exact)
    return (nearest.to(tl.uint32, bitcast=True) - overshoot.to(tl.uint32)).to(
        tl.float32, bitcast=True
    )


@triton.jit
def _mm(
    A,
    W,
    C,
    INDEX,
    COUNT: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    SA: tl.constexpr,
    SW: tl.constexpr,
    SAMPLED: tl.constexpr,
    PART: tl.constexpr,
    ROWS: tl.constexpr,
):
    j = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    i = tl.load(INDEX + j, j < COUNT, 0) if SAMPLED else j
    r = i // N
    c = i % N
    g = tl.arange(0, 8)
    total = tl.full((ROWS,), 0.0, tl.float32)
    for p in range(tl.cdiv(K, PART)):
        partial = tl.full((ROWS,), 0.0, tl.float32)
        for t in range(tl.cdiv(PART, 8)):
            col = p * PART + t * 8 + g
            live = (j[:, None] < COUNT) & (col[None, :] < tl.minimum(K, (p + 1) * PART))
            a = round_tf32_rne(
                tl.load(A + r[:, None] * SA + col[None, :], live, 0.0), True
            )
            w = round_tf32_rne(
                tl.load(W + c[:, None] * SW + col[None, :], live, 0.0), True
            )
            partial = _group(partial, a, w)
        total += partial
    tl.store(C + j, total, j < COUNT)


def product(a, w, indices=None, part=None):
    m, k = a.shape
    n = w.shape[0]
    assert a.dtype == w.dtype == torch.float32 and a.device == w.device and a.is_cuda
    assert w.shape[1] == k and a.stride(1) == w.stride(1) == 1 and m * n < 2**31
    count = m * n if indices is None else indices.numel()
    out = a.new_empty((m, n) if indices is None else (count,))
    if count:
        _mm[(triton.cdiv(count, 32),)](
            a,
            w,
            out,
            indices if indices is not None else out,
            count,
            k,
            n,
            a.stride(0),
            w.stride(0),
            indices is not None,
            part or k,
            32,
            num_warps=4,
            num_stages=1,
            enable_fp_fusion=False,
        )
    return out
