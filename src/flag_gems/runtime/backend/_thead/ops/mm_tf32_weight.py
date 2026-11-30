import torch
import triton
import triton.language as tl

from flag_gems.ops.tf32_precision import round_tf32_rne


@triton.jit
def _weight_mm(a, weight, bias, out, M: tl.constexpr, N: tl.constexpr,
               K: tl.constexpr, HAS_BIAS: tl.constexpr):
    pid = tl.program_id(0)
    row_tiles = tl.cdiv(M, 128)
    col_tiles = N // 128
    first = (pid // (4 * col_tiles)) * 4
    group_size = tl.minimum(4, row_tiles - first)
    local = pid % (4 * col_tiles)
    rows = (first + local % group_size) * 128 + tl.arange(0, 128)
    cols = (local // group_size) * 128 + tl.arange(0, 128)
    inner = tl.arange(0, 32)
    acc = tl.full((128, 128), 0.0, tl.float32)
    for tile in range(K // 32):
        k = tile * 32 + inner
        av = tl.load(a + rows[:, None] * K + k[None, :], rows[:, None] < M, 0.0)
        wv = tl.load(weight + cols[:, None] * K + k[None, :])
        # Keep the 32-wide partial-dot ordering of the standard TF32 kernel.
        av = round_tf32_rne(av, True)
        wv = round_tf32_rne(wv, True)
        acc += tl.dot(av, tl.trans(wv), input_precision="tf32")
    if HAS_BIAS:
        acc += tl.load(bias + cols)[None, :]
    tl.store(out + rows[:, None] * N + cols[None, :], acc, rows[:, None] < M)


def try_weight_tf32(a, b, out, m, n, k, bias=None):
    """Use a coalesced reduction-axis read for row-stored transposed weights."""
    if m != 1225:
        return None
    if bias is None:
        if (k, n) not in ((768, 768), (768, 1536), (1536, 768)):
            return None
    elif (k, n) != (384, 768) or bias.stride() != (0, 1):
        return None
    if (a.dtype != torch.float32 or b.dtype != a.dtype or out.dtype != a.dtype
            or not a.is_contiguous() or b.stride() != (1, k) or not out.is_contiguous()
            or b.device != a.device or out.device != a.device
            or a.is_neg() or b.is_neg() or out.is_neg()
            or torch._C._overlaps(out, a) or torch._C._overlaps(out, b)):
        return None
    if bias is not None and (bias.dtype != a.dtype or bias.device != a.device
                             or bias.is_neg() or torch._C._overlaps(out, bias)):
        return None
    grid = (triton.cdiv(m, 128) * (n // 128),)
    _weight_mm[grid](a, b, bias if bias is not None else out, out, m, n, k,
                     bias is not None, num_warps=8, num_stages=3)
    return out
