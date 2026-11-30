import torch
import triton
import triton.language as tl

from flag_gems.ops.unique_dim import unique_dim as generic_unique_dim
from flag_gems.runtime import torch_device_fn


@triton.jit
def _rank_rows(src, values, inverse, counts, length, ROWS: tl.constexpr,
               WIDTH: tl.constexpr, ROW_STRIDE, FEATURE_STRIDE,
               BLOCK: tl.constexpr, INVERSE: tl.constexpr, COUNTS: tl.constexpr):
    row = tl.arange(0, BLOCK)
    valid = row < ROWS
    equal = valid[:, None] & valid[None, :]
    less = tl.full((BLOCK, BLOCK), False, tl.int1)
    for col in tl.static_range(WIDTH):
        v = tl.load(src + row * ROW_STRIDE + col * FEATURE_STRIDE, valid, 0)
        less = less | (equal & (v[:, None] < v[None, :]))
        equal = equal & (v[:, None] == v[None, :])
    # Count only the first occurrence of each lexicographically smaller row.
    first = valid & (tl.sum((equal & (row[None, :] < row[:, None])).to(tl.int32), 1) == 0)
    rank = tl.sum((tl.trans(less) & first[None, :]).to(tl.int32), 1)
    for col in tl.static_range(WIDTH):
        v = tl.load(src + row * ROW_STRIDE + col * FEATURE_STRIDE, valid, 0)
        tl.store(values + rank * WIDTH + col, v, first)
    if INVERSE:
        tl.store(inverse + row, rank, valid)
    if COUNTS:
        tl.store(counts + rank, tl.sum(equal.to(tl.int32), 1), first)
    tl.store(length, tl.sum(first.to(tl.int32), 0))


def unique_dim(input, dim, sorted=True, return_inverse=False, return_counts=False):
    if input.ndim == 2 and dim in (-2, -1, 0, 1) and input.dtype in (torch.int64, torch.int32):
        axis = dim % 2
        rows, width = input.shape[axis], input.shape[1 - axis]
        if 1 <= rows <= 32 and 1 <= width <= 32 and not input.is_neg():
            sr, sf = input.stride(axis), input.stride(1 - axis)
            if (rows - 1) * sr + (width - 1) * sf < 2**31:
                return _short_rows(input, axis, rows, width, sr, sf, return_inverse, return_counts)
    return generic_unique_dim(input, dim, sorted, return_inverse, return_counts)


def _short_rows(src, axis, rows, width, sr, sf, need_inverse, need_counts):
    indices = {"device": src.device, "dtype": torch.int64}
    if rows == 1:
        values = src.movedim(axis, 0).clone(memory_format=torch.contiguous_format)
        inverse = torch.zeros(1, **indices) if need_inverse else torch.empty(0, **indices)
        counts = torch.ones(1, **indices) if need_counts else torch.empty(0, **indices)
        return values.movedim(0, axis), inverse, counts
    values = src.new_empty((rows, width))
    inverse = torch.empty(rows if need_inverse else 0, **indices)
    counts = torch.empty(rows if need_counts else 0, **indices)
    length = torch.empty((), **indices)
    with torch_device_fn.device(src.device):
        _rank_rows[(1,)](src, values, inverse if need_inverse else length,
                         counts if need_counts else length, length, rows, width,
                         sr, sf, triton.next_power_of_2(rows), need_inverse, need_counts,
                         num_warps=4)
    size = int(length.item())
    return values[:size].movedim(0, axis), inverse, counts[:size] if need_counts else counts
