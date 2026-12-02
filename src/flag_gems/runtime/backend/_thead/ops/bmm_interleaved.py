# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn

# Bound all operand packing buffers together, including on long sequences.
_WORKSPACE_BYTES = 256 * 1024 * 1024


def _physical_layout(t):
    batch, rows, cols = t.shape
    stride_batch, stride_row, stride_col = t.stride()
    if stride_batch != 1:
        return None
    if stride_col >= batch and stride_row == cols * stride_col:
        return rows, cols, stride_col, False
    if stride_row >= batch and stride_col == rows * stride_row:
        return cols, rows, stride_row, True
    return None


@triton.jit
def _pack_plane(
    src,
    dst,
    tile,
    chan,
    width,
    rows: tl.constexpr,
    cols: tl.constexpr,
    packed_rows: tl.constexpr,
    leading: tl.constexpr,
    pitch: tl.constexpr,
    positions: tl.constexpr,
    channels: tl.constexpr,
):
    pos = tile * positions + tl.arange(0, positions)
    lane = chan * channels + tl.arange(0, channels)
    if cols == leading:
        index = pos
        valid = pos < rows * cols
    else:
        row = pos // leading
        col = pos % leading
        index = row * cols + col
        valid = (row < rows) & (col < cols)
    value = tl.load(
        src + index[:, None] * pitch + lane[None, :],
        valid[:, None] & (lane[None, :] < width),
        other=0,
    )
    dest = lane[:, None] * (packed_rows * leading) + pos[None, :]
    tl.store(
        dst + dest,
        tl.trans(value),
        (lane[:, None] < width) & (pos[None, :] < packed_rows * leading),
    )


@triton.jit
def _pack_right(
    src, dst, width, rows: tl.constexpr, cols: tl.constexpr, pitch: tl.constexpr
):
    _pack_plane(
        src,
        dst,
        tl.program_id(0),
        tl.program_id(1),
        width,
        rows,
        cols,
        rows,
        cols,
        pitch,
        64,
        32,
    )


@triton.jit
def _pack_operands(
    a,
    b,
    lhs,
    rhs,
    width,
    left: tl.constexpr,
    right: tl.constexpr,
    lhs_shape: tl.constexpr,
    rhs_shape: tl.constexpr,
    split: tl.constexpr,
    positions: tl.constexpr,
    channels: tl.constexpr,
):
    tile = tl.program_id(0)
    chan = tl.program_id(1)
    if tile < split:
        _pack_plane(
            a,
            lhs,
            tile,
            chan,
            width,
            left[0],
            left[1],
            lhs_shape[0],
            lhs_shape[1],
            left[2],
            positions,
            channels,
        )
    else:
        _pack_plane(
            b,
            rhs,
            tile - split,
            chan,
            width,
            right[0],
            right[1],
            rhs_shape[0],
            rhs_shape[1],
            right[2],
            positions,
            channels,
        )


def _pack(a, b, lhs, rhs, left, right):
    width = a.size(0)
    left_tiles = triton.cdiv(lhs.size(1) * lhs.size(2), 64)
    right_tiles = triton.cdiv(rhs.size(1) * rhs.size(2), 64)
    _pack_operands[(left_tiles + right_tiles, triton.cdiv(width, 32))](
        a,
        b,
        lhs,
        rhs,
        width,
        left[:3],
        right[:3],
        tuple(lhs.shape[1:]),
        tuple(rhs.shape[1:]),
        left_tiles,
        64,
        32,
        num_warps=4,
    )


def _multiply_planes(a, b, out, kernel, depth, tile_n):
    batch, m, n = out.shape
    tile_m = 128
    kernel[triton.cdiv(m, tile_m), triton.cdiv(n, tile_n), batch](
        a,
        b,
        out,
        m,
        n,
        depth,
        *a.stride(),
        *b.stride(),
        *out.stride(),
        TILE_M=tile_m,
        TILE_N=tile_n,
        TILE_K=32,
        GROUP_M=1,
        DIVISIBLE_M=m % tile_m == 0,
        DIVISIBLE_N=n % tile_n == 0,
        DIVISIBLE_K=depth % 32 == 0,
        IS_FP64=False,
        num_warps=8,
        num_stages=3,
    )


def try_dense_transposed_bf16_bmm(a, b, out, kernel, *, check_overlap=False):
    """Use the existing dense BMM tile directly on a batch of transposed planes."""
    if a.ndim != 3 or b.ndim != 3 or out.ndim != 3:
        return None
    batch, m, k = a.shape
    n = b.size(2)
    if (
        b.shape[:2] != (batch, k)
        or out.shape != (batch, m, n)
        or not 8 <= batch <= 65535
        or min(m, n, k) < 128
        or batch * m * n * k < 32 * 1024**2
        or max(a.numel(), b.numel(), out.numel()) >= 2**31
        or not a.is_cuda
        or a.dtype != torch.bfloat16
        or b.dtype != a.dtype
        or out.dtype != a.dtype
        or a.device != b.device
        or a.device != out.device
        or not out.is_contiguous()
        or a.is_neg()
        or b.is_neg()
        or out.is_neg()
    ):
        return None
    right_transposed = a.is_contiguous() and b.stride() == (k * n, 1, k)
    left_transposed = b.is_contiguous() and a.stride() == (m * k, 1, m)
    if not (right_transposed or left_transposed):
        return None
    aliases = check_overlap and (
        torch._C._overlaps(out, a) or torch._C._overlaps(out, b)
    )
    target = torch.empty_like(out) if aliases else out
    with torch_device_fn.device(a.device):
        _multiply_planes(a, b, target, kernel, k, 64 if right_transposed else 128)
    return out.copy_(target) if aliases else out


def try_interleaved_bf16_bmm(a, b, out, kernel, *, check_overlap=False):
    """Select a multiplication tile or pack operands according to their strides."""
    if (
        a.dtype != torch.bfloat16
        or b.dtype != a.dtype
        or out.dtype != a.dtype
        or not a.is_cuda
        or b.device != a.device
        or out.device != a.device
        or a.ndim != 3
        or b.ndim != 3
        or a.layout != torch.strided
        or b.layout != torch.strided
        or not out.is_contiguous()
        or a.is_neg()
        or b.is_neg()
        or out.is_neg()
    ):
        return None
    batch, m, k = a.shape
    n = b.size(2)
    if (
        b.shape[:2] != (batch, k)
        or out.shape != (batch, m, n)
        or batch < 8
        or min(m, n, k) < 64
        or batch * m * n * k < 32 * 1024**2
    ):
        return None
    right = _physical_layout(b)
    if right is None:
        return try_dense_transposed_bf16_bmm(
            a, b, out, kernel, check_overlap=check_overlap
        )
    left = _physical_layout(a)
    if left is None and not a.is_contiguous():
        return None
    # The batch index of a packed view is measured in its physical channel pitch.
    if (k * n - 1) * right[2] + batch >= 2**31:
        return None
    if left is not None and (m * k - 1) * left[2] + batch >= 2**31:
        return None
    # Align the reduction dimension for transposed weights. Padding is kept
    # only when its storage cost is small relative to the original planes.
    lhs_shape = left[:2] if left is not None else None
    rhs_shape = right[:2]
    depth = k
    elements = k * n + (m * k if left is not None else 0)
    if left is not None and right[3] and k % 32:
        mp, kp, np = (triton.cdiv(v, 32) * 32 for v in (m, k, n))
        padded = (mp + np) * kp
        if 4 * padded <= 5 * elements and padded * a.element_size() <= _WORKSPACE_BYTES:
            lhs_shape = (kp, mp) if left[3] else (mp, kp)
            rhs_shape = (np, kp)
            elements, depth = padded, kp
    # Each batch slice has its own base pointer. Keep offsets inside that
    # slice representable in the int32 arithmetic of the multiplication kernel.
    group = min(
        batch,
        65535,
        (2**31 - 1) // max(m * n, m * k),
        _WORKSPACE_BYTES // (a.element_size() * elements),
    )
    if group == 0:
        return None
    if group < batch and group >= 32:
        group = group // 32 * 32
    aliases = check_overlap and (
        torch._C._overlaps(out, a) or torch._C._overlaps(out, b)
    )
    target = torch.empty_like(out) if aliases else out
    tile_n = 64 if right[3] else 128
    with torch_device_fn.device(a.device):
        lhs = a.new_empty((group, *lhs_shape)) if lhs_shape is not None else None
        rhs = b.new_empty((group, *rhs_shape))
        y = rhs.mT if right[3] else rhs
        for start in range(0, batch, group):
            stop = min(start + group, batch)
            if lhs is None:
                x = a[start:stop]
                _pack_right[triton.cdiv(k * n, 64), triton.cdiv(stop - start, 32)](
                    b[start:stop], rhs, stop - start, *right[:3], num_warps=4
                )
            else:
                _pack(a[start:stop], b[start:stop], lhs, rhs, left, right)
                x = lhs.mT if left[3] else lhs
            dest = target[start:stop]
            _multiply_planes(x, y, dest, kernel, depth, tile_n)
    return out.copy_(target) if aliases else out
