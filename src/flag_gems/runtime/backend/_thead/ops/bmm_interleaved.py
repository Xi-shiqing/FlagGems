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

# Bound the two scratch buffers together, including on long sequences.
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
def _pack_planes(
    src,
    dst,
    positions: tl.constexpr,
    batch,
    pitch: tl.constexpr,
    ROWS: tl.constexpr,
    CHANNELS: tl.constexpr,
):
    pos = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    chan = tl.program_id(1) * CHANNELS + tl.arange(0, CHANNELS)
    valid = (pos[:, None] < positions) & (chan[None, :] < batch)
    tile = tl.load(src + pos[:, None] * pitch + chan[None, :], valid, other=0)
    tl.store(
        dst + chan[:, None] * positions + pos[None, :], tl.trans(tile), tl.trans(valid)
    )


def _pack(t, buf, layout):
    rows, cols, pitch, transposed = layout
    batch = t.size(0)
    dst = buf[:batch]
    _pack_planes[(triton.cdiv(rows * cols, 64), triton.cdiv(batch, 32))](
        t, dst, rows * cols, batch, pitch, 64, 32, num_warps=4
    )
    return dst.mT if transposed else dst


def try_interleaved_bf16_bmm(a, b, out, kernel, *, check_overlap=False):
    """Pack two batch-minor views, then run the existing BF16/FP32 BMM reduction."""
    if (
        a.dtype != torch.bfloat16
        or b.dtype != a.dtype
        or out.dtype != a.dtype
        or not a.is_cuda
        or b.device != a.device
        or out.device != a.device
        or a.ndim != 3
        or b.ndim != 3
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
    left = _physical_layout(a)
    right = _physical_layout(b)
    if left is None or right is None:
        return None
    # The source offsets and those in the existing BMM kernel use int32.
    if (
        max((m * k - 1) * left[2] + batch, (k * n - 1) * right[2] + batch, m * n)
        >= 2**31
    ):
        return None
    group = min(batch, _WORKSPACE_BYTES // (a.element_size() * (m * k + k * n)))
    if group == 0:
        return None
    if group < batch and group >= 32:
        group = group // 32 * 32
    if group * m * n >= 2**31:
        return None
    aliases = check_overlap and (
        torch._C._overlaps(out, a) or torch._C._overlaps(out, b)
    )
    target = torch.empty_like(out) if aliases else out
    tile_m = 128
    tile_n = 64 if right[3] else 128
    with torch_device_fn.device(a.device):
        lhs = a.new_empty((group, *left[:2]))
        rhs = b.new_empty((group, *right[:2]))
        for start in range(0, batch, group):
            stop = min(start + group, batch)
            x = _pack(a[start:stop], lhs, left)
            y = _pack(b[start:stop], rhs, right)
            dest = target[start:stop]
            kernel[triton.cdiv(m, tile_m), triton.cdiv(n, tile_n), stop - start](
                x,
                y,
                dest,
                m,
                n,
                k,
                *x.stride(),
                *y.stride(),
                *dest.stride(),
                TILE_M=tile_m,
                TILE_N=tile_n,
                TILE_K=32,
                GROUP_M=1,
                DIVISIBLE_M=m % tile_m == 0,
                DIVISIBLE_N=n % tile_n == 0,
                DIVISIBLE_K=k % 32 == 0,
                IS_FP64=False,
                num_warps=8,
                num_stages=3,
            )
    return out.copy_(target) if aliases else out
