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

"""Constant padding and cropping of the row axis for four 32-channel heads."""

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn


@triton.jit
def _pad_channels(
    x,
    out,
    fill,
    n: tl.constexpr,
    m: tl.constexpr,
    left: tl.constexpr,
    batch_stride: tl.constexpr,
    head_stride: tl.constexpr,
    row_stride: tl.constexpr,
    rows: tl.constexpr,
    heads: tl.constexpr,
):
    row = tl.program_id(0) * rows + tl.arange(0, rows)
    batch = tl.program_id(2)
    packed = tl.arange(0, heads * 32)
    head = tl.program_id(1) * heads + packed // 32
    channel = packed % 32

    src_row = row - left
    valid = (src_row >= 0) & (src_row < n)
    src = batch * batch_stride + src_row[:, None] * row_stride
    dst = batch * (4 * m * 32) + row[:, None] * 32
    values = tl.load(
        x + src + (head * head_stride + channel)[None, :], valid[:, None], other=0.0
    )
    tl.store(
        out + dst + (head * m * 32 + channel)[None, :],
        tl.where(valid[:, None], values, fill),
        row[:, None] < m,
    )


def try_pad_rows(x, pad, value):
    if (
        not isinstance(pad, (tuple, list))
        or len(pad) != 4
        or pad[0] != 0
        or pad[1] != 0
        or not isinstance(value, (float, int))
        or not x.is_cuda
        or x.layout != torch.strided
        or x.is_nested
        or x.ndim != 4
        or x.dtype != torch.float32
        or x.is_neg()
        or x.has_names()
    ):
        return None

    batch, heads, n, channels = x.shape
    left, right = pad[2:]
    if (
        heads != 4
        or channels != 32
        or not 1 <= batch <= 8
        or not 128 <= n <= 4096
        or not isinstance(left, int)
        or not isinstance(right, int)
        or not 1 <= n + left + right <= 4096
        or left < -n
        or right < -n
        or max(abs(left), abs(right)) > 128
        or not (left or right)
        or x.stride(-1) != 1
        or x.stride(0) > (1 << 25)
    ):
        return None

    if x.stride(1) == 32 and x.stride(2) == 128:
        rows, heads_per_block = 32, 4
    elif x.is_contiguous():
        rows, heads_per_block = 64, 1
    else:
        return None

    m = n + left + right
    out = torch.empty((batch, heads, m, channels), dtype=x.dtype, device=x.device)
    with torch_device_fn.device(x.device):
        _pad_channels[(triton.cdiv(m, rows), heads // heads_per_block, batch)](
            x,
            out,
            value,
            n,
            m,
            left,
            *x.stride()[:3],
            rows,
            heads_per_block,
            num_warps=4,
            num_stages=1,
        )
    return out
