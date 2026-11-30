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

"""Split a long IEEE FP32 reduction across T-Head PPU thread blocks."""

import torch
import triton
import triton.language as tl

from flag_gems.ops.tf32_precision import tf32_enabled_for_active_module
from flag_gems.runtime import torch_device_fn


@triton.jit
def _partial_products(
    A,
    B,
    Partial,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    AM: tl.constexpr,
    AK: tl.constexpr,
    BK_STRIDE: tl.constexpr,
    BN_STRIDE: tl.constexpr,
    SPLITS: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    split = tl.program_id(1)
    rows = tl.arange(0, 16)
    cols = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    lanes = tl.arange(0, 32)
    blocks_per_split: tl.constexpr = triton.cdiv(triton.cdiv(K, 32), SPLITS)
    first = split * blocks_per_split * 32
    acc = tl.full((16, BLOCK_N), 0.0, tl.float32)
    for block in range(blocks_per_split):
        depth = first + block * 32 + lanes
        lhs = tl.load(
            A + rows[:, None] * AM + depth[None, :] * AK,
            (rows[:, None] < M) & (depth[None, :] < K),
            0.0,
        )
        rhs = tl.load(
            B + depth[:, None] * BK_STRIDE + cols[None, :] * BN_STRIDE,
            (depth[:, None] < K) & (cols[None, :] < N),
            0.0,
        )
        acc = tl.dot(lhs, rhs, acc, input_precision="ieee")
    tl.store(
        Partial + split * M * N + rows[:, None] * N + cols[None, :],
        acc,
        (rows[:, None] < M) & (cols[None, :] < N),
    )


@triton.jit
def _sum_partial_products(Partial, Out, SIZE: tl.constexpr, SPLITS: tl.constexpr):
    offsets = tl.program_id(0) * 512 + tl.arange(0, 512)
    value = tl.load(Partial + offsets, offsets < SIZE, 0.0)
    for split in tl.static_range(1, SPLITS):
        value += tl.load(Partial + split * SIZE + offsets, offsets < SIZE, 0.0)
    tl.store(Out + offsets, value, offsets < SIZE)


def try_long_ieee_mm(a, b, out, m, n, k):
    if 200_000 <= k <= 262_144 and (m, n) in ((4, 16), (16, 1)):
        width, splits = 16, 256
    elif 55_000 <= k <= 65_536 and (m, n) == (16, 256):
        width, splits = 32, 128
    else:
        return None
    if (
        not a.is_cuda
        or a.device != b.device
        or a.device != out.device
        or a.dtype != torch.float32
        or b.dtype != a.dtype
        or out.dtype != a.dtype
        or a.layout != torch.strided
        or b.layout != torch.strided
        or out.layout != torch.strided
        or a.shape != (m, k)
        or b.shape != (k, n)
        or out.shape != (m, n)
        or a.stride() not in ((k, 1), (1, m))
        or b.stride() not in ((n, 1), (1, k))
        or not out.is_contiguous()
        or a.is_neg()
        or b.is_neg()
        or out.is_neg()
        or tf32_enabled_for_active_module()
        or torch._C._overlaps(a, out)
        or torch._C._overlaps(b, out)
    ):
        return None
    with torch_device_fn.device(a.device):
        partial = torch.empty((splits, m, n), dtype=out.dtype, device=out.device)
        _partial_products[(triton.cdiv(n, width), splits)](
            a,
            b,
            partial,
            m,
            n,
            k,
            *a.stride(),
            *b.stride(),
            splits,
            width,
            num_warps=4,
            num_stages=2,
        )
        _sum_partial_products[(triton.cdiv(m * n, 512),)](
            partial,
            out,
            m * n,
            splits,
            num_warps=4,
            num_stages=1,
        )
    return out
