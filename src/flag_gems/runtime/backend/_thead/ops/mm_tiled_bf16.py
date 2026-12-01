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

"""Dense BF16 matrix products for tall matrices and long transposed reductions."""

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn


def _tall_tile(m, k, n, transposed):
    # Stream at least 16 MiB of BF16 input/output and amortize weight reads
    # across many row tiles. Keep poorly aligned channels on the general GEMM.
    if (
        min(k, n) < 32
        or m < max(4096, 4 * k, 4 * n)
        or m * (k + n) < 1 << 23
        or k % 16
        or n % 16
    ):
        return None
    if transposed:
        if n <= 64:
            return (128, 64, 32, 4, 3, 1)
        # A shallow reduction can finish in one pass while two column panels
        # share the activation tile. Avoid padding away that extra work.
        if 96 <= k <= 128 and n >= 256 and 5 * n >= 4 * triton.cdiv(n, 256) * 256:
            return (128, 256, 128, 8, 3, 4)
        return (128, 128, 64, 4, 3, 8)
    bn = 256 if n >= 256 else (128 if n >= 128 else 64)
    # On a row-major weight this tile loads a whole panel of output columns.
    # Use the general GEMM if more than a fifth of those columns are padding.
    if 5 * n < 4 * triton.cdiv(n, bn) * bn:
        return None
    if bn == 256:
        return (128, bn, 32, 8, 3, 4)
    return (64, bn, 32, 4, 3, 1)


def _split_plan(m, k, n):
    # Split a deep contiguous reduction when its output alone cannot supply
    # enough blocks. Limit both the number of partials and their working set.
    # Shorter reductions retain the ordinary GEMM's accumulation order.
    if min(m, n) <= 0 or k < max(1 << 18, 16 * m, 16 * n):
        return None
    bm = 16 if m < 32 else (32 if m <= 64 else 64)
    bn = 64
    tiles = triton.cdiv(m, bm) * triton.cdiv(n, bn)
    max_splits = min(
        128,
        1024 // tiles,
        triton.cdiv(k, 2048),
        (8 * 1024 * 1024) // (m * n),
    )
    if max_splits < 2:
        return None
    splits = 1 << (max_splits.bit_length() - 1)
    return bm, bn, 32 if m < 32 else 64, splits


@triton.jit
def _tall_mm_kernel(
    A,
    B,
    C,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    STRIDE_BK: tl.constexpr,
    STRIDE_BN: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    n_tiles = tl.cdiv(N, BN)
    group_size = GROUP_M * n_tiles
    group_row = pid // group_size * GROUP_M
    group_height = tl.minimum(GROUP_M, tl.cdiv(M, BM) - group_row)
    local_id = pid % group_size
    rows = (group_row + local_id % group_height) * BM + tl.arange(0, BM)
    cols = local_id // group_height * BN + tl.arange(0, BN)
    depths = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0.0, tl.float32)
    for block in range(tl.cdiv(K, BK)):
        depth = block * BK + depths
        rows_ok = rows < M
        if K % BK:
            lhs = tl.load(
                A + rows[:, None] * K + depth[None, :],
                rows_ok[:, None] & (depth[None, :] < K),
                0.0,
            )
        else:
            lhs = tl.load(A + rows[:, None] * K + depth[None, :], rows_ok[:, None], 0.0)
        if STRIDE_BK == 1 and N >= 256:
            # Read the stored weight rows contiguously before the dot product.
            ptr = B + cols[:, None] * STRIDE_BN + depth[None, :]
            if N % BN or K % BK:
                weights = tl.load(ptr, (cols[:, None] < N) & (depth[None, :] < K), 0.0)
            else:
                weights = tl.load(ptr)
            rhs = tl.trans(weights)
        else:
            ptr = B + depth[:, None] * STRIDE_BK + cols[None, :] * STRIDE_BN
            if N % BN or K % BK:
                rhs = tl.load(ptr, (depth[:, None] < K) & (cols[None, :] < N), 0.0)
            else:
                rhs = tl.load(ptr)
        acc = tl.dot(lhs, rhs, acc, out_dtype=tl.float32)
    ptr = C + rows[:, None] * N + cols[None, :]
    if N % BN:
        tl.store(ptr, acc.to(tl.bfloat16), (rows[:, None] < M) & (cols[None, :] < N))
    else:
        tl.store(ptr, acc.to(tl.bfloat16), rows[:, None] < M)


@triton.jit
def _split_k_kernel(
    A,
    B,
    Partial,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    SPLITS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    tile = tl.program_id(0)
    row_tile, col_tile = tile // tl.cdiv(N, BN), tile % tl.cdiv(N, BN)
    split = tl.program_id(1)
    rows = row_tile * BM + tl.arange(0, BM)
    cols = col_tile * BN + tl.arange(0, BN)
    blocks_per_split: tl.constexpr = triton.cdiv(triton.cdiv(K, BK), SPLITS)
    first_k = split * blocks_per_split * BK
    offsets = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0.0, tl.float32)
    for block in range(blocks_per_split):
        depth = first_k + block * BK + offsets
        # Both source arrays have unit stride along their channels.
        lhs = tl.load(
            A + depth[:, None] * M + rows[None, :],
            (depth[:, None] < K) & (rows[None, :] < M),
            0.0,
        )
        rhs = tl.load(
            B + depth[:, None] * N + cols[None, :],
            (depth[:, None] < K) & (cols[None, :] < N),
            0.0,
        )
        acc = tl.dot(tl.trans(lhs), rhs, acc)
    tl.store(
        Partial + (split * M + rows[:, None]) * N + cols[None, :],
        acc,
        (rows[:, None] < M) & (cols[None, :] < N),
    )


@triton.jit
def _reduce_split_k(
    Partial,
    Out,
    SIZE: tl.constexpr,
    SPLITS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    split_ids = tl.arange(0, SPLITS)
    values = tl.load(
        Partial + split_ids[:, None] * SIZE + offsets[None, :],
        offsets[None, :] < SIZE,
        0.0,
    )
    total = tl.sum(values, axis=0)
    tl.store(Out + offsets, total, offsets < SIZE)


def _tall_mm(a, b, out, tile):
    m, k = a.shape
    n = b.shape[1]
    bm, bn, bk, warps, stages, group = tile
    grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn),)
    with torch_device_fn.device(a.device):
        _tall_mm_kernel[grid](
            a,
            b,
            out,
            m,
            n,
            k,
            *b.stride(),
            bm,
            bn,
            bk,
            group,
            num_warps=warps,
            num_stages=stages,
        )
    return out


def _split_k_mm(a, b, out, tile):
    m, k = a.shape
    n = b.shape[1]
    bm, bn, bk, splits = tile
    row_tiles, col_tiles = triton.cdiv(m, bm), triton.cdiv(n, bn)
    grid = (row_tiles * col_tiles, splits)
    reduction_block = 64
    with torch_device_fn.device(a.device):
        partial = torch.empty((splits, m, n), device=a.device, dtype=torch.float32)
        _split_k_kernel[grid](
            a,
            b,
            partial,
            m,
            n,
            k,
            splits,
            bm,
            bn,
            bk,
            num_warps=4,
            num_stages=2,
        )
        _reduce_split_k[(triton.cdiv(m * n, reduction_block),)](
            partial, out, m * n, splits, reduction_block, num_warps=4
        )
    return out


def try_tiled_bf16_mm(a, b, out):
    if a.dtype != torch.bfloat16 or a.ndim != 2 or b.ndim != 2:
        return None
    m, k = a.shape
    n = b.shape[1]
    # Pointer arithmetic inside these kernels uses signed 32-bit indices.
    # Leave a full tile of headroom for masked addresses on the last row.
    if min(m, n, k) == 0 or (
        max((m + 128) * k, (k + 128) * (n + 256), (m + 128) * n) >= 2**31
    ):
        return None
    if (
        b.shape[0] != k
        or b.dtype != a.dtype
        or not a.is_cuda
        or b.device != a.device
        or out is None
        or out.device != a.device
        or out.dtype != a.dtype
        or out.shape != (m, n)
        or not out.is_contiguous()
        or a.is_neg()
        or b.is_neg()
        or out.is_neg()
        or a.has_names()
        or b.has_names()
        or out.has_names()
        or torch._C._overlaps(a, out)
        or torch._C._overlaps(b, out)
    ):
        return None
    if a.stride() == (1, m) and b.is_contiguous():
        plan = _split_plan(m, k, n)
        if plan is not None:
            return _split_k_mm(a, b, out, plan)
        return None
    if not a.is_contiguous():
        return None
    transposed = b.stride() == (1, k)
    if not transposed and not b.is_contiguous():
        return None
    tile = _tall_tile(m, k, n, transposed)
    if tile is not None:
        return _tall_mm(a, b, out, tile)
    return None
