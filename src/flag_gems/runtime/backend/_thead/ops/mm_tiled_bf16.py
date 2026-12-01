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

# (K, N, right operand transposed) -> (BM, BN, BK, warps, stages, row group).
_TALL_TILES = {
    (256, 256, False): (128, 256, 32, 8, 3, 4),
    (256, 256, True): (128, 128, 64, 4, 3, 8),
    (1024, 256, False): (128, 256, 32, 8, 3, 4),
    (256, 1024, False): (128, 256, 32, 8, 3, 4),
    (256, 1024, True): (128, 128, 64, 4, 3, 8),
    (128, 512, False): (64, 128, 32, 4, 3, 8),
    (128, 512, True): (128, 256, 128, 8, 3, 4),
    (512, 128, False): (64, 128, 32, 4, 3, 1),
}

# (M, K, N) -> (BM, BN, BK, split count, warps, stages).
_SPLIT_K_TILES = {
    (256, 58564, 256): (64, 128, 64, 16, 4, 2),
    (256, 65536, 256): (64, 128, 64, 16, 4, 2),
    (8, 65536, 256): (16, 64, 32, 32, 4, 2),
}

# Very long transposed products use more depth panels and an FP32 tree
# reduction. This keeps the PPU busy even for a 64-by-128 output.
_LONG_WEIGHT_TILES = {
    (64, 495616, 128): (32, 64, 64, 128, 4, 2),
    (64, 524288, 128): (32, 64, 64, 128, 4, 2),
    (512, 495616, 128): (64, 64, 64, 64, 4, 2),
    (512, 524288, 128): (64, 64, 64, 64, 4, 2),
}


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
    n_tiles = N // BN
    group_size = GROUP_M * n_tiles
    group_row = pid // group_size * GROUP_M
    group_height = tl.minimum(GROUP_M, tl.cdiv(M, BM) - group_row)
    local_id = pid % group_size
    rows = (group_row + local_id % group_height) * BM + tl.arange(0, BM)
    cols = local_id // group_height * BN + tl.arange(0, BN)
    depths = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0.0, tl.float32)
    for block in range(K // BK):
        depth = block * BK + depths
        lhs = tl.load(A + rows[:, None] * K + depth[None, :], rows[:, None] < M, 0.0)
        if STRIDE_BK == 1 and N >= 256:
            # Read the stored weight rows contiguously before the dot product.
            weights = tl.load(B + cols[:, None] * STRIDE_BN + depth[None, :])
            rhs = tl.trans(weights)
        else:
            rhs = tl.load(B + depth[:, None] * STRIDE_BK + cols[None, :] * STRIDE_BN)
        acc = tl.dot(lhs, rhs, acc, out_dtype=tl.float32)
    tl.store(
        C + rows[:, None] * N + cols[None, :], acc.to(tl.bfloat16), rows[:, None] < M
    )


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
    PANEL_GRID: tl.constexpr,
):
    if PANEL_GRID:
        tile = tl.program_id(0)
        row_tile, col_tile = tile // (N // BN), tile % (N // BN)
        split = tl.program_id(1)
    else:
        row_tile, col_tile = tl.program_id(0), tl.program_id(1)
        split = tl.program_id(2)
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
        rhs = tl.load(B + depth[:, None] * N + cols[None, :], depth[:, None] < K, 0.0)
        acc = tl.dot(tl.trans(lhs), rhs, acc)
    tl.store(
        Partial + (split * M + rows[:, None]) * N + cols[None, :],
        acc,
        rows[:, None] < M,
    )


@triton.jit
def _reduce_split_k(
    Partial,
    Out,
    SIZE: tl.constexpr,
    SPLITS: tl.constexpr,
    BLOCK: tl.constexpr,
    TREE_REDUCE: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if TREE_REDUCE:
        split_ids = tl.arange(0, SPLITS)
        values = tl.load(
            Partial + split_ids[:, None] * SIZE + offsets[None, :],
            offsets[None, :] < SIZE,
            0.0,
        )
        total = tl.sum(values, axis=0)
    else:
        total = tl.full((BLOCK,), 0.0, tl.float32)
        for split in tl.static_range(SPLITS):
            total += tl.load(Partial + split * SIZE + offsets, offsets < SIZE, 0.0)
    tl.store(Out + offsets, total, offsets < SIZE)


def _tall_mm(a, b, out, tile):
    m, k = a.shape
    n = b.shape[1]
    bm, bn, bk, warps, stages, group = tile
    grid = (triton.cdiv(m, bm) * (n // bn),)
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


def _split_k_mm(a, b, out, tile, panel_grid):
    m, k = a.shape
    n = b.shape[1]
    bm, bn, bk, splits, warps, stages = tile
    row_tiles, col_tiles = triton.cdiv(m, bm), n // bn
    if panel_grid:
        grid = (row_tiles * col_tiles, splits)
        reduction_block = 64
    else:
        grid = (row_tiles, col_tiles, splits)
        reduction_block = 256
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
            panel_grid,
            num_warps=warps,
            num_stages=stages,
        )
        _reduce_split_k[(triton.cdiv(m * n, reduction_block),)](
            partial, out, m * n, splits, reduction_block, panel_grid, num_warps=4
        )
    return out


def _narrow_output_tile(m, k, n):
    if (k, n) == (128, 64):
        if m in (495616, 524288):
            return (128, 64, 32, 4, 3, 1)
        if m in (58564, 65536):
            return (128, 64, 64, 4, 3, 1)
    return None


def try_tiled_bf16_mm(a, b, out, *, long_weights_only=False):
    if a.dtype != torch.bfloat16 or a.ndim != 2 or b.ndim != 2:
        return None
    m, k = a.shape
    n = b.shape[1]
    key = (m, k, n)
    long_weight_tile = _LONG_WEIGHT_TILES.get(key)
    if long_weights_only and long_weight_tile is None:
        return None
    split_tile = long_weight_tile or _SPLIT_K_TILES.get(key)
    prediction_pair = m == 60025 and k == 256 and n in (256, 1024)
    pair = m in (58564, 65536) or prediction_pair
    if not pair and m not in (495616, 524288) and split_tile is None:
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
        or torch._C._overlaps(a, out)
        or torch._C._overlaps(b, out)
    ):
        return None
    if split_tile is not None:
        if a.stride() == (1, m) and b.stride() == (n, 1):
            if long_weight_tile and (a.has_names() or b.has_names() or out.has_names()):
                return None
            return _split_k_mm(
                a, b, out, split_tile, panel_grid=long_weight_tile is not None
            )
        return None
    if prediction_pair and (a.has_names() or b.has_names() or out.has_names()):
        return None
    if not a.is_contiguous():
        return None
    transposed = b.stride() == (1, k)
    if transposed:
        tile = _narrow_output_tile(m, k, n)
        if tile is not None:
            return _tall_mm(a, b, out, tile)
    if pair != (k in (256, 1024)):
        return None
    tile = _TALL_TILES.get((k, n, transposed))
    if tile is not None and (transposed or b.is_contiguous()):
        return _tall_mm(a, b, out, tile)
    return None
