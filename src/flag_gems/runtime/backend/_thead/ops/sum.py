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

from flag_gems.ops.sum import sum_dim as generic_sum_dim
from flag_gems.runtime import torch_device_fn


@triton.jit
def _plane_partials(x, partials, length, parts: tl.constexpr, BLOCK: tl.constexpr):
    part = tl.program_id(0)
    batch = tl.program_id(1)
    offset = part * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(x + batch * length + offset, mask=offset < length, other=0)
    if x.dtype.element_ty == tl.int1:
        values = values.to(tl.int32)
    tl.store(partials + batch * parts + part, tl.sum(values, 0))


@triton.jit
def _sum_partials(partials, out, parts: tl.constexpr, BLOCK: tl.constexpr):
    batch = tl.program_id(0)
    offset = tl.arange(0, BLOCK)
    values = tl.load(partials + batch * parts + offset, offset < parts, 0)
    tl.store(out + batch, tl.sum(values, 0))


def _can_split_planes(inp, dims, dtype):
    if not (
        isinstance(dims, (tuple, list))
        and len(dims) == 2
        and inp.ndim == 3
        and inp.is_cuda
        and inp.layout == torch.strided
        and not inp.is_nested
        and not inp.is_neg()
        and not inp.has_names()
        and inp.is_contiguous()
    ):
        return False
    axes = tuple(d + 3 if d < 0 else d for d in dims)
    if axes not in ((1, 2), (2, 1)):
        return False
    if inp.dtype == torch.bool:
        expected_dtype = torch.int64
    elif inp.dtype == torch.float32:
        expected_dtype = torch.float32
    else:
        return False
    batch, rows, cols = inp.shape
    return (
        dtype in (None, expected_dtype)
        and 1 <= batch <= 8
        and (1 << 18) <= rows * cols <= (1 << 22)
    )


def sum_dim(inp, dim=None, keepdim=False, *, dtype=None):
    """Reduce each large plane in parallel and combine its partial sums in order."""
    if not _can_split_planes(inp, dim, dtype):
        return generic_sum_dim(inp, dim, keepdim, dtype=dtype)

    batch, rows, cols = inp.shape
    length = rows * cols
    block = 2048
    parts = triton.cdiv(length, block)
    is_count = inp.dtype == torch.bool
    # The bounded plane length fits in int32. ATen exposes boolean sums as int64.
    partials = torch.empty(
        (batch, parts),
        dtype=torch.int32 if is_count else torch.float32,
        device=inp.device,
    )
    out = torch.empty(
        (batch, 1, 1) if keepdim else (batch,),
        dtype=torch.int64 if is_count else torch.float32,
        device=inp.device,
    )
    with torch_device_fn.device(inp.device):
        _plane_partials[(parts, batch)](
            inp, partials, length, parts, block, num_warps=4
        )
        _sum_partials[(batch,)](
            partials, out, parts, triton.next_power_of_2(parts), num_warps=4
        )
    return out
