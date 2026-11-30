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


@triton.jit
def _linear_kernel(
    X,
    Weight,
    Out,
    M: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid = tl.program_id(0)
    columns = K // BN
    first = pid // (4 * columns) * 4
    live = tl.minimum(tl.cdiv(M, BM) - first, 4)
    local = pid % (4 * columns)
    row = (first + local % live) * BM
    col = local // live * BN
    xb = tl.make_block_ptr(X, (M, K), (K, 1), (row, 0), (BM, BK), (1, 0))
    wb = tl.make_block_ptr(Weight, (K, K), (K, 1), (col, 0), (BN, BK), (1, 0))
    acc = tl.full((BM, BN), 0, tl.float32)
    for _ in range(K // BK):
        if M % BM:
            lhs = tl.load(xb, boundary_check=(0,), padding_option="zero")
        else:
            lhs = tl.load(xb)
        rhs = tl.load(wb).to(tl.bfloat16)
        acc = tl.dot(lhs, tl.trans(rhs), acc, out_dtype=tl.float32)
        xb = tl.advance(xb, (0, BK))
        wb = tl.advance(wb, (0, BK))
    rows = row + tl.arange(0, BM)
    cols = col + tl.arange(0, BN)
    tl.store(
        Out + rows[:, None] * K + cols[None, :], acc.to(tl.bfloat16), rows[:, None] < M
    )


def _projection(input, weight, rows):
    width = input.shape[-1]
    out = torch.empty(input.shape, device=input.device, dtype=torch.bfloat16)
    with torch_device_fn.device(input.device):
        _linear_kernel[(triton.cdiv(rows, 32) * (width // 64),)](
            input, weight, out, rows, width, 32, 64, 64, num_warps=4, num_stages=3
        )
    return out


def _eligible_rows(input, weight, bias):
    if (
        torch.is_grad_enabled()
        or bias is not None
        or input.dtype != torch.bfloat16
        or weight.dtype != torch.float32
        or not input.is_cuda
        or weight.device != input.device
        or type(input) not in (torch.Tensor, torch.nn.Parameter)
        or type(weight) not in (torch.Tensor, torch.nn.Parameter)
        or input.layout != torch.strided
        or weight.layout != torch.strided
        or input.is_nested
        or weight.is_nested
        or input.ndim < 2
        or input.shape[-1] not in (256, 384)
        or weight.shape != (input.shape[-1], input.shape[-1])
        or not input.is_contiguous()
        or not weight.is_contiguous()
        or input.is_neg()
        or weight.is_neg()
        or input.has_names()
        or weight.has_names()
        or torch.get_autocast_dtype("cuda") != torch.bfloat16
        or torch.is_autocast_cache_enabled()
        or torch._C._are_functorch_transforms_active()
        or torch.autograd.forward_ad._current_level >= 0
    ):
        return 0
    rows = input.numel() // input.shape[-1]
    return rows if 225 <= rows <= 256 else 0


# Snapshot the original precision policy before FlagGems installs the scoped override.
if hasattr(torch.library, "get_kernel"):
    _native = torch.library.get_kernel(torch.ops.aten.linear.default, "AutocastCUDA")
    _keyset = torch._C.DispatchKeySet(torch._C.DispatchKey.AutocastCUDA)

    def linear_autocast(input, weight, bias=None):
        rows = _eligible_rows(input, weight, bias)
        if rows:
            return _projection(input, weight, rows)
        return _native.call_boxed(_keyset, input, weight, bias)

else:
    # Older PyTorch versions keep their original dispatch registration.
    linear_autocast = torch.ops.aten.linear.default
