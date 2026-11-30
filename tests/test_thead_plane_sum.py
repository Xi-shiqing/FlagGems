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

import math
from importlib import import_module

import pytest
import torch

import flag_gems


@pytest.mark.sum_dim
@pytest.mark.skipif(flag_gems.vendor_name != "thead", reason="T-Head plane reduction")
@pytest.mark.parametrize(
    "shape,axes,keepdim,dtype",
    [
        ((1, 1901, 1901), (-1, -2), False, torch.float32),
        ((1, 1807, 1807), (1, 2), True, torch.bool),
        ((3, 513, 515), (2, 1), True, torch.float32),
        ((2, 512, 512), (1, -1), False, torch.bool),
    ],
)
def test_large_plane_sum(shape, axes, keepdim, dtype):
    vendor = import_module(flag_gems.sum_dim.__module__)
    rng = torch.Generator().manual_seed(6711)
    flat = torch.rand(math.prod(shape) + 1, generator=rng)
    data = flat[1:].view(shape) - 0.45
    if dtype == torch.bool:
        data = data > 0.0
    x = torch.empty(data.numel() + 1, device=flag_gems.device, dtype=dtype)[1:].view(
        shape
    )
    x.copy_(data).requires_grad_(dtype == torch.float32)
    assert vendor._can_split_planes(x, axes, None)
    ref_dtype = torch.int64 if dtype == torch.bool else torch.float64
    expected = data.sum(axes, keepdim, dtype=ref_dtype)
    with flag_gems.use_gems(include=["sum_dim"]):
        actual = torch.sum(x, axes, keepdim)
        assert actual.shape == expected.shape and actual.is_contiguous()
        if dtype == torch.bool:
            assert actual.dtype == torch.int64 and torch.equal(actual.cpu(), expected)
        else:
            assert actual.dtype == torch.float32
            torch.testing.assert_close(
                actual.detach().double().cpu(), expected, rtol=2e-6, atol=1e-4
            )
            weights = torch.arange(1, shape[0] + 1, device=x.device, dtype=x.dtype)
            (grad,) = torch.autograd.grad(actual, (x,), weights.reshape_as(actual))
            assert torch.equal(grad, weights.view(-1, 1, 1).expand_as(x))


@pytest.mark.sum_dim
@pytest.mark.skipif(flag_gems.vendor_name != "thead", reason="T-Head plane reduction")
def test_plane_sum_fallback_and_special_values():
    vendor = import_module(flag_gems.sum_dim.__module__)
    x = torch.zeros(1, 512, 513, device=flag_gems.device)
    assert not vendor._can_split_planes(x, (0, 2), None)
    assert not vendor._can_split_planes(x, (1, 1), None)
    assert not vendor._can_split_planes(x, (1, 5), None)
    assert not vendor._can_split_planes(x.transpose(1, 2), (1, 2), None)
    assert not vendor._can_split_planes(x[:, :1], (1, 2), None)
    assert not vendor._can_split_planes(x, (1, 2), torch.float64)
    x[0, 0, 0] = float("inf")
    with flag_gems.use_gems():
        assert torch.sum(x, (1, 2)).item() == float("inf")
        x[0, -1, -1] = -float("inf")
        assert torch.sum(x, (1, 2)).isnan().item()
