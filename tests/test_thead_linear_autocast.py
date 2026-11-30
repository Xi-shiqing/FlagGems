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

from importlib import import_module
from unittest.mock import patch

import pytest
import torch

import flag_gems

pytestmark = [
    pytest.mark.linear,
    pytest.mark.skipif(
        flag_gems.vendor_name != "thead" or not hasattr(torch.library, "get_kernel"),
        reason="T-Head PPU with a scoped AutocastCUDA override",
    ),
]


@pytest.mark.parametrize(
    "shape,width,case,active",
    [
        ((242,), 384, "weight_change", True),
        ((2, 128), 256, "include", True),
        ((225,), 384, "offset", True),
        ((224,), 256, "plain", False),
        ((257,), 384, "plain", False),
        ((0,), 256, "plain", False),
        ((242,), 256, "grad", False),
        ((242,), 384, "cache", False),
        ((242,), 256, "bias", False),
        ((242,), 384, "transpose", False),
        ((242,), 256, "fp32_input", False),
        ((242,), 256, "rectangular", False),
        ((242,), 384, "exclude", False),
    ],
)
def test_linear_autocast(shape, width, case, active):
    module = import_module(flag_gems.linear_autocast.__module__)
    device = flag_gems.device
    dtype = torch.float32 if case == "fp32_input" else torch.bfloat16
    weight_width = width * 2 if case == "rectangular" else width
    if case == "offset":
        x = torch.randn(shape[0] * width + 1, device=device, dtype=dtype)[1:].view(
            *shape, width
        )
    else:
        x = torch.randn(*shape, width, device=device, dtype=dtype)
    weight = torch.randn(weight_width, width, device=device)
    weight = torch.nn.Parameter(weight.T if case == "transpose" else weight)
    bias = torch.randn(weight_width, device=device) if case == "bias" else None
    x.requires_grad_(case == "grad")
    selection = {case: ["linear"]} if case in ("include", "exclude") else {}

    def run():
        y = torch.nn.functional.linear(x, weight, bias)
        if case == "grad":
            return (y, *torch.autograd.grad(y, (x, weight), torch.ones_like(y)))
        return (y,)

    with (
        flag_gems.use_gems(**selection),
        torch.set_grad_enabled(case == "grad"),
        torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=case == "cache"),
    ):
        with patch.object(module, "_eligible_rows", return_value=0):
            expected = run()
        with patch.object(module, "_projection", wraps=module._projection) as launch:
            actual = run()
        assert bool(launch.call_count) == active
        for result, reference in zip(actual, expected):
            assert (
                result.dtype == reference.dtype
                and result.stride() == reference.stride()
            )
            assert torch.equal(result, reference)
        if active:
            values = x.detach().reshape(-1, width)[:4].cpu().double()
            weights = weight.detach()[:8].cpu().bfloat16().double()
            torch.testing.assert_close(
                actual[0].reshape(-1, width)[:4, :8].cpu().double(),
                values @ weights.T,
                rtol=0.004,
                atol=0.006,
            )
        if case == "weight_change":
            weight.add_(0.25)
            changed = run()[0]
            with patch.object(module, "_eligible_rows", return_value=0):
                assert torch.equal(changed, run()[0])
            assert not torch.equal(changed, actual[0])
