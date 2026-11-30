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

import pytest
import torch

import flag_gems


@pytest.mark.pad
@pytest.mark.constant_pad_nd
@pytest.mark.skipif(flag_gems.vendor_name != "thead", reason="T-Head row padding")
@pytest.mark.parametrize(
    "batch,n,widths,layout,dtype",
    [
        (4, 1901, (48, 67), "interleaved", torch.float32),
        (1, 1807, (0, 17), "offset", torch.float32),
        (4, 2016, (-48, -67), "contiguous", torch.float32),
        (2, 137, (1, -3), "contiguous", torch.float32),
        (1, 16, (0, 4), "contiguous", torch.float32),
        (1, 1807, (48, 65), "interleaved", torch.bfloat16),
        (1, 1901, (0, 0), "contiguous", torch.float32),
        (1, 1807, (0, 17), "sliced", torch.float32),
    ],
)
def test_row_pad_forward_and_backward(batch, n, widths, layout, dtype):
    options = dict(device=flag_gems.device, dtype=dtype)
    if layout == "contiguous":
        x = torch.randn(batch, 4, n, 32, **options)
    elif layout == "sliced":
        x = torch.randn(batch, 4, n, 64, **options)[..., ::2]
    else:
        offset = int(layout == "offset")
        data = torch.randn(batch * n * 128 + offset, **options)[offset:]
        x = data.reshape(batch, n, 4, 32).transpose(1, 2)
    x.requires_grad_()
    ref = x.detach().cpu().requires_grad_()
    pad = (0, 0, *widths)
    expected = torch.nn.functional.pad(ref, pad, value=-0.25)
    upstream = torch.randn_like(expected)
    grad = torch.autograd.grad(expected, ref, upstream)[0]
    with flag_gems.use_gems():
        actual = torch.nn.functional.pad(x, pad, value=-0.25)
        got_grad = torch.autograd.grad(actual, x, upstream.to(x.device))[0]
        direct = torch.constant_pad_nd(x.detach(), pad, -0.25)
    assert actual.dtype == direct.dtype == dtype
    assert torch.equal(actual.cpu(), expected)
    assert torch.equal(direct.cpu(), expected.detach())
    assert torch.equal(got_grad.cpu(), grad)
