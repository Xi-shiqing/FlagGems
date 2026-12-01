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
    pytest.mark.bmm,
    pytest.mark.skipif(flag_gems.vendor_name != "thead", reason="T-Head PPU"),
]


def _matrix(gen, batch, m, n, transpose):
    rows, cols = (n, m) if transpose else (m, n)
    data = torch.randn(
        rows,
        cols,
        2 * batch,
        dtype=torch.bfloat16,
        device=flag_gems.device,
        generator=gen,
    )
    view = data[:, :, 1 : batch + 1].movedim(-1, 0)
    return view.mT if transpose else view


@pytest.mark.parametrize(
    "ta,tb", [(False, False), (False, True), (True, False), (True, True)]
)
@pytest.mark.parametrize("out_api", [False, True])
def test_interleaved_bmm(ta, tb, out_api):
    gen = torch.Generator(device=flag_gems.device).manual_seed(19)
    batch, m, k, n = 17, 133, 159, 187
    a = _matrix(gen, batch, m, k, ta)
    b = _matrix(gen, batch, k, n, tb)
    mod = import_module("flag_gems.runtime.backend._thead.ops.bmm_interleaved")
    out = a.new_empty((batch, m, n))
    kwargs = {"out": out} if out_api else {}
    # Exercise a last group smaller than the workspace on every layout.
    with (
        flag_gems.use_gems(),
        patch.object(mod, "_WORKSPACE_BYTES", 5 * 2 * (m * k + k * n)),
    ):
        with patch.object(mod, "try_interleaved_bf16_bmm", return_value=None):
            original = torch.bmm(a, b)
        with patch.object(mod, "_pack", wraps=mod._pack) as packed:
            actual = torch.bmm(a, b, **kwargs)
            # Each call rearranges both operands for one disjoint batch slice.
            chunks = [call.args[0].size(0) for call in packed.call_args_list]
            assert sum(chunks) == batch and min(chunks) > 0 and max(chunks) <= 5
            for call in packed.call_args_list:
                lhs, rhs = call.args[2:4]
                assert (
                    lhs.numel() + rhs.numel()
                ) * lhs.element_size() <= mod._WORKSPACE_BYTES
        if out_api:
            assert out.data_ptr() == actual.data_ptr()
        assert torch.equal(actual, original)
    for i in (0, batch - 1):
        gold = a[i, ::19].cpu().double() @ b[i, :, ::23].cpu().double()
        torch.testing.assert_close(
            actual[i, ::19, ::23].cpu().double(), gold, rtol=0.004, atol=0.001
        )


def test_interleaved_bmm_alias_and_fallbacks():
    gen = torch.Generator(device=flag_gems.device).manual_seed(3)
    batch, side = 19, 131
    a = _matrix(gen, batch, side, side, True)
    b = _matrix(gen, batch, side, side, False)
    mod = import_module("flag_gems.runtime.backend._thead.ops.bmm_interleaved")
    with flag_gems.use_gems():
        with patch.object(mod, "try_interleaved_bf16_bmm", return_value=None):
            expected = torch.bmm(a, b)
        out = a.new_empty(a.shape)
        assert mod.try_interleaved_bf16_bmm(a, b, out.mT, None) is None
        assert mod.try_interleaved_bf16_bmm(a.contiguous().mT, b, out, None) is None
        assert mod.try_interleaved_bf16_bmm(a[:2], b[:2], out[:2], None) is None
        alias = a.as_strided(out.shape, out.stride())
        actual = torch.bmm(a, b, out=alias)
        assert actual.data_ptr() == alias.data_ptr()
        assert torch.equal(actual, expected)


@pytest.mark.parametrize("transpose_right", [False, True])
@pytest.mark.parametrize("alias", [False, True])
def test_only_right_operand_needs_packing(transpose_right, alias):
    gen = torch.Generator(device=flag_gems.device).manual_seed(73)
    batch, m, k = 23, 167, 151
    n = k if alias else 127
    a = torch.randn(
        batch, m, k, device=flag_gems.device, dtype=torch.bfloat16, generator=gen
    )
    b = _matrix(gen, batch, k, n, transpose_right)
    mod = import_module("flag_gems.runtime.backend._thead.ops.bmm_interleaved")
    with flag_gems.use_gems():
        with patch.object(mod, "try_interleaved_bf16_bmm", return_value=None):
            expected = torch.bmm(a, b)
        # The cap fits only a fraction of the batch. In-place out must retain
        # every input until all groups have completed.
        with patch.object(mod, "_WORKSPACE_BYTES", 5 * k * n * a.element_size()):
            kernel = import_module("flag_gems.ops.bmm").bmm_kernel.jit_function
            dest = a.new_empty((batch, m, n))
            assert mod.try_interleaved_bf16_bmm(a, b, dest, kernel) is dest
            assert torch.equal(dest, expected)
            assert torch.equal(torch.bmm(a, b), expected)
            if alias:
                dest = a
            assert torch.bmm(a, b, out=dest) is dest
            assert torch.equal(dest, expected)


def test_interleaved_bmm_backward():
    gen = torch.Generator(device=flag_gems.device).manual_seed(91)
    a = _matrix(gen, 17, 141, 133, False).detach().requires_grad_()
    b = _matrix(gen, 17, 133, 163, True).detach().requires_grad_()
    upstream = _matrix(gen, 17, 141, 163, False)
    mod = import_module("flag_gems.runtime.backend._thead.ops.bmm_interleaved")
    with flag_gems.use_gems():
        with patch.object(mod, "try_interleaved_bf16_bmm", return_value=None):
            expected = torch.autograd.grad(torch.bmm(a, b), (a, b), upstream)
        actual = torch.autograd.grad(torch.bmm(a, b), (a, b), upstream)
        assert all(torch.equal(x, y) for x, y in zip(actual, expected))
