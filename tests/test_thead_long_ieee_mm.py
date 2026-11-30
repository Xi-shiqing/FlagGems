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

import sys
from contextlib import ExitStack
from importlib import import_module
from unittest.mock import patch

import pytest
import torch

import flag_gems

pytestmark = [
    pytest.mark.mm,
    pytest.mark.skipif(flag_gems.vendor_name != "thead", reason="T-Head PPU"),
]


@pytest.mark.parametrize(
    "m,n,k,order,route",
    [
        (4, 16, 200001, "ft", True),
        (4, 16, 262144, "tf", True),
        (16, 1, 201117, "tf", True),
        (16, 256, 55000, "tf", True),
        (16, 256, 58564, "ft", True),
        (16, 256, 65536, "tt", True),
        (16, 256, 55555, "out", True),
        (4, 16, 204800, "tf32", False),
        (16, 256, 55440, "out_t", False),
        (4, 16, 204800, "alias", False),
        (4, 16, 204800, "sliced", False),
        (16, 256, 96, "ft", False),
    ],
)
def test_long_projection(m, n, k, order, route):
    kernel = import_module("flag_gems.runtime.backend._thead.ops.mm_long_ieee")
    g = torch.Generator(device="cuda").manual_seed(38513)

    def draw(*shape):
        return torch.randn(shape, device="cuda", generator=g)

    a = draw(k, m).T if order.startswith("t") else draw(m, k)
    b = draw(n, k).T if order.endswith("t") else draw(k, n)
    if order == "sliced":
        a = draw(m, k * 2)[:, ::2]
    out = draw(n, m).T if order == "out_t" else draw(m, n)
    if order == "alias":
        out = a.reshape(-1)[: m * n].view(m, n)
    old = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = order == "tf32"
        if not route:
            assert kernel.try_long_ieee_mm(a, b, out, m, n, k) is None
            return
        with torch.no_grad(), flag_gems.use_gems(), ExitStack() as scope:
            seen = []
            for mod in list(sys.modules.values()):
                if str(getattr(mod, "__file__", "")).endswith(
                    "/_thead/ops/mm_fp32.py"
                ) and hasattr(mod, "try_long_ieee_mm"):

                    def spy(*args, fn=mod.try_long_ieee_mm):
                        result = fn(*args)
                        if result is not None:
                            seen.append(True)
                        return result

                    scope.enter_context(patch.object(mod, "try_long_ieee_mm", spy))
            value = torch.mm(a, b, out=out) if order == "out" else torch.mm(a, b)
            assert seen
            if order == "out":
                assert value.data_ptr() == out.data_ptr()
        truth = a.cpu().double() @ b.cpu().double()
        assert float((value.cpu().double() - truth).norm() / truth.norm()) < 2e-5
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old
