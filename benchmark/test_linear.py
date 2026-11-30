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

from . import base, consts


class LinearBenchmark(base.BlasBenchmark):
    def get_tflops(self, op, *args, **kwargs):
        input_tensor = args[0]
        weight = args[1]
        batch = input_tensor.shape[0]
        out_features = weight.shape[0]
        in_features = weight.shape[1]
        bias = args[2] if len(args) > 2 else kwargs.get("bias")
        return batch * out_features * (2 * in_features + int(bias is not None))


def _input_fn(b, m, n, k, dtype, device, b_column_major):
    input_tensor = torch.randn([m, k], dtype=dtype, device=device)
    weight = torch.randn([n, k], dtype=dtype, device=device)
    bias = torch.randn([n], dtype=dtype, device=device)
    yield input_tensor, weight, bias


@pytest.mark.linear
def test_linear():
    bench = LinearBenchmark(
        op_name="linear",
        input_fn=_input_fn,
        torch_op=torch.nn.functional.linear,
        dtypes=consts.FLOAT_DTYPES,
    )

    bench.run()


class SquareAutocastBenchmark(LinearBenchmark):
    def set_shapes(self, shape_file_path=None):
        self.shapes = [(1, m, k, k) for m in (242, 256) for k in (256, 384)]


def _autocast_inputs(b, m, n, k, dtype, device, b_column_major):
    yield torch.randn((m, k), dtype=dtype, device=device), torch.randn(
        (n, k), dtype=torch.float32, device=device
    )


@pytest.mark.linear
@pytest.mark.skipif(flag_gems.vendor_name != "thead", reason="T-Head PPU autocast")
def test_square_bf16_linear_autocast():
    bench = SquareAutocastBenchmark(
        op_name="linear",
        input_fn=_autocast_inputs,
        torch_op=torch.nn.functional.linear,
        dtypes=[torch.bfloat16],
    )
    with (
        torch.no_grad(),
        torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False),
    ):
        bench.run()
