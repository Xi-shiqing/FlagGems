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
from torch.nn.functional import scaled_dot_product_attention

import flag_gems
from flag_gems.ops.triangle_attention import triangle_attention

from . import base


def _torch_triangle(q, k, v, mask, bias):
    q, k, v = (x.transpose(2, 3) for x in (q, k, v))
    y = scaled_dot_product_attention(q, k, v, attn_mask=mask + bias, scale=1.0)
    return y.transpose(2, 3).contiguous()


class TriangleAttentionBenchmark(base.Benchmark):
    def get_input_iter(self, dtype):
        for groups, length, heads, dim in self.shapes:
            shape = (1, groups, length, heads, dim)
            q, k, v = (
                torch.randn(shape, device=self.device, dtype=dtype) for _ in range(3)
            )
            mask = torch.randn((1, groups, 1, 1, length), device=self.device)
            bias = torch.randn((1, 1, heads, length, length), device=self.device)
            yield q, k, v, mask, bias


@pytest.mark.triangle_attention
@pytest.mark.skipif(flag_gems.vendor_name != "thead", reason="T-Head PPU")
def test_shared_bias_rows():
    bench = TriangleAttentionBenchmark(
        op_name="triangle_attention",
        torch_op=_torch_triangle,
        dtypes=[torch.bfloat16],
    )
    bench.set_gems(triangle_attention)
    bench.run()
