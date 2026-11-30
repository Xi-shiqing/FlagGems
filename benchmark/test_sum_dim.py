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


@pytest.mark.sum_dim
def test_sum_dim():
    bench = base.UnaryReductionBenchmark(
        op_name="sum_dim", torch_op=torch.sum, dtypes=consts.FLOAT_DTYPES
    )
    bench.run()


class PlaneSumBenchmark(base.Benchmark):
    def set_shapes(self, shape_file_path=None):
        self.shapes = [(1, 1807, 1807), (1, 1901, 1901)]

    def get_input_iter(self, dtype):
        for shape in self.shapes:
            yield base.generate_tensor_input(shape, dtype, self.device), (-1, -2)


@pytest.mark.sum_dim
@pytest.mark.skipif(flag_gems.vendor_name != "thead", reason="T-Head plane reduction")
def test_plane_sum():
    PlaneSumBenchmark(
        op_name="sum_dim", torch_op=torch.sum, dtypes=[torch.float32, torch.bool]
    ).run()
