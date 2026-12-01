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


def mm_input_fn(b, m, n, k, cur_dtype, device, b_column_major):
    inp1 = torch.randn([m, k], dtype=cur_dtype, device=device)
    if b_column_major:
        inp2 = torch.randn([n, k], dtype=cur_dtype, device=device)
        yield inp1, inp2.t()
    else:
        inp2 = torch.randn([k, n], dtype=cur_dtype, device=device)
        yield inp1, inp2


@pytest.mark.mm
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_mm():
    bench = base.BlasBenchmark(
        op_name="mm",
        input_fn=mm_input_fn,
        torch_op=torch.Tensor.mm,
        dtypes=consts.FLOAT_DTYPES,
    )

    bench.run()


class MmSelfTransposeBenchmark(base.GenericBenchmark2DOnly):
    DEFAULT_METRICS = consts.DEFAULT_METRICS[:] + ["tflops"]

    def set_more_shapes(self):
        return []

    def get_tflops(self, op, *args, **kwargs):
        m, k = args[0].shape
        return 2 * m * m * k


def _input_fn(shape, cur_dtype, device):
    m, k = shape
    inp = torch.randn([k, m], dtype=cur_dtype, device=device).t()

    yield inp,


def torch_mm_self_transpose(inp):
    return torch.mm(inp, inp.t())


@pytest.mark.mm_self_transpose
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_mm_self_transpose_benchmark():
    bench = MmSelfTransposeBenchmark(
        op_name="mm_self_transpose",
        input_fn=_input_fn,
        torch_op=torch_mm_self_transpose,
        dtypes=consts.FLOAT_DTYPES,
    )

    bench.run()


def mm_out_input_fn(b, m, n, k, cur_dtype, device, b_column_major):
    inp1 = torch.randn([m, k], dtype=cur_dtype, device=device)
    if b_column_major:
        inp2 = torch.randn([n, k], dtype=cur_dtype, device=device)
        out = torch.empty([m, n], dtype=cur_dtype, device=device)
        yield inp1, inp2.t(), {"out": out}
    else:
        inp2 = torch.randn([k, n], dtype=cur_dtype, device=device)
        out = torch.empty([m, n], dtype=cur_dtype, device=device)
        yield inp1, inp2, {"out": out}


@pytest.mark.mm_out
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_mm_out():
    bench = base.BlasBenchmark(
        op_name="mm_out",
        input_fn=mm_out_input_fn,
        torch_op=torch.mm,
        dtypes=consts.FLOAT_DTYPES,
    )

    bench.run()


class TheadTransposedMmBenchmark(base.Benchmark):
    DEFAULT_SHAPE_DESC = "M, K, N, transpose A, transpose B"
    DEFAULT_SHAPES = [
        (60025, 256, 256, False, False),
        (60025, 256, 256, False, True),
        (60025, 256, 1024, False, False),
        (60025, 256, 1024, False, True),
        (58564, 256, 256, False, True),
        (65536, 256, 256, False, True),
        (65536, 256, 256, False, False),
        (58564, 256, 1024, False, True),
        (65536, 256, 1024, False, True),
        (495616, 128, 512, False, True),
        (524288, 128, 512, False, True),
        (58564, 128, 64, False, True),
        (65536, 128, 64, False, True),
        (495616, 128, 64, False, True),
        (524288, 128, 64, False, True),
        (256, 58564, 256, True, False),
        (8, 65536, 256, True, False),
        (64, 495616, 128, True, False),
        (64, 524288, 128, True, False),
        (512, 495616, 128, True, False),
        (512, 524288, 128, True, False),
        (270119, 208, 176, False, True),
        (393401, 144, 352, False, False),
        (97, 401399, 193, True, False),
        (8791, 384, 192, False, False),
    ]

    def get_input_iter(self, dtype):
        for m, k, n, left_transposed, right_transposed in self.shapes:
            lhs_shape = (k, m) if left_transposed else (m, k)
            rhs_shape = (n, k) if right_transposed else (k, n)
            lhs = torch.randn(lhs_shape, dtype=dtype, device=self.device)
            rhs = torch.randn(rhs_shape, dtype=dtype, device=self.device)
            yield lhs.T if left_transposed else lhs, rhs.T if right_transposed else rhs


@pytest.mark.mm
@pytest.mark.skipif(flag_gems.vendor_name != "thead", reason="T-Head PPU")
def test_thead_tiled_bf16_mm():
    TheadTransposedMmBenchmark(
        op_name="thead_tiled_bf16_mm", torch_op=torch.mm, dtypes=[torch.bfloat16]
    ).run()


class TheadLongIeeeMmBenchmark(TheadTransposedMmBenchmark):
    DEFAULT_SHAPES = [
        (4, 231296, 16, False, True),
        (16, 231296, 1, True, False),
        (16, 58564, 256, True, False),
        (16, 65536, 256, True, True),
    ]


@pytest.mark.mm
@pytest.mark.skipif(flag_gems.vendor_name != "thead", reason="T-Head PPU")
def test_thead_long_ieee_mm():
    previous = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        TheadLongIeeeMmBenchmark(
            op_name="thead_long_ieee_mm", torch_op=torch.mm, dtypes=[torch.float32]
        ).run()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous


class TheadTf32WeightBenchmark(TheadTransposedMmBenchmark):
    DEFAULT_SHAPES = [
        (421, 320, 593, False, True),
        (610, 768, 1536, False, True),
        (1225, 768, 768, False, True),
        (3419, 544, 704, False, True),
        (6090, 768, 1536, False, True),
    ]


@pytest.mark.mm
@pytest.mark.skipif(flag_gems.vendor_name != "thead", reason="T-Head PPU")
def test_thead_tf32_weight_mm():
    previous = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        TheadTf32WeightBenchmark(
            op_name="thead_tf32_weight_mm", torch_op=torch.mm, dtypes=[torch.float32]
        ).run()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous
