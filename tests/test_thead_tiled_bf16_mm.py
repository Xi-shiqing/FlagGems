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

"""Native ATen entry points, precision against CPU FP64, and unhandled layouts."""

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
    "m,k,n,at,bt,out,hit",
    [
        (60025, 256, 256, False, False, False, True),
        (60025, 256, 256, False, True, True, True),
        (60025, 256, 1024, False, False, True, True),
        (60025, 256, 1024, False, True, False, True),
        (60025, 1024, 256, False, True, True, True),
        (58564, 256, 256, False, True, False, True),
        (65536, 256, 256, False, False, True, True),
        (65536, 256, 256, False, True, True, True),
        (58564, 256, 1024, False, True, True, True),
        (65536, 256, 1024, False, True, False, True),
        (65536, 1024, 256, False, False, False, True),
        (495616, 128, 512, False, True, False, True),
        (524288, 128, 512, False, True, True, True),
        (524288, 512, 128, False, False, True, True),
        (58564, 128, 64, False, True, False, True),
        (65536, 128, 64, False, True, True, True),
        (495616, 128, 64, False, True, True, True),
        (524288, 128, 64, False, True, False, True),
        (58564, 128, 64, False, False, True, True),
        (58000, 128, 64, False, True, False, True),
        (256, 58564, 256, True, False, False, False),
        (256, 65536, 256, True, False, True, False),
        (8, 65536, 256, True, False, True, False),
        (64, 495616, 128, True, False, False, True),
        (64, 524288, 128, True, False, True, True),
        (512, 495616, 128, True, False, True, True),
        (512, 524288, 128, True, False, False, True),
        (64, 495616, 128, False, False, True, False),
        (242, 384, 384, False, True, True, False),
        (58564, 256, 192, False, True, False, True),
        (256, 58564, 256, False, False, True, False),
        (270119, 208, 176, False, True, True, True),
        (393401, 144, 352, False, False, False, False),
        (181337, 208, 240, False, False, True, True),
        (163789, 224, 80, False, True, False, True),
        (97, 71391, 193, True, False, True, False),
        (31, 16391, 95, True, False, False, False),
        (97, 401399, 193, True, False, True, True),
        (80, 87377, 112, True, True, True, False),
        (8791, 384, 192, False, True, False, False),
        (78137, 97, 193, False, False, True, False),
        (48119, 96, 496, False, True, True, True),
        (45301, 128, 448, False, True, False, True),
        (71353, 112, 480, False, True, False, True),
        (34709, 128, 256, False, True, True, True),
        (54911, 112, 272, False, True, False, True),
    ],
)
def test_mm(m, k, n, at, bt, out, hit):
    gen = torch.Generator(device=flag_gems.device).manual_seed(118)

    def source(r, c, t):
        x = torch.randn(
            (c, r) if t else (r, c),
            device=flag_gems.device,
            dtype=torch.bfloat16,
            generator=gen,
        )
        return x.T if t else x

    a, b = source(m, k, at), source(k, n, bt)
    with flag_gems.use_gems(), torch.no_grad():
        tiled = import_module("flag_gems.runtime.backend._thead.ops.mm_tiled_bf16")
        modules = [
            q
            for q in tuple(sys.modules.values())
            if str(getattr(q, "__file__", "")).endswith(
                ("/_thead/ops/mm.py", "/_thead/ops/mm_tiled_bf16.py")
            )
            and hasattr(q, "try_tiled_bf16_mm")
        ]
        assert modules

        def run():
            if not out:
                return torch.mm(a, b)
            dst = torch.empty(m, n, device=a.device, dtype=a.dtype)
            actual = torch.mm(a, b, out=dst)
            assert actual.data_ptr() == dst.data_ptr()
            return actual

        with ExitStack() as off:
            for mod in modules:
                off.enter_context(
                    patch.object(mod, "try_tiled_bf16_mm", return_value=None)
                )
            base = run()
        used = []
        with ExitStack() as on:
            for mod in modules:

                def observe(*args, fn=mod.try_tiled_bf16_mm, **kwargs):
                    value = fn(*args, **kwargs)
                    if value is not None:
                        used.append(True)
                    return value

                on.enter_context(patch.object(mod, "try_tiled_bf16_mm", observe))
            actual = run()
            assert bool(used) == hit
            if hit and k > 50000:
                assert torch.equal(actual, run())
        generic = import_module("flag_gems.ops.mm")
        with patch.object(
            tiled, "try_tiled_bf16_mm", wraps=tiled.try_tiled_bf16_mm
        ) as route:
            if out:
                dst = torch.empty_like(actual)
                direct = generic.mm_out(a, b, out=dst)
                assert direct.data_ptr() == dst.data_ptr()
            else:
                direct = generic.mm(a, b)
            if hit:
                route.assert_called_once()
        if hit:
            assert torch.equal(direct, actual)
    assert actual.dtype == base.dtype and actual.stride() == base.stride()
    ids = torch.tensor([0, 1, m // 2, m - 1], device=a.device)
    take = torch.tensor([0, 1, n // 2, n - 1], device=b.device)
    gold = a[ids, :].cpu().double() @ b[:, take].cpu().double()
    got = actual[ids[:, None], take[None, :]].cpu().double()
    torch.testing.assert_close(got, gold, rtol=0.005, atol=0.01)
    sampled_direct = direct[ids[:, None], take[None, :]].cpu().double()
    torch.testing.assert_close(sampled_direct, gold, rtol=0.005, atol=0.01)
    if k <= 1024 or not hit:
        assert torch.equal(actual, base)
    else:
        err = (actual.float() - base.float()).norm() / base.float().norm()
        assert float(err) < 0.004


def test_tiled_mm_declines_aliases_and_strided_out():
    from flag_gems.runtime.backend._thead.ops.mm_tiled_bf16 import try_tiled_bf16_mm

    m, k = 58564, 256
    a = torch.empty((m, k), device=flag_gems.device, dtype=torch.bfloat16)
    b = torch.empty((k, k), device=a.device, dtype=a.dtype)
    assert try_tiled_bf16_mm(a, b, a) is None
    assert try_tiled_bf16_mm(a, b, None) is None
    assert try_tiled_bf16_mm(a, b, a[:k]) is None
    assert try_tiled_bf16_mm(a, b, a.new_empty((k, m)).T) is None
