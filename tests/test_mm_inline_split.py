"""Exercise the thead split-K selector through the registered ATen operator."""
import sys
from contextlib import ExitStack
from unittest.mock import patch

import pytest
import torch

import flag_gems
from flag_gems.runtime import device as runtime_device


pytestmark = [
    pytest.mark.mm,
    pytest.mark.skipif(runtime_device.vendor_name != "thead", reason="thead ordered split-K"),
]


def _vendor_modules():
    return [
        m for m in tuple(sys.modules.values())
        if str(getattr(m, "__file__", "")).endswith("/runtime/backend/_thead/ops/mm_fp32.py")
        and hasattr(m, "try_inline_split")
    ]


@pytest.mark.parametrize("tf32", [False, True])
@pytest.mark.parametrize(
    ("shape", "transposed", "layout", "expected_hit"),
    [
        ((257, 128, 128), True, "contiguous", True),
        ((242, 768, 384), False, "contiguous", True),
        ((12_645, 128, 128), True, "contiguous", True),
        ((256, 128, 128), True, "transposed", False),
        ((256, 128, 128), False, "alias", False),
        ((263, 31, 29), False, "contiguous", False),
    ],
)
def test_registered_inline_mm_out(tf32, shape, transposed, layout, expected_hit):
    m, k, n = shape
    gen = torch.Generator().manual_seed(1130)
    cpu_a = torch.randn((m, k), generator=gen)
    cpu_b = torch.randn((n, k) if transposed else (k, n), generator=gen)
    cpu_b = cpu_b.T if transposed else cpu_b
    previous = torch.backends.cuda.matmul.allow_tf32
    accepted = []
    results = []
    try:
        torch.backends.cuda.matmul.allow_tf32 = tf32
        with flag_gems.use_gems():
            mods = _vendor_modules()
            assert mods, "registered thead matrix implementation missing"
            for enable in (False, True):
                with ExitStack() as stack:
                    for mod in mods:
                        original = mod.try_inline_split

                        def route(*args, saved=original):
                            result = saved(*args) if enable else None
                            if result is not None:
                                accepted.append(True)
                            return result

                        stack.enter_context(patch.object(mod, "try_inline_split", route))
                    a = cpu_a.to(flag_gems.device)
                    b = cpu_b.to(flag_gems.device)
                    if layout == "alias":
                        out = a
                    elif layout == "transposed":
                        out = torch.empty((n, m), device=a.device).T
                    else:
                        out = torch.empty((m, n), device=a.device)
                    ret = torch.mm(a, b, out=out)
                    assert ret.data_ptr() == out.data_ptr()
                    results.append(ret.detach().cpu())
        assert bool(accepted) == (expected_hit and tf32)
        torch.testing.assert_close(results[1].view(torch.int32), results[0].view(torch.int32),
                                   atol=0, rtol=0)
        ref = cpu_a[:16].double() @ cpu_b[:, :16].double()
        rel = (results[1][:16, :16].double() - ref).norm() / ref.norm()
        assert float(rel) < (0.002 if tf32 else 2e-5)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous
