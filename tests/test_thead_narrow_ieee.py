import sys
from contextlib import ExitStack
from unittest.mock import patch

import pytest
import torch

import flag_gems

pytestmark = pytest.mark.mm


@pytest.mark.skipif(flag_gems.vendor_name != "thead", reason="T-Head IEEE FP32")
@pytest.mark.parametrize("m,k,n", [(56001, 256, 16), (225001, 16, 4)])
@pytest.mark.parametrize("transpose", [True, False])
def test_strict_narrow_mm(m, k, n, transpose):
    generator = torch.Generator().manual_seed(11304)
    a = torch.randn(m, k, generator=generator).to(flag_gems.device)
    b = torch.randn((n, k) if transpose else (k, n), generator=generator).to(a.device)
    if transpose:
        b = b.T
    prev = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        with flag_gems.use_gems(), torch.no_grad():
            mods = [
                mod
                for mod in tuple(sys.modules.values())
                if str(getattr(mod, "__file__", "")).endswith(
                    "/_thead/ops/mm_inline_split.py"
                )
                and hasattr(mod, "ieee_narrow_tiles")
            ]
            assert mods
            with ExitStack() as off:
                for mod in mods:
                    off.enter_context(
                        patch.object(mod, "ieee_narrow_tiles", return_value=None)
                    )
                ref = torch.mm(a, b)
            hits = []
            with ExitStack() as on:
                for mod in mods:

                    def observe(*args, fn=mod.ieee_narrow_tiles):
                        result = fn(*args)
                        if result is not None:
                            hits.append(result)
                        return result

                    on.enter_context(patch.object(mod, "ieee_narrow_tiles", observe))
                actual = torch.mm(a, b)
            assert hits and torch.equal(actual.view(torch.int32), ref.view(torch.int32))
            expect = a[:13].cpu().double() @ b.cpu().double()
            torch.testing.assert_close(
                actual[:13].cpu().double(), expect, rtol=1e-5, atol=1e-5
            )
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev
