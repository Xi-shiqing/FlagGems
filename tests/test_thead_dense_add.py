from contextlib import ExitStack
import sys
from unittest.mock import patch

import pytest
import torch

import flag_gems


pytestmark = pytest.mark.skipif(flag_gems.vendor_name != "thead", reason="PPU dense addition")


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("kind", ["dense", "offset", "transpose", "broadcast", "alpha", "empty"])
def test_registered_add(dtype, kind):
    gen = torch.Generator().manual_seed(324)
    a, b = [torch.randn((3, 257), generator=gen).to(dtype) for _ in range(2)]
    a[0, :5] = torch.tensor([0., -0., float("nan"), float("inf"), 2.**-127], dtype=dtype)
    b[0, :5] = torch.tensor([-0., -0., 1., float("-inf"), -2.**-127], dtype=dtype)
    a, b = a.to(flag_gems.device), b.to(flag_gems.device)
    if kind == "offset":
        a, b = a.reshape(-1)[1:], b.reshape(-1)[1:]
    elif kind == "transpose":
        a, b = a.T, b.T
    elif kind == "broadcast":
        b = b[:1]
    elif kind == "empty":
        a,b = a[:0], b[:0]
    alpha = 2 if kind == "alpha" else 1
    with flag_gems.use_gems(), ExitStack() as scope:
        mods = [mod for mod in tuple(sys.modules.values())
                if str(getattr(mod, "__file__", "")).endswith("/_thead/ops/add.py")]
        assert mods
        hits = []
        with ExitStack() as off:
            for mod in mods:
                off.enter_context(patch.object(mod, "try_dense_add", return_value=None))
            before = torch.add(a, b, alpha=alpha)
        for mod in mods:
            original = mod.try_dense_add
            def count(*args, fn=original):
                out = fn(*args)
                if out is not None:
                    hits.append(True)
                return out
            scope.enter_context(patch.object(mod, "try_dense_add", count))
        current = torch.add(a, b, alpha=alpha)
        assert bool(hits) == (kind in ("dense", "offset"))
        assert before.stride() == current.stride()
        bits = torch.int32 if dtype == torch.float32 else torch.int16
        assert torch.equal(current.cpu().view(bits), before.cpu().view(bits))
