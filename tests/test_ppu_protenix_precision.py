"""Operator-only checks. No checkpoint or benchmark inputs are required."""

from importlib import import_module

import pytest
import torch

import flag_gems
from flag_gems.runtime import device as runtime_device

pytestmark = pytest.mark.skipif(
    runtime_device.vendor_name != "thead", reason="PPU arithmetic"
)


@pytest.mark.parametrize("candidate", [False, True])
def test_precision_scope(candidate):
    from flag_gems.fused import protenix
    from flag_gems.runtime.backend._thead.protenix_precision import precision_ops

    scatter = import_module("flag_gems.ops.scatter_add")
    before = scatter.scatter_add_0, protenix._PPU_GATE_EPILOGUE
    with torch.inference_mode(), pytest.raises(RuntimeError, match="intentional"):
        with precision_ops(candidate=candidate):
            assert scatter.scatter_add_0 is not before[0]
            assert protenix._PPU_GATE_EPILOGUE is not None
            raise RuntimeError("intentional")
    assert before == (scatter.scatter_add_0, protenix._PPU_GATE_EPILOGUE)


def test_precision_routing():
    from flag_gems.runtime.backend._thead.protenix_precision.carrylimit20 import (
        extra_check,
    )
    from flag_gems.runtime.backend._thead.protenix_precision.prefix_budget20 import (
        could_exceed,
    )
    from flag_gems.runtime.backend._thead.protenix_precision.split_bf16_mm import (
        partition,
    )

    for k in range(1, 2049):
        expected = sum(i % 32 != 0 for i in range(0, k, 8))
        assert could_exceed(k) == (expected > 64)
        assert extra_check(k, 8) == (k > 512)
        part = partition(133, 97, k)
        assert 0 < part <= k + 7 and part % 8 == 0


@pytest.mark.parametrize("candidate", [False, True])
def test_precision_integer_features(candidate):
    from flag_gems.runtime.backend._thead.protenix_precision import (
        precision_ops,
        resident_wave_scatter,
    )

    # Exact integers isolate grouping, repeated indices and empty destinations.
    ids = torch.tensor([0, 0, 1, 3, 3, 3, 4, 6, 6, 6, 6])
    features = torch.arange(ids.numel() * 384).reshape(-1, 384) % 17 - 8
    expected = torch.zeros(8, 384).index_add_(0, ids, features.float())
    src = features.to(flag_gems.device, dtype=torch.bfloat16)
    index = ids.to(flag_gems.device)[:, None].expand_as(src)
    with torch.inference_mode(), precision_ops(candidate=candidate):
        out = torch.zeros_like(expected, device=flag_gems.device, dtype=torch.bfloat16)
        resident_wave_scatter.apply(out, 0, index, src)
    torch.testing.assert_close(out.cpu().float(), expected, atol=0, rtol=0)
