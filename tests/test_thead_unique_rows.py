import pytest
import torch

import flag_gems
from flag_gems.ops.unique_dim import unique_dim as generic_unique_dim
from flag_gems.runtime import device


pytestmark = pytest.mark.skipif(device.vendor_name != "thead", reason="PPU integer row comparison")


@pytest.mark.parametrize("rows,width,axis", [(1, 7, -1), (2, 9, 0), (7, 6, -1),
                                           (32, 32, 0), (33, 3, 1)])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("inverse,counts", [(False, False), (False, True), (True, False), (True, True)])
def test_unique_short_integer_rows(rows, width, axis, dtype, inverse, counts):
    rng = torch.Generator().manual_seed(1729)
    data = torch.randint(-2, 3, (rows, width * 2), generator=rng, dtype=dtype)[:, ::2]
    data[::3] = data[0].clone()
    data[1::4, 0] = torch.iinfo(dtype).min
    data[2::4, 0] = torch.iinfo(dtype).max
    cpu = data if axis == 0 else data.T
    gpu = torch.empty_strided(cpu.shape, cpu.stride(), dtype=dtype, device=flag_gems.device)
    gpu.copy_(cpu)
    for sorted_flag in (True, False):
        ref = torch.ops.aten.unique_dim.default(cpu, axis, sorted_flag, inverse, counts)
        with flag_gems.use_gems():
            assert flag_gems.unique_dim.__module__.split(".")[-3:] == ["_thead", "ops", "unique_dim"]
            previous = generic_unique_dim(gpu, axis, sorted_flag, inverse, counts)
            actual = torch.ops.aten.unique_dim.default(gpu, axis, sorted_flag, inverse, counts)
        for requested, got, prior, want in zip((True, inverse, counts), actual, previous, ref):
            torch.testing.assert_close(got.cpu(), prior.cpu(), rtol=0, atol=0)
            if requested:
                torch.testing.assert_close(got.cpu(), want, rtol=0, atol=0)
        if rows == 1:
            assert actual[0].data_ptr() != gpu.data_ptr()


def test_broadcast_integer_rows():
    cpu = torch.tensor([[-2, 6, 4]], dtype=torch.int64).expand(16, 3)
    inp = cpu[:1].to(flag_gems.device).expand(16, 3)
    ref = torch.unique(cpu, dim=0, return_inverse=True, return_counts=True)
    with flag_gems.use_gems():
        result = torch.unique(inp, dim=0, return_inverse=True, return_counts=True)
    for got, want in zip(result, ref):
        torch.testing.assert_close(got.cpu(), want, rtol=0, atol=0)
