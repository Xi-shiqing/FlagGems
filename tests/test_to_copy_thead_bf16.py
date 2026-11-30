"""Check the PPU's conversion through the registered ATen operator."""
from importlib import import_module
from unittest.mock import patch

import pytest
import torch

import flag_gems


pytestmark = [
    pytest.mark.to_copy,
    pytest.mark.skipif(flag_gems.vendor_name != "thead", reason="PPU conversion"),
]


@pytest.mark.parametrize("src_dtype,dst_dtype", [
    (torch.float32, torch.bfloat16), (torch.bfloat16, torch.float32),
])
@pytest.mark.parametrize("layout", ["flat", "view", "transpose", "channels_last", "empty"])
def test_registered_bf16_copy(src_dtype, dst_dtype, layout):
    values = torch.tensor(
        [0., -0., 1.00390625, 1.01171875, 2.**-126, 2.**-133,
         -1.5, 1., float("inf"), -float("inf"), float("nan")], dtype=src_dtype,
    ).repeat(193)
    gpu = values.to(flag_gems.device)
    memory_format = torch.preserve_format
    if layout == "view":
        gpu = gpu[1:2049]
    elif layout == "transpose":
        gpu = gpu[:2048].view(32, 64).T
    elif layout == "channels_last":
        gpu = gpu[:2048].view(2, 4, 16, 16)
        memory_format = torch.channels_last
    elif layout == "empty":
        gpu = gpu[:0]

    native = import_module("flag_gems.ops.to")
    expected = native.to_copy(gpu, dtype=dst_dtype, memory_format=memory_format)
    cpu = torch.ops.aten._to_copy(gpu.cpu(), dtype=dst_dtype, memory_format=memory_format)
    vendor = import_module(flag_gems.to_copy.__module__)
    assert vendor.__name__.endswith("_thead.ops.to")
    with flag_gems.use_gems(), patch.object(
        vendor, "_to_copy_func", wraps=vendor._to_copy_func
    ) as generic:
        actual = torch.ops.aten._to_copy.default(gpu, dtype=dst_dtype, memory_format=memory_format)
    assert generic.called == (layout in ("transpose", "channels_last", "empty"))
    assert actual.stride() == expected.stride() == cpu.stride()
    integer = torch.int16 if dst_dtype == torch.bfloat16 else torch.int32
    actual_cpu, expected_cpu = actual.cpu().contiguous(), expected.cpu().contiguous()
    nan = expected_cpu.isnan()
    assert torch.equal(actual_cpu.isnan(), nan)
    # The PPU may quiet NaNs with different payloads in scalar and vector
    # conversions. Compare every other bit, including the sign on zero.
    torch.testing.assert_close(
        actual_cpu.view(integer)[~nan], expected_cpu.view(integer)[~nan],
        atol=0, rtol=0,
    )
    torch.testing.assert_close(actual.cpu(), cpu, rtol=0, atol=0, equal_nan=True)


def test_registered_copy_gradient_and_other_dtypes():
    src = torch.tensor([-0.75, 0., 2.25], device=flag_gems.device, requires_grad=True)
    with flag_gems.use_gems():
        dst = torch.ops.aten._to_copy.default(src, dtype=torch.bfloat16)
        dst.backward(torch.ones_like(dst))
        flags = torch.ops.aten._to_copy.default(src.detach(), dtype=torch.bool)
    torch.testing.assert_close(src.grad.cpu(), torch.ones(3))
    assert flags.cpu().tolist() == [True, False, True]
