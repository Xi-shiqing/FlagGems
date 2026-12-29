"""Bitwise checks for the physical transpose of FP32 triangle outputs."""

import pytest
import torch

import flag_gems

pytestmark = pytest.mark.skipif(flag_gems.vendor_name != "thead", reason="T-Head PPU")


@pytest.fixture
def layout():
    from flag_gems.runtime.backend._thead.fused.triangle_layout import (
        try_triangle_layout,
    )

    return try_triangle_layout


def _check(layout, z):
    source = z.clone()
    expected = z.permute(1, 2, 0).contiguous().permute(2, 0, 1)
    actual = layout(z)
    assert actual is not None and actual.data_ptr() != z.data_ptr()
    assert actual.shape == expected.shape == z.shape
    assert actual.dtype == expected.dtype == torch.float32
    assert actual.stride() == expected.stride()
    assert actual.permute(1, 2, 0).is_contiguous()
    assert torch.equal(z.view(torch.int32), source.view(torch.int32))
    # A pure transpose must preserve signed zeros, subnormals and NaN payloads.
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
    return actual


@pytest.mark.parametrize(
    "shape",
    [
        (1, 1, 1),
        (1, 3, 5),
        (3, 1, 1),
        (64, 1, 97),
        (99, 7, 1),
        (33, 7, 13),
        (257, 5, 11),
        (256, 86, 43),
        (256, 245, 123),
        (128, 693, 256),
    ],
)
@torch.inference_mode()
def test_triangle_layout(layout, shape):
    torch.manual_seed(113)
    z = torch.randn(shape, device="cuda", dtype=torch.float32) * 34000
    _check(layout, z)


@torch.no_grad()
def test_triangle_layout_edges(layout):
    patterns = [
        0x00000000,  # positive zero
        0x00000001,  # smallest subnormal
        0x007FFFFF,  # largest subnormal
        0x00800000,  # smallest normal
        0x3F800001,  # next representable value after 1.0
        0x7F7FFFFF,  # largest finite value
        0x7F800000,  # infinity
        0x7FC12345,  # quiet NaN with a payload
    ]
    signed = patterns + [x - 2**31 for x in patterns]
    z = torch.tensor(signed, dtype=torch.int32, device="cuda").view(torch.float32)
    _check(layout, z.repeat(37, 3, 1))


@torch.inference_mode()
def test_triangle_layout_after_bmm(layout):
    torch.manual_seed(101)
    a = torch.randn((256, 245, 245), device="cuda", dtype=torch.float16) * 4 + 16
    b = torch.randn((123, 245, 256), device="cuda", dtype=torch.float16) * 4 + 16
    z = torch.bmm(a, b.permute(2, 1, 0), out_dtype=torch.float32)
    with torch.autocast("cuda", dtype=torch.float16):
        actual = _check(layout, z)
    assert actual.isfinite().all()


def test_triangle_layout_guards(layout):
    z = torch.randn(5, 7, 11, device="cuda")
    source = z.clone()
    with torch.enable_grad():
        assert layout(z) is None
    with torch.no_grad():
        for x in (
            None,
            z.clone().requires_grad_(True),
            z.cpu(),
            z.half(),
            z.double(),
            z.bfloat16(),
            z[0],
            z[None],
            z.transpose(0, 1),
            z[..., ::2],
            z[:0],
        ):
            assert layout(x) is None
    assert torch.equal(z, source)
