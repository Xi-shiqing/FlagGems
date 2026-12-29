"""Mixed floating multiplication must round at the destination, not on input."""

import pytest
import torch

import flag_gems


@pytest.mark.mul_
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("layout", ["flat", "matrix", "rank3", "transposed", "strided"])
def test_mul_mixed_inplace(dtype, layout):
    # Pre-casting the multiplier would round it to one in both dtypes.
    scale = 1.00042 if dtype == torch.float16 else 1.0034
    storage = torch.full((3, 5, 18), 1.5, dtype=dtype, device=flag_gems.device)
    a = storage
    if layout == "transposed":
        a = a.transpose(-2, -1)
    elif layout == "strided":
        a = a[..., 1::2]
    elif layout == "matrix":
        a = a.reshape(-1, a.size(-1))
    elif layout == "flat":
        a = a.flatten()
    shape = a.shape if layout == "flat" else (*a.shape[:-1], 1)
    b = torch.full(shape, scale, dtype=torch.float32, device=a.device)
    ref = a.cpu().clone()
    ref.mul_(b.cpu())
    assert not torch.equal(ref, a.cpu() * b.cpu().to(dtype))
    ptr = a.data_ptr()
    result = flag_gems.mul_(a, b)
    assert result.data_ptr() == ptr
    torch.testing.assert_close(result.cpu(), ref, rtol=0, atol=0)
    if layout == "strided":
        assert torch.all(storage[..., ::2] == 1.5)


@pytest.mark.mul
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_mul_mixed_output(dtype):
    a = torch.randn(7, 3, 13, device=flag_gems.device)
    b = torch.randn(7, 3, 1, device=a.device)
    out = torch.empty(a.shape, device=a.device, dtype=dtype)
    result = flag_gems.mul(a, b, out=out)
    assert result.data_ptr() == out.data_ptr()
    torch.testing.assert_close(
        result.cpu(), (a.cpu() * b.cpu()).to(dtype), rtol=0, atol=0
    )


@pytest.mark.mul_
def test_mul_mixed_registration_and_guards():
    a = torch.full((5, 7, 32), 1.5, device=flag_gems.device, dtype=torch.float16)
    b = torch.full((5, 7, 1), 1.00042, device=a.device)
    ref = a.cpu().mul_(b.cpu())
    with flag_gems.use_gems():
        a.mul_(b)
    torch.testing.assert_close(a.cpu(), ref, rtol=0, atol=0)
    with pytest.raises(RuntimeError):
        flag_gems.mul_(a.int(), b)
    with pytest.raises(RuntimeError):
        flag_gems.mul_(a, b.to(torch.complex64))
    with pytest.raises(RuntimeError):
        flag_gems.mul_(a[:, :1], b)


@pytest.mark.mul_
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("width", [127, 128])
def test_dense_mul_mixed_mask(dtype, width):
    # Check the PPU dense shortcut, including an incomplete final block.
    generator = torch.Generator().manual_seed(101)
    a = torch.randn(91, 103, width, dtype=dtype, generator=generator)
    b = torch.randn(91, 103, 1, generator=generator)
    device_a, device_b = a.to(flag_gems.device), b.to(flag_gems.device)
    ref = a.mul_(b)
    result = flag_gems.mul_(device_a, device_b)
    assert result.data_ptr() == device_a.data_ptr()
    torch.testing.assert_close(result.cpu(), ref, rtol=0, atol=0)
