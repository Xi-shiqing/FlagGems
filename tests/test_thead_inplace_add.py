from importlib.util import find_spec

import pytest
import torch

import flag_gems

pytestmark = [
    pytest.mark.add_,
    pytest.mark.skipif(flag_gems.vendor_name != "thead", reason="T-Head PPU"),
]


def device_registration():
    table = torch._C._dispatch_dump_table("aten::add_.Tensor")
    return next(line for line in table.splitlines() if line.startswith("CUDA:"))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_thead_inplace_add(dtype):
    if find_spec("flag_gems.runtime.backend._thead.ops._thead_inplace_add") is None:
        pytest.skip("The optional T-Head in-place add extension is not installed")
    stream = torch.cuda.Stream()
    previous = device_registration()
    with torch.cuda.stream(stream), flag_gems.use_gems(include=["add_"]):
        assert "thead_inplace_add/registration.cpp" in device_registration()
        for size, offset, alias in [(64, 0, False), (513, 1, False), (385, 0, True)]:
            a = torch.randn(size + offset, device="cuda", dtype=dtype)[offset:]
            b = a if alias else torch.randn_like(a)
            expected = (a.cpu().float() + b.cpu().float()).to(dtype)
            ptr, version = a.data_ptr(), a._version
            result = a.add_(b)
            assert result.data_ptr() == ptr and a._version == version + 1
            torch.testing.assert_close(a.cpu(), expected, rtol=0, atol=0)

        a = torch.randn(64, 7, device="cuda", dtype=dtype).T
        b = torch.randn(7, 1, device="cuda", dtype=dtype)
        expected = (a.cpu().float() + 0.5 * b.cpu().float()).to(dtype)
        torch.testing.assert_close(a.add_(b, alpha=0.5).cpu(), expected, rtol=0, atol=0)

        x = torch.randn(513, device="cuda", dtype=dtype, requires_grad=True)
        y = torch.randn_like(x, requires_grad=True)
        gx, gy = torch.autograd.grad(x.clone().add_(y), (x, y), torch.ones_like(x))
        torch.testing.assert_close(gx, torch.ones_like(x), rtol=0, atol=0)
        torch.testing.assert_close(gy, torch.ones_like(y), rtol=0, atol=0)
    assert device_registration() == previous
    with flag_gems.use_gems(include=["mul"]):
        assert device_registration() == previous
