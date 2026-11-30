from contextlib import ExitStack
import sys
from unittest.mock import patch

import pytest
import torch

import flag_gems

pytestmark = pytest.mark.skipif(flag_gems.vendor_name != "thead", reason="PPU copy")


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("kind", ["features", "pairs", "offset", "gap", "preserve", "small"])
def test_registered_swapped_clone(dtype, kind):
    shape = (33, 32, 256) if kind == "pairs" else (2, 17, 97, 48)
    if kind == "small":
        shape = (1, 2, 3, 48)
    size = torch.Size(shape).numel()
    generator = torch.Generator().manual_seed(1981)
    cpu = torch.randn(size + 1, dtype=torch.float32, generator=generator).to(dtype)
    cpu[:7] = torch.tensor([1., -0., 0., float("nan"), float("inf"), -float("inf"), 2.**-127], dtype=dtype)
    cpu = cpu[int(kind=="offset"):size+int(kind=="offset")].reshape(shape).transpose(-2,-3)
    if kind == "gap":
        cpu = cpu[..., ::2]
    # Move the backing storage before rebuilding the view so its stride and offset survive.
    backing = torch.empty(0, dtype=dtype).set_(cpu.untyped_storage(), 0, (cpu.untyped_storage().nbytes() // cpu.element_size(),), (1,))
    src = backing.to(flag_gems.device).as_strided(cpu.shape,cpu.stride(),cpu.storage_offset())
    fmt = torch.preserve_format if kind == "preserve" else torch.contiguous_format
    with flag_gems.use_gems(), ExitStack() as stack:
        modules = [m for m in tuple(sys.modules.values())
                   if str(getattr(m,"__file__","")).endswith("/_thead/ops/clone.py")]
        assert modules
        hits = []
        for module in modules:
            op = module.try_swapped_clone
            def measured(*args, fn=op):
                result=fn(*args)
                if result is not None:
                    hits.append(True)
                return result
            stack.enter_context(patch.object(module,"try_swapped_clone",measured))
        actual = torch.clone(src,memory_format=fmt)
        assert bool(hits) == (kind in ("features","pairs","offset"))
        expected=torch.clone(cpu,memory_format=fmt)
        assert actual.stride()==expected.stride() and actual.data_ptr()!=src.data_ptr()
        bits=torch.int16 if dtype==torch.bfloat16 else torch.int32
        assert torch.equal(actual.cpu().contiguous().view(bits),expected.contiguous().view(bits))


def test_registered_copy_backward():
    cpu=torch.arange(2*17*97*48,dtype=torch.float32).reshape(2,17,97,48)
    src=cpu.to(flag_gems.device).transpose(1,2).requires_grad_()
    grad=torch.randn(src.shape).to(src.device)
    with flag_gems.use_gems():
        y=torch.clone(src,memory_format=torch.contiguous_format)
        (got,)=torch.autograd.grad(y,(src,),grad)
    assert torch.equal(got.cpu(),grad.cpu())
