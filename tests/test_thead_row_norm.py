import sys
from contextlib import ExitStack
from unittest.mock import patch

import pytest
import torch

import flag_gems

pytestmark = pytest.mark.native_layer_norm


@pytest.mark.skipif(flag_gems.vendor_name != "thead", reason="T-Head normalization")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "layout", ["short", "pair", "stat_only", "weights", "strided", "bias"]
)
def test_all_norm_outputs(dtype, layout):
    m, n = (
        (4151, 256)
        if layout == "pair"
        else (521, 768) if layout == "stat_only" else (129, 128)
    )
    if layout == "short":
        m, n = 15, 128
    gen = torch.Generator().manual_seed(3370)
    x = torch.randn(m, n, generator=gen)
    x[0].fill_(13)
    x[1] = torch.ones(n) + x[1] * 1.0e-5
    x = x.to(dtype).to(flag_gems.device)
    if layout == "strided":
        x = x[:, ::2]
        n = x.shape[-1]
    x.requires_grad_()
    w = (
        torch.randn(n, generator=gen).to(dtype).to(x.device).requires_grad_()
        if layout in ("weights", "pair", "bias")
        else None
    )
    b = (
        torch.randn(n, generator=gen).to(dtype).to(x.device).requires_grad_()
        if layout == "bias"
        else None
    )
    g = torch.randn(x.shape, generator=gen).to(dtype).to(x.device)

    def take():
        values = torch.ops.aten.native_layer_norm.default(x, (n,), w, b, 1.0e-5)
        grads = torch.autograd.grad(
            values[0], tuple(v for v in (x, w, b) if v is not None), g
        )
        return (*values, *grads)

    with flag_gems.use_gems():
        mods = [
            mod
            for mod in tuple(sys.modules.values())
            if str(getattr(mod, "__file__", "")).endswith(
                "/_thead/ops/native_layer_norm.py"
            )
        ]
        assert mods
        with ExitStack() as off:
            for mod in mods:
                off.enter_context(patch.object(mod, "try_row_norm", return_value=None))
            reference = take()
        hits = []
        with ExitStack() as on:
            for mod in mods:

                def wrapped(*args, fn=mod.try_row_norm):
                    result = fn(*args)
                    if result is not None:
                        hits.append(True)
                    return result

                on.enter_context(patch.object(mod, "try_row_norm", wrapped))
            current = take()
        assert bool(hits) == (layout not in ("short", "strided"))
        bits = torch.int32 if dtype == torch.float32 else torch.int16
        for a, z in zip(current, reference):
            assert (
                a.dtype == z.dtype and a.shape == z.shape and a.stride() == z.stride()
            )
            assert torch.equal(a.contiguous().view(bits), z.contiguous().view(bits))


@pytest.mark.skipif(flag_gems.vendor_name != "thead", reason="T-Head normalization")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_normalization_against_cpu(dtype):
    rng = torch.Generator().manual_seed(195)
    shape = (133, 128)
    cpu_input = torch.randn(shape, generator=rng).to(dtype)
    cpu_weight = torch.randn(shape[-1], generator=rng).to(dtype)
    cpu_bias = torch.randn(shape[-1], generator=rng).to(dtype)
    grad = torch.randn(shape, generator=rng).to(dtype)
    ref_args = [
        value.to(torch.float64).requires_grad_()
        for value in (cpu_input, cpu_weight, cpu_bias)
    ]
    args = [
        value.to(flag_gems.device).requires_grad_()
        for value in (cpu_input, cpu_weight, cpu_bias)
    ]

    def run(operands, dy):
        x, w, b = operands
        y, mean, rstd = torch.ops.aten.native_layer_norm.default(
            x, (shape[-1],), w, b, 1.0e-5
        )
        return (y, mean, rstd, *torch.autograd.grad(y, operands, dy))

    ref = run(ref_args, grad.to(torch.float64))
    with flag_gems.use_gems():
        result = run(args, grad.to(flag_gems.device))
    rtol, atol = (0.03, 0.12) if dtype == torch.bfloat16 else (3.0e-5, 3.0e-5)
    for actual, expected in zip(result, ref):
        torch.testing.assert_close(
            actual.detach().cpu().double(), expected.detach(), rtol=rtol, atol=atol
        )
