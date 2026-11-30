"""Check the registered T-Head 3D distance route and both autograd outputs."""

import sys
from contextlib import ExitStack
from unittest.mock import patch

import pytest
import torch

import flag_gems


pytestmark = [
    pytest.mark.cdist,
    pytest.mark.skipif(flag_gems.vendor_name != "thead", reason="T-Head cdist kernels"),
]


@pytest.mark.parametrize(
    ("points", "refs", "features", "p", "dtype", "hit"),
    [
        (128, 128, 3, 2.0, torch.float32, True),
        (242, 231, 3, 2.0, torch.bfloat16, True),
        (247, 231, 3, 2.0, torch.float16, True),
        (529, 513, 3, 2.0, torch.float32, True),
        (127, 139, 3, 2.0, torch.float32, False),
        (128, 131, 4, 2.0, torch.float32, False),
        (128, 131, 3, 1.0, torch.float32, False),
    ],
)
def test_tiled_cdist_and_gradients(points, refs, features, p, dtype, hit):
    rng = torch.Generator().manual_seed(1130)
    # Exercise broadcasting, noncontiguous coordinate storage, and a zero-distance pair.
    left = torch.randn(1, features, points, generator=rng).to(dtype).transpose(-1, -2)
    right = torch.randn(2, refs, features, generator=rng).to(dtype)
    right[:, 0] = left[:, 0]
    weights = torch.randn(2, refs, points, generator=rng).transpose(-1, -2).to(dtype)
    compute_mode = "donot_use_mm_for_euclid_dist"

    def run(x, y, grad):
        answer = torch.cdist(x, y, p=p, compute_mode=compute_mode)
        dx, dy = torch.autograd.grad(answer, (x, y), grad)
        return tuple(t.detach().cpu() for t in (answer, dx, dy))

    tensors = [t.to(flag_gems.device).requires_grad_() for t in (left, right)]
    grad_out = weights.to(flag_gems.device)
    with flag_gems.use_gems():
        modules = [mod for mod in tuple(sys.modules.values())
                   if str(getattr(mod, "__file__", "")).endswith("/runtime/backend/_thead/ops/cdist.py")
                   and hasattr(mod, "use_tiled_l2")]
        assert modules
        with ExitStack() as controls:
            for mod in modules:
                controls.enter_context(patch.object(mod, "use_tiled_l2", return_value=False))
            original = run(*tensors, grad_out)
        with ExitStack() as tracking:
            calls = [tracking.enter_context(patch.object(mod, name, wraps=getattr(mod, name)))
                     for mod in modules for name in ("tiled_distance", "tiled_gradient")]
            actual = run(*tensors, grad_out)
            assert sum(mock.call_count for mock in calls) == (3 if hit else 0)
    bits = torch.int32 if dtype == torch.float32 else torch.int16
    for new, old in zip(actual, original):
        assert torch.equal(new.contiguous().view(bits), old.contiguous().view(bits))

    exact = run(left.double().requires_grad_(), right.double().requires_grad_(), weights.double())
    torch.testing.assert_close(actual[0].double(), exact[0], rtol=0.005, atol=2e-6)
    if dtype == torch.float32:
        for new, ref in zip(actual[1:], exact[1:]):
            torch.testing.assert_close(new.double(), ref, rtol=3e-5, atol=3e-5)


def test_raw_bf16_cdist_nonfinite_values():
    left = torch.ones(1, 129, 3, dtype=torch.bfloat16)
    right = torch.ones(1, 133, 3, dtype=torch.bfloat16)
    left[0, 0] = float("inf")
    right[0, 1] = float("nan")
    left[0, 2, 1] = -0.0
    x, y = (t.to(flag_gems.device) for t in (left, right))
    grad = torch.ones(1, 129, 133, device=x.device, dtype=x.dtype)

    def run():
        out = torch.ops.aten._cdist_forward.default(x, y, 2.0, 2)
        dx = torch.ops.aten._cdist_backward.default(grad, x, y, 2.0, out)
        return out.cpu(), dx.cpu()

    with flag_gems.use_gems():
        with ExitStack() as controls:
            for mod in tuple(sys.modules.values()):
                if str(getattr(mod, "__file__", "")).endswith("/runtime/backend/_thead/ops/cdist.py"):
                    controls.enter_context(patch.object(mod, "use_tiled_l2", return_value=False))
            original = run()
        actual = run()
    for old, new in zip(original, actual):
        assert torch.equal(old.isnan(), new.isnan())
        finite_or_inf = ~old.isnan()
        assert torch.equal(old[finite_or_inf].view(torch.int16), new[finite_or_inf].view(torch.int16))
