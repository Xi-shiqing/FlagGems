"""Exercise transposed-weight reads through the public matrix interfaces."""

import sys
from contextlib import ExitStack
from unittest.mock import patch

import pytest
import torch

import flag_gems
from flag_gems.runtime import device

pytestmark = [
    pytest.mark.mm,
    pytest.mark.addmm,
    pytest.mark.skipif(device.vendor_name != "thead", reason="PPU weight tiles"),
]


@pytest.mark.parametrize(
    "m,k,n,bias,with_out,layout,tf32,alpha,beta,expected",
    [
        (1225, 768, 768, False, False, "weight", True, 1, 1, True),
        (1225, 768, 1536, False, True, "weight", True, 1, 1, True),
        (1225, 1536, 768, False, False, "weight", True, 1, 1, True),
        (1225, 384, 768, True, True, "weight", True, 1, 1, True),
        (1225, 384, 768, True, False, "weight", True, 1, 1, True),
        (1225, 384, 768, True, False, "weight", True, 2, 1, False),
        (1225, 768, 768, False, True, "row", True, 1, 1, False),
        (1225, 768, 768, False, True, "out_transpose", True, 1, 1, False),
        (1225, 768, 768, False, False, "weight", False, 1, 1, False),
        (421, 320, 593, False, False, "weight", True, 1, 1, True),
        # Narrow outputs retain the existing deterministic split-K route.
        (559, 576, 347, True, True, "weight", True, 1, 1, False),
        (559, 576, 619, True, True, "weight", True, 1, 1, True),
        (3419, 544, 704, True, True, "weight", True, 1, 1, True),
        (3419, 544, 704, False, True, "weight", True, 1, 1, True),
        (585, 272, 464, False, False, "weight", True, 1, 1, False),
        (421, 320, 593, True, True, "weight", True, 1, 2, False),
        (421, 320, 593, True, False, "matrix_bias", True, 1, 1, False),
    ],
)
def test_registered_weight_order(
    m, k, n, bias, with_out, layout, tf32, alpha, beta, expected
):
    cpu_rng = torch.Generator().manual_seed(7294)
    cpu_a = torch.randn(m, k, generator=cpu_rng)
    cpu_b = torch.randn(n, k, generator=cpu_rng).T
    vec = torch.randn((m, n) if layout == "matrix_bias" else n, generator=cpu_rng)
    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    hits, outputs = [], []
    try:
        torch.backends.cuda.matmul.allow_tf32 = tf32
        with flag_gems.use_gems():
            a, b = cpu_a.to(flag_gems.device), cpu_b.to(flag_gems.device)
            v = vec.to(flag_gems.device)
            if layout == "row":
                b = b.contiguous()
            suffix = "/_thead/ops/addmm_fp32.py" if bias else "/_thead/ops/mm_fp32.py"
            mods = [
                mod
                for mod in tuple(sys.modules.values())
                if str(getattr(mod, "__file__", "")).endswith(suffix)
                and hasattr(mod, "try_weight_tf32")
            ]
            assert mods
            for enabled in (False, True):
                with ExitStack() as stack:
                    for mod in mods:
                        fn = mod.try_weight_tf32

                        def observe(*args, saved=fn, **kwargs):
                            result = saved(*args, **kwargs) if enabled else None
                            if result is not None:
                                hits.append(True)
                            return result

                        stack.enter_context(
                            patch.object(mod, "try_weight_tf32", observe)
                        )
                    opts = {}
                    if with_out:
                        out = (
                            torch.empty(n, m, device=a.device).T
                            if layout == "out_transpose"
                            else torch.empty(m, n, device=a.device)
                        )
                        opts["out"] = out
                    result = (
                        torch.addmm(v, a, b, alpha=alpha, beta=beta, **opts)
                        if bias
                        else torch.mm(a, b, **opts)
                    )
                    if with_out:
                        assert result.data_ptr() == out.data_ptr()
                    outputs.append(result.cpu().contiguous())
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_tf32
    assert bool(hits) == expected
    assert torch.equal(outputs[0].view(torch.int32), outputs[1].view(torch.int32))
    ref = alpha * (cpu_a[:16].double() @ cpu_b[:, :16].double())
    if bias:
        ref += beta * (vec[:16, :16] if vec.ndim == 2 else vec[:16]).double()
    rel_error = (outputs[1][:16, :16].double() - ref).norm() / ref.norm()
    assert rel_error < (0.002 if tf32 else 2e-5)
