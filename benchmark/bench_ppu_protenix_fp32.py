"""Measure isolated Protenix FP32 kernels on the selected PPU, including dispatch."""

from statistics import median
from time import perf_counter

import torch

import flag_gems


def timing(call, prepare):
    values = []
    for _ in range(10):
        inputs = prepare()
        torch.cuda.synchronize()
        start = perf_counter()
        for x in inputs:
            call(x)
        torch.cuda.synchronize()
        values.append(1e6 * (perf_counter() - start) / len(inputs))
    return median(values[3:])


@torch.no_grad()
def run():
    assert flag_gems.vendor_name == "thead"
    from flag_gems.runtime.backend._thead.fused.pair_bias_softmax import (
        try_pair_bias_softmax_,
    )
    from flag_gems.runtime.backend._thead.ops.native_layer_norm import (
        try_narrow_inference_norm,
    )

    torch.manual_seed(101)
    rows = []
    for b, h, q, k in [(86, 8, 86, 86), (245, 8, 245, 245), (120, 4, 600, 600)]:
        a = torch.randn((b, h, q, k), device="cuda")
        u = torch.randn((b, 1, 1, k), device="cuda")
        v = torch.randn((q, k, h), device="cuda").permute(2, 0, 1)[None]

        def native(x):
            return x.add_(u).add_(v).softmax(-1)

        def fused(x):
            return try_pair_bias_softmax_(x, u, v)

        def pool():
            return [a.clone() for _ in range(min(16, max(1, (1 << 28) // a.numel())))]

        actual = fused(a.clone())
        torch.testing.assert_close(actual, native(a.clone()), atol=2e-6, rtol=1e-5)
        rows.append(
            dict(
                op="bias_softmax",
                shape=list(a.shape),
                native_us=timing(native, pool),
                gems_us=timing(fused, pool),
            )
        )

    for m, n in [
        (4688, 7),
        (237568, 16),
        (327680, 16),
        (60025, 57),
        (60025, 64),
        (7396, 64),
    ]:
        a = torch.randn((m, n), device="cuda")
        weight = torch.randn(n, device="cuda")

        def native(x):
            return torch.nn.functional.layer_norm(x, (n,), weight, None, 1e-5)

        def fused(x):
            return try_narrow_inference_norm(x, (n,), weight, None, 1e-5)

        def pool():
            return [a] * 32

        torch.testing.assert_close(fused(a), native(a), atol=2e-5, rtol=1e-5)
        rows.append(
            dict(
                op="narrow_norm",
                shape=list(a.shape),
                native_us=timing(native, pool),
                gems_us=timing(fused, pool),
            )
        )
    from protenix.model.modules import primitives

    from flag_gems.patches.protenix import use_protenix_fp32

    for n in [1836, 2529]:
        q, k, v = torch.randn(3, 5, 4, n, 32, device="cuda")
        bias = torch.randn(1, (n + 31) // 32, 32, 128, 4, device=q.device).permute(
            0, 4, 1, 2, 3
        )
        args = dict(
            q=q,
            k=k,
            v=v,
            n_queries=32,
            n_keys=128,
            trunked_attn_bias=bias,
            chunk_size=256,
        )

        def windowed(_):
            return primitives._local_attention(**args)

        def pool():
            return [None] * 12

        expected = windowed(None)
        native_us = timing(windowed, pool)
        with use_protenix_fp32() as hits:
            actual = windowed(None)
            torch.testing.assert_close(actual, expected, rtol=2e-5, atol=5e-6)
            assert hits["local_attention_bias"] == 1
            gems_us = timing(windowed, pool)
        rows.append(
            dict(
                op="local_attention",
                shape=list(q.shape),
                native_us=native_us,
                gems_us=gems_us,
            )
        )
    return rows


if __name__ == "__main__":
    print(run())
