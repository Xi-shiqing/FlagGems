"""Time exact FP16 bias addition with native softmax and PV on T-Head."""

import argparse
import json
from statistics import median
from time import perf_counter

import torch

import flag_gems


def _measure(native, fused, prepare, repeats):
    # Both paths consume a fresh score buffer. Exclude cloning from the timer.
    # Alternate the order to reduce bias from temperature and clock changes.
    timings = {"native": [], "fused": []}
    paths = [("native", native), ("fused", fused)]
    for i in range(repeats + 2):
        for name, call in paths:
            inputs = prepare()
            torch.cuda.synchronize()
            t0 = perf_counter()
            for x in inputs:
                call(x)
            torch.cuda.synchronize()
            elapsed = (perf_counter() - t0) * 1e6 / len(inputs)
            if i >= 2:
                timings[name].append(elapsed)
            del inputs
        paths.reverse()
    a, b = median(timings["native"]), median(timings["fused"])
    return {"native_us": a, "fused_us": b, "speedup": a / b}


def _difference(actual, expected):
    assert actual.dtype == expected.dtype == torch.float16
    assert actual.shape == expected.shape
    # Masked logits contain matching -inf values. Exclude these pairs before
    # reducing so -inf - (-inf) cannot contaminate the maximum error.
    error = (actual - expected).abs()
    error.masked_fill_(actual == expected, 0)
    maximum = error.amax().item()
    del error
    if not 0 <= maximum < float("inf"):
        raise ValueError("Non-finite output in unmasked rows")
    different = torch.count_nonzero(
        actual.view(torch.int16) != expected.view(torch.int16)
    ).item()
    return {
        "different_fp16_bits": different,
        "elements": actual.numel(),
        "max_abs_error": maximum,
    }


@torch.inference_mode()
def _run_shape(shape, pair_dtype, repeats):
    from flag_gems.runtime.backend._thead.fused.pair_bias_softmax import (
        try_half_pair_bias_,
    )

    b, h, n, d = shape
    q, k, v = torch.randn(3, b, h, n, d, device="cuda", dtype=torch.float16)
    q = q / d**0.5
    mask = torch.zeros(b, 1, 1, n, device="cuda", dtype=torch.float32)
    mask[..., -3:] = -1e9
    pair = torch.randn(n, n, h, device="cuda", dtype=pair_dtype).permute(2, 0, 1)[None]

    def native_bias(x):
        return x.add_(mask).add_(pair)

    def exact_bias(x):
        result = try_half_pair_bias_(x, mask, pair)
        if result is not x:
            raise RuntimeError("FP16 bias fusion rejected this input")
        return result

    def exact(x):
        return exact_bias(x).softmax(-1).half()

    def native(x):
        # The PV matmul casts the FP32 softmax result to half under autocast.
        return x.add_(mask).add_(pair).softmax(-1).half()

    def native_attention(_):
        scores = q @ k.transpose(-1, -2)
        return scores.add_(mask).add_(pair).softmax(-1) @ v

    def exact_attention(_):
        return exact_bias(q @ k.transpose(-1, -2)).softmax(-1) @ v

    with torch.autocast("cuda", dtype=torch.float16):
        scores = q @ k.transpose(-1, -2)
        assert scores.dtype == torch.float16
        count = min(16, max(1, (128 << 20) // (2 * scores.numel())))

        def pool():
            return [scores.clone() for _ in range(count)]

        def attention_pool():
            return [None] * count

        cases = [
            ("exact_bias", native_bias, exact_bias, pool),
            ("exact_bias_softmax_to_half", native, exact, pool),
            (
                "exact_qk_bias_softmax_pv",
                native_attention,
                exact_attention,
                attention_pool,
            ),
        ]
        results = {}
        for name, baseline, candidate, prepare in cases:
            x = None if prepare is attention_pool else scores.clone()
            y = None if prepare is attention_pool else scores.clone()
            diff = _difference(candidate(x), baseline(y))
            del x, y
            diff.update(_measure(baseline, candidate, prepare, repeats))
            results[name] = diff
    return {
        "qkv_shape": shape,
        "mask_dtype": str(mask.dtype),
        "pair_dtype": str(pair.dtype),
        "repeats": repeats,
        "calls_per_sample": count,
        **results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--quick", action="store_true", help="Only run the small shape")
    parser.add_argument("--pair-fp32", action="store_true", help="Use FP32 pair bias")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if flag_gems.vendor_name != "thead":
        parser.error("Requires a T-Head PPU")
    torch.manual_seed(439)
    shapes = [(86, 8, 86, 32), (245, 8, 245, 32), (120, 4, 600, 32)]
    dtype = torch.float32 if args.pair_fp32 else torch.float16
    for shape in shapes[:1] if args.quick else shapes:
        results = _run_shape(shape, dtype, args.repeats)
        print(json.dumps(results), flush=True)
