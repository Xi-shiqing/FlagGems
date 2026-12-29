"""Time native and Triton FP32 transposes of triangle BMM results."""

import argparse
import json
from statistics import median
from time import perf_counter

import torch

import flag_gems


def _transpose(z):
    return z.permute(1, 2, 0).contiguous().permute(2, 0, 1)


def _measure(z, layout, repeats, count):
    paths = [
        ("native_us", _transpose),
        ("layout_us", layout),
    ]
    timings = {name: [] for name, _ in paths}
    for i in range(3 + repeats):
        for name, func in paths:
            torch.cuda.synchronize()
            start = perf_counter()
            for _ in range(count):
                func(z)
            torch.cuda.synchronize()
            us = (perf_counter() - start) * 1e6 / count
            if i >= 3:
                timings[name].append(us)
        paths = paths[1:] + paths[:1]
    return {name: median(values) for name, values in timings.items()}


@torch.inference_mode()
def _run(shape, repeats):
    from flag_gems.runtime.backend._thead.fused.triangle_layout import (
        try_triangle_layout,
    )

    # Reproduce the PPU BMM probe layouts. Matrix multiplication and all
    # comparisons are outside the timer.
    h, m, k, n = shape
    a = torch.randn(h, m, k, device="cuda", dtype=torch.float16) * 4 + 16
    b = torch.randn(n, k, h, device="cuda", dtype=torch.float16) * 4 + 16
    b = b.permute(2, 1, 0)
    z = torch.bmm(a, b, out_dtype=torch.float32)
    del a, b
    assert z.isfinite().all()
    expected = _transpose(z)
    actual = try_triangle_layout(z)
    if actual is None:
        raise RuntimeError("Unsupported triangle BMM result")
    assert actual.stride() == expected.stride()
    assert actual.permute(1, 2, 0).is_contiguous()
    result = {
        "bmm_shape_hmkn": shape,
        "shape": list(z.shape),
        "strides": list(actual.stride()),
        "elements": z.numel(),
        "bit_mismatches": torch.count_nonzero(
            actual.view(torch.int32) != expected.view(torch.int32)
        ).item(),
        "max_abs_error": (actual - expected).abs().max().item(),
    }
    del actual, expected
    count = min(16, max(1, (64 << 20) // (4 * z.numel())))
    result["calls_per_sample"] = count
    result["repeats"] = repeats
    result.update(_measure(z, try_triangle_layout, repeats, count))
    result["speedup"] = result["native_us"] / result["layout_us"]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--quick", action="store_true", help="Run only the small input")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if flag_gems.vendor_name != "thead":
        parser.error("Requires a T-Head PPU")
    torch.manual_seed(101)
    shapes = [(256, 86, 86, 43), (256, 245, 245, 123), (128, 693, 693, 256)]
    for shape in shapes[:1] if args.quick else shapes:
        print(json.dumps(_run(shape, args.repeats)), flush=True)
