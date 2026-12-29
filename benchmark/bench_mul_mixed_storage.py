"""Time one mixed precision mul_ with an FP32 broadcast mask."""

import argparse
import json
from statistics import median
from time import perf_counter

import torch

import flag_gems


def measure(a, b, fn, repeats):
    # Masks are binary, so the product can safely be repeated in place.
    x = a.clone()
    for _ in range(3):
        fn(x, b)
    values = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        t = perf_counter()
        for _ in range(10):
            fn(x, b)
        torch.cuda.synchronize()
        values.append((perf_counter() - t) * 1e5)
    return median(values), x


@torch.no_grad()
def run(shape, repeats):
    a = torch.randn(shape, device=flag_gems.device, dtype=torch.float16)
    b = torch.randint(0, 2, (*shape[:-1], 1), device=a.device).float()
    native, expected = measure(a, b, torch.Tensor.mul_, repeats)
    gems, actual = measure(a, b, flag_gems.mul_, repeats)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    print(
        json.dumps(
            dict(shape=shape, native_us=native, gems_us=gems, speedup=native / gems)
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=9)
    args = parser.parse_args()
    torch.manual_seed(101)
    for shape in [(64, 245, 128), (245, 245, 128), (256, 693, 128)]:
        run(shape, args.repeats)
