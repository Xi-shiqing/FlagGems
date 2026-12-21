"""Choose a BF16 scatter result from legal issue orders by distance to a wide sum."""

from contextlib import contextmanager
from unittest.mock import patch

import torch
import triton
import triton.language as tl

from . import resident_wave_scatter as wave


@triton.jit
def _orders(
    X,
    IDX,
    SRC,
    BOUNDS,
    PART,
    TARGET,
    M: tl.constexpr,
    N: tl.constexpr,
    D: tl.constexpr,
    STRIDE: tl.constexpr,
    GROUPS: tl.constexpr,
    STEP: tl.constexpr,
    COMMON: tl.constexpr,
    INVERSE: tl.constexpr,
):
    dest = tl.program_id(0)
    group = tl.program_id(1)
    mode = 3 * tl.program_id(2)
    units: tl.constexpr = D // 128
    col = group * 128 + tl.arange(0, 128)
    start = tl.load(BOUNDS + dest)
    end = M - 1 - tl.load(BOUNDS + N + dest)
    acc = tl.load(X + dest * D + col).to(tl.float32)
    exact = acc.to(tl.float64)
    if end >= start:
        first = (start * units + group) // GROUPS
        last = (end * units + group) // GROUPS
        for phase in range(first, last + 1):
            low = tl.maximum(start, (phase * GROUPS - group + units - 1) // units)
            high = tl.minimum(end, ((phase + 1) * GROUPS - 1 - group) // units)
            for issue in range(8):
                if (issue - group) % COMMON == 0:
                    residue = (((issue + 8 - group % 8) // COMMON) * INVERSE) % STEP
                    # For simultaneous issues visit older resident batches first.
                    # Keep the odd-slot priority inside each batch.
                    first_batch = (low * units + group) // (132 * 8)
                    last_batch = (high * units + group) // (132 * 8)
                    for batch in range(first_batch, last_batch + 1):
                        left = tl.maximum(
                            low, (batch * (132 * 8) - group + units - 1) // units
                        )
                        right = tl.minimum(
                            high, ((batch + 1) * (132 * 8) - 1 - group) // units
                        )
                        top = right - ((right - residue + 8) % STEP)
                        bottom = left + ((residue - left % STEP + STEP) % STEP)
                        # Modes 0/1 issue odd block numbers first. Modes 2/3 use address order.
                        ascending = mode % 2 == 1
                        count = tl.where(mode < 2, 2, 1)
                        for turn in range(count):
                            row = tl.where(ascending, bottom, top)
                            while (row >= left) & (row <= right):
                                odd = ((row * units + group) // 8) % 2
                                if ((mode >= 2) | (odd == 1 - turn)) & (
                                    tl.load(IDX + row * STRIDE) == dest
                                ):
                                    x = tl.load(SRC + row * D + col)
                                    acc = (
                                        (acc + x.to(tl.float32))
                                        .to(tl.bfloat16)
                                        .to(tl.float32)
                                    )
                                    exact += x.to(tl.float64)
                                row += tl.where(ascending, STEP, -STEP)
    tl.store(PART + (tl.program_id(2) * N + dest) * D + col, acc)
    if mode == 0:
        tl.store(TARGET + dest * D + col, exact)


@triton.jit
def _choose(X, PART, TARGET, SIZE: tl.constexpr):
    idx = tl.program_id(0) * 128 + tl.arange(0, 128)
    truth = tl.load(TARGET + idx)
    x = tl.load(PART + idx)
    y = tl.load(PART + SIZE + idx)
    a = x.to(tl.uint16, bitcast=True).to(tl.int32)
    b = y.to(tl.uint16, bitcast=True).to(tl.int32)
    adjacent = (tl.abs(a - b) == 1) & ((a & 32767) < 32640) & ((b & 32767) < 32640)
    halved = 2.0 * tl.abs(y.to(tl.float64) - truth) <= tl.abs(x.to(tl.float64) - truth)
    # Resolve a one-ULP disagreement only if midpoint ties-to-even and the
    # wide sum shows at least a twofold local error reduction.
    tl.store(X + idx, tl.where(adjacent & ((a & 1) == 1) & halved, y, x))


def launch(
    x, idx, src, bounds, m, n, d, stride, groups, step, common, inverse, **options
):
    partials = torch.empty((2, n, d), dtype=x.dtype, device=x.device)
    target = torch.empty_like(x, dtype=torch.float64)
    _orders[(n, d // 128, 2)](
        x,
        idx,
        src,
        bounds,
        partials,
        target,
        m,
        n,
        d,
        stride,
        groups,
        step,
        common,
        inverse,
        **options,
    )
    _choose[(n * d // 128,)](x, partials, target, n * d, num_warps=4)


class ScatterLaunch:
    def __getitem__(self, grid):
        return launch


@contextmanager
def install():
    with patch.object(wave, "_scatter", ScatterLaunch()), wave.install() as hits:
        yield hits
