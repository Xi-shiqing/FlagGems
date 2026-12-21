"""Resolve neighboring BF16 reductions by error reduction, irrespective of parity."""

from contextlib import contextmanager
from unittest.mock import patch

import torch
import triton
import triton.language as tl

from . import resident_wave_scatter as wave
from .scatter_halfword12 import _orders


@triton.jit
def _measure(PART, ORIGINAL, VETO, SIZE: tl.constexpr, BLOCK: tl.constexpr):
    p = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    a = tl.load(PART + p, p < SIZE, 0.0).to(tl.uint16, bitcast=True).to(tl.int32)
    b = tl.load(PART + SIZE + p, p < SIZE, 0.0).to(tl.uint16, bitcast=True).to(tl.int32)
    c = tl.load(ORIGINAL + p, p < SIZE, 0.0).to(tl.uint16, bitcast=True).to(tl.int32)
    lo = tl.minimum(tl.minimum(a, b), c)
    hi = tl.maximum(tl.maximum(a, b), c)
    reject = (
        (hi - lo > 1)
        | ((hi & 32767) >= 32640)
        | ((lo & 32767) >= 32640)
        | ((lo ^ hi) >= 32768)
    )
    if tl.max(reject.to(tl.int32), 0) != 0:
        tl.atomic_or(VETO, 1, sem="relaxed")


@triton.jit
def _commit(X, PART, TARGET, VETO, SIZE: tl.constexpr, D: tl.constexpr):
    col = tl.arange(0, 128)
    row = tl.program_id(0) * D
    if tl.load(VETO) == 0:
        for block in range(D // 128):
            p = row + block * 128 + col
            first = tl.load(PART + p)
            truth = tl.load(TARGET + p)
            last = tl.load(PART + SIZE + p)
            a = first.to(tl.uint16, bitcast=True).to(tl.int32)
            b = last.to(tl.uint16, bitcast=True).to(tl.int32)
            # The wide sum is available. Parity resolves equal-distance
            # round-to-nearest ties only. Keep the first order on ties
            # and require at least a factor of two reduction in error.
            use = (tl.abs(a - b) == 1) & (
                2.0 * tl.abs(last.to(tl.float64) - truth)
                <= tl.abs(first.to(tl.float64) - truth)
            )
            tl.store(X + p, tl.where(use, last, first))
    else:
        # Choose one order for the destination. Require majority support
        # across the three orders and no increase in total L1 error.
        # Require improvements in at least two components. Do not
        # let a single outlying difference switch a whole vector.
        # A result more than one unit apart can dominate a row sum.
        # Isolate such conflicts to the actual group of 128 issuing lanes.
        wide = tl.full((128,), 0, tl.int32)
        bad = tl.full((128,), 0, tl.int32)
        wins = tl.full((128,), 0, tl.int32)
        diff = tl.full((128,), 0.0, tl.float64)
        vote = tl.full((128,), 0, tl.int32)
        for block in range(D // 128):
            p = row + block * 128 + col
            truth = tl.load(TARGET + p)
            first = tl.load(PART + p)
            last = tl.load(PART + SIZE + p)
            down = tl.load(X + p)
            a = first.to(tl.uint16, bitcast=True).to(tl.int32)
            b = last.to(tl.uint16, bitcast=True).to(tl.int32)
            c = down.to(tl.uint16, bitcast=True).to(tl.int32)
            hi = tl.maximum(tl.maximum(a, b), c)
            lo = tl.minimum(tl.minimum(a, b), c)
            wide = wide | (((hi - lo) > 1) | ((hi ^ lo) >= 32768)).to(tl.int32)
            bad = bad | (
                tl.maximum(tl.maximum(a & 32767, b & 32767), c & 32767) >= 32640
            ).to(tl.int32)
            vote += (first == last).to(tl.int32) - (down == last).to(tl.int32)
            delta = tl.abs(first.to(tl.float64) - truth) - tl.abs(
                down.to(tl.float64) - truth
            )
            diff += delta
            wins += (delta < 0.0).to(tl.int32)
        if tl.max(bad, 0) == 0:
            if tl.max(wide, 0) != 0:
                for block in range(D // 128):
                    p = row + block * 128 + col
                    first = tl.load(PART + p)
                    last = tl.load(PART + SIZE + p)
                    truth = tl.load(TARGET + p)
                    down = tl.load(X + p)
                    a = first.to(tl.uint16, bitcast=True).to(tl.int32)
                    b = last.to(tl.uint16, bitcast=True).to(tl.int32)
                    c = down.to(tl.uint16, bitcast=True).to(tl.int32)
                    hi = tl.maximum(tl.maximum(a, b), c)
                    lo = tl.minimum(tl.minimum(a, b), c)
                    divergent = (
                        tl.max((((hi - lo) > 1) | ((hi ^ lo) >= 32768)).to(tl.int32), 0)
                        != 0
                    )
                    cv = (first == last).to(tl.int32) - (down == last).to(tl.int32)
                    ea = tl.abs(first.to(tl.float64) - truth)
                    ed = tl.abs(down.to(tl.float64) - truth)
                    improve = tl.sum((ea < ed).to(tl.int32), 0)
                    if divergent & (tl.sum(cv, 0) > 0) & (improve >= 2):
                        tl.store(X + p, first)
            elif (
                (tl.sum(vote, 0) > 0)
                & (tl.sum(diff, 0) <= 0.0)
                & (tl.sum(wins, 0) >= 2)
            ):
                for block in range(D // 128):
                    p = row + block * 128 + col
                    tl.store(X + p, tl.load(PART + p))


class Stable:
    def __init__(self, original, records):
        self.original = original
        self.records = records

    def __getitem__(self, grid):
        def launch(
            x,
            idx,
            src,
            bounds,
            m,
            n,
            d,
            stride,
            groups,
            step,
            common,
            inverse,
            **options,
        ):
            partial = torch.empty((2, n, d), dtype=x.dtype, device=x.device)
            target = torch.empty_like(x, dtype=torch.float64)
            veto = torch.zeros(1, dtype=torch.int32, device=x.device)
            _orders[(n, d // 128, 2)](
                x,
                idx,
                src,
                bounds,
                partial,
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
            self.original[grid](
                x,
                idx,
                src,
                bounds,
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
            # All three schedules must fit the same pair of neighboring BF16
            # numbers at every position. Otherwise compare oldest and descending.
            _measure[(triton.cdiv(n * d, 512),)](
                partial, x, veto, n * d, 512, num_warps=4
            )
            _commit[(n,)](
                x, partial, target, veto, n * d, d, num_warps=4, enable_fp_fusion=False
            )
            self.records.append(veto)

        return launch


@contextmanager
def install(records):
    with (
        patch.object(wave, "_scatter", Stable(wave._scatter, records)),
        wave.install() as hits,
    ):
        yield hits
