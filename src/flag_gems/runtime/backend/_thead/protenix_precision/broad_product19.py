"""BF16 BMM with odd K, unit-stride batched rows and many output columns."""

from contextlib import contextmanager

import torch

from . import odd_stream19


def layout(a, b, out):
    if any(type(t) is not torch.Tensor for t in (a, b, out)):
        return False
    batch, m, k = a.shape
    n = b.size(2)
    # Exclude small matrices and narrow contracted outputs. The main
    # dispatcher already checks type, aliases, strides, tile count, odd
    # K, and indexing limits. Interleaved planes are packed for repair.
    return (
        1 < batch
        and min(m, n) >= 32
        and n >= 2 * m
        and n % 8 == 0
        and b.is_contiguous()
        and (a.stride() == (1, k * batch, batch) or a.is_contiguous())
    )


@contextmanager
def install(probe=None):
    def test(a, b, out):
        ok = layout(a, b, out)
        if probe is not None:
            probe[
                str(
                    (
                        tuple(a.shape),
                        tuple(a.stride()),
                        tuple(b.shape),
                        tuple(b.stride()),
                        ok,
                    )
                )
            ] += 1
        return ok

    with odd_stream19.install(limit=test, words=16, lanes=16, depth=32) as hits:
        yield hits
