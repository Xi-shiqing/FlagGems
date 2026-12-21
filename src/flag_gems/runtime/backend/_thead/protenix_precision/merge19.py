"""Limit the number of K partitions when the output fits enough independent tiles.

A CTA streams three 32-wide K tiles per balanced partition. Keep the prior
partitioning for small outputs and highly rectangular matrices. Coalesce only
when doing so reduces the number of FP32 partial sums to merge.
"""

from collections import Counter
from contextlib import contextmanager
from unittest.mock import patch

from . import aspect19


def choose(m, n, k):
    base = aspect19.original(m, n, k)
    target = aspect19.short(m, n, k)
    if target > base and aspect19.div_up(k, target) < aspect19.div_up(k, base):
        return target
    return base


@contextmanager
def install():
    from . import split_bf16_mm as mm

    counts = Counter()
    orig = mm.partition

    def partition(m, n, k):
        old = orig(m, n, k)
        assert old == aspect19.original(m, n, k)
        chosen = choose(m, n, k)
        counts[(m, n, k, old, chosen)] += 1
        return chosen

    with patch.object(mm, "partition", partition):
        yield counts
