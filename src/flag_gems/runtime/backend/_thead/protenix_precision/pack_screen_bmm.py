"""Reuse packed operands for both the BF16 matrix product and midpoint correction."""

from contextlib import contextmanager
from unittest.mock import patch

from . import striped_odd_product


@contextmanager
def install():
    previous = striped_odd_product.compute

    def compute(a, b, out, group, depth):
        left = a if a.stride(2) == 1 else a.contiguous()
        right = b if b.stride(1) == 1 else b.mT.contiguous().mT
        return previous(left, right, out, group, depth)

    with (
        patch.object(striped_odd_product, "compute", compute),
        striped_odd_product.install() as hits,
    ):
        yield hits
