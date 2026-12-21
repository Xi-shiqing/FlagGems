"""Run grouped 16-product accumulation on short, aligned contracting BF16 matrices."""

from contextlib import contextmanager
from unittest.mock import patch

from . import interval_mm_dispatch
from .aligned_contracting_projection import supported as aligned
from .compact_contracting_projection import supported as compact


def supported(left, right, output):
    return compact(left, right, output) or (
        left.ndim == 2 and left.size(1) <= 256 and aligned(left, right, output)
    )


@contextmanager
def install():
    with (
        patch.object(interval_mm_dispatch, "eligible", supported),
        interval_mm_dispatch.install() as counts,
    ):
        yield counts
