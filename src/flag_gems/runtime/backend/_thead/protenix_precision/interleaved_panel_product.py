"""Handle batches with one dense left matrix and a batch-interleaved right operand."""

from contextlib import contextmanager
from unittest.mock import patch

from . import layout_bmm, scaled_repair_dispatch


@contextmanager
def install():
    original = layout_bmm.supported

    def eligible(a, b, out):
        return original(a, b, out) and a.is_contiguous() and b.stride(0) == 1

    with (
        patch.object(layout_bmm, "supported", eligible),
        scaled_repair_dispatch.install() as calls,
    ):
        yield calls
