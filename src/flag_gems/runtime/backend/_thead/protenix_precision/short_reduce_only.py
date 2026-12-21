"""Exercise only the short inner-dimension family of the PPU FP32 projection."""

from contextlib import contextmanager
from unittest.mock import patch

from . import skinny_matmul2


@contextmanager
def install():
    original = skinny_matmul2.dispatch

    def dispatch(a, b):
        if a.shape[1] >= 8:
            return None
        return original(a, b)

    with (
        patch.object(skinny_matmul2, "dispatch", dispatch),
        skinny_matmul2.install() as hits,
    ):
        yield hits
