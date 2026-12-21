"""Reuse the BMM layout and midpoint screen, rescaling short corrections by exact powers of two."""

from contextlib import contextmanager
from unittest.mock import patch

from . import layout_bmm, pack_screen_bmm
from .scaled_group_bmm import _repair_scaled


@contextmanager
def install():
    with (
        patch.object(layout_bmm, "_repair", _repair_scaled),
        pack_screen_bmm.install() as counts,
    ):
        yield counts
