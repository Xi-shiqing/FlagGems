"""Optional BF16 prefix and scatter corrections."""

from unittest.mock import patch

from . import resident_wave_scatter as wave
from .prefix_budget20 import bind
from .stable_guard20 import StableGuard


def install(st, observer=None):
    st.enter_context(patch.object(wave, "_scatter", StableGuard(wave._scatter)))
    return bind(st, "CHSGTVDQ", "")
