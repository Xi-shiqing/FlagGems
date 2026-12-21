"""Full arithmetic control on PPU, with individual component families for ablations.
The caller provides only the operator context, no access to inputs or scoring.
"""

from collections import Counter
from functools import partial
from unittest.mock import patch

from . import (
    batchedguard19,
    block_stream19,
    broad_product19,
    compactwave19,
    gate_study19,
)
from . import mixedvol19 as fullrange19
from . import odd_stream19, oddspan19, packloop19, select_tri19, two_carry19


def subset(st, keys):
    # C contraction, H small heads, P partitions, S streaming attention,
    # G gate epilogue, T triangle attention, V outer, D interleaved, Q square.
    variants = {}
    if "C" in keys:
        variants["compact"] = st.enter_context(compactwave19.install())
    if "H" in keys:
        variants["head"] = st.enter_context(packloop19.install())
    if "P" in keys:
        variants["partial"] = st.enter_context(batchedguard19.install(oddspan19.choose))
    if "S" in keys:
        variants["stream"] = st.enter_context(block_stream19.install())
    if "G" in keys:
        st.enter_context(
            patch.object(
                gate_study19, "packed", partial(two_carry19.fused, binary=True)
            )
        )
        variants["gate"] = st.enter_context(gate_study19.install())
    if "T" in keys:
        variants["triangle"] = st.enter_context(select_tri19.install())
    if "V" in keys:
        variants["outer"] = st.enter_context(fullrange19.install())
    if "D" in keys:
        variants["interleaved"] = st.enter_context(broad_product19.install(Counter()))

    def square(a, b, y):
        return a.size(1) == a.size(2) == b.size(2) and (a.stride(1) < a.stride(2)) != (
            b.stride(1) < b.stride(2)
        )

    if "Q" in keys:
        variants["square"] = st.enter_context(
            odd_stream19.install(limit=square, words=16, lanes=16)
        )
    return variants


def bind(st, bf, floating=""):
    if floating:
        raise ValueError("Unexpected FP32 override")
    return subset(st, bf)
