"""Use a common BF16 reduction policy for all depths of a transposed outer product."""

from unittest.mock import patch

from . import (
    broad_product19,
    fullrange19,
    fullstack20,
    longtri20,
    odd_stream19,
    widevol19,
)
from .carrylimit20 import extra_check


def eligible(test, terms):
    def selected(a, b, y):
        return test(a, b, y) and extra_check(a.size(2), terms)

    return selected


def check_outer(m, k, n):
    # A 64x64 output tile shares an accumulation plan. Count output
    # tiles, independently of the resident depth, so changing the
    # number of non-padding rows doesn't change the summation rule.
    # Compare one FP32 rounding unit per tile with a BF16 unit.
    # The tile budget is an empirical dispatch policy, not a bound.
    tiles = ((m + 63) // 64) * ((n + 63) // 64)
    return min(m, k, n) > 0 and tiles >= 1 << (24 - 8)


def outer(test):
    def selected(a, b, y):
        return test(a, b, y) and check_outer(a.size(1), a.size(2), b.size(2))

    return selected


def square(a, b, y):
    return a.size(1) == a.size(2) == b.size(2) and (a.stride(1) < a.stride(2)) != (
        b.stride(1) < b.stride(2)
    )


def bind(st, keys="CSGTVDQ", floating=""):
    assert not (set(keys) - set("CSGHPTVDQ"))
    core = "".join(k for k in keys if k not in "TVDQ")
    seen = fullstack20.bind(st, core, floating)
    if "T" in keys:
        seen["triangle"] = st.enter_context(longtri20.install())
    if "V" in keys:
        for mod in (fullrange19, widevol19):
            st.enter_context(patch.object(mod, "eligible", outer(mod.eligible)))
        seen["outer"] = st.enter_context(widevol19.install())
    if "D" in keys:
        st.enter_context(
            patch.object(broad_product19, "layout", eligible(broad_product19.layout, 8))
        )
        seen["interleaved"] = st.enter_context(broad_product19.install())
    if "Q" in keys:
        seen["square"] = st.enter_context(
            odd_stream19.install(limit=eligible(square, 8), words=16, lanes=16)
        )
    return seen
