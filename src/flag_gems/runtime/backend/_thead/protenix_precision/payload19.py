"""Require a minimal amount of output work in a single wave of a narrow split-K product."""

from .aspect19 import div_up, original


def choose(m, n, k):
    base = original(m, n, k)
    if not (k % 8 and 256 <= k <= 1024 and 64 < n <= 128 and m >= n):
        return base
    tiles = div_up(m, 64) * div_up(n, 64)
    for blocks in (132, 264):
        parts = min(k // 64, blocks // tiles)
        if parts < 1:
            continue
        # Narrow rows leave lanes unused. Avoid an extra reduction wave
        # only when one wave has at least two full 128-column spans of work.
        if blocks == 132 and n * parts < 2 * 128:
            continue
        step = 8 * div_up(k, 8 * parts)
        if 64 <= step <= 128:
            return step
    return base
