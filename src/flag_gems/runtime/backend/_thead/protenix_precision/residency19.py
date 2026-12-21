"""Cap split-K by a wave of thread blocks for a narrow, tall output.

The underlying kernel works in 64-row tiles and K panels of 32 values.
Choose the smallest of one or two reference waves giving <=4 K panels
in each partition. Retain the established policy on other layouts.
"""

from .aspect19 import div_up, original


def choose(m, n, k):
    base = original(m, n, k)
    if not (k % 8 and 256 <= k <= 1024 and 64 < n <= 128 and m >= n):
        return base
    tiles = div_up(m, 64) * div_up(n, 64)
    for blocks in (132, 264):
        pieces = min(k // 64, blocks // tiles)
        if not pieces:
            continue
        part = 8 * div_up(k, 8 * pieces)
        if 64 <= part <= 4 * 32:
            return part
    return base
