"""Use the same FlagGems correction budget for gated contractions with one or two left operands.

Given that the destination does not fit in cache, a resident K slab plus
a small set of rounding flags remains on the installed epilogue. Otherwise
screen for incomplete carries on both products. This dispatch heuristic uses
logical array sizes. It does not approximate the answer from the input data.
"""


def streamed(rows, width, depth, cache, shared):
    if min(rows, width, depth, cache) <= 0 or width % 32:
        return False
    size = rows * width
    flags = (size + 7) // 8
    tiles = (depth + 31) // 32
    if 2 * flags > cache or (tiles <= 2 and 2 * size > cache):
        return False
    # The installed two-input rule charges one flag region per distinct
    # left operand and two packed operands per shared memory slab.
    traffic = (1 if shared else 2) * flags * tiles
    slab = 4 * min(depth, 32) * (rows + width)
    if 2 * size > cache and traffic <= cache and slab + flags <= cache:
        return False
    return True
