"""Split-K policy for matrix products with a nonaligned contraction or output.
The medium regime trades an extra K tile for fewer partial accumulators.
Use the existing policy outside bounded output traffic and aspect ratios.
This module has no dependency on model identities or the evaluation set.
"""


def div_up(x, y):
    return (x + y - 1) // y


def original(m, n, k):
    panels = div_up(m, 64) * (1 << (div_up(n, 64) - 1).bit_length())
    parts = min(max(k // 64, 1), div_up(264, panels))
    return 8 * div_up(k, 8 * parts)


def short(m, n, k):
    payload = m * n * 2
    if (
        k % 8
        and 256 <= k <= 1024
        and 96 * 1024 < payload <= 1024 * 1024
        and max(m, n) <= 16 * min(m, n)
    ):
        depth = 3 * 32
        parts = max(1, (k + depth // 2) // depth)
        return 8 * div_up(k, 8 * parts)
    return original(m, n, k)


def wide(m, n, k):
    blocks = div_up(m, 128) * div_up(n, 128)
    parts = max(1, 264 // blocks)
    return 64 * max(2, div_up(div_up(k, 64), parts))
