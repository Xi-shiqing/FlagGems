"""Identify CUDA math-SDPA arithmetic schedules from tile utilization and alignment.

The coefficients were fitted on random operator inputs (fithead19 and fitpv19).
No model, sequence, output, or benchmark identity enters the choice.
"""

import math


def _fill(tiles, capacity):
    return tiles / (capacity * ((tiles + capacity - 1) // capacity))


def grouped(h, m, d):
    a = h * ((m + 63) // 64)
    narrow = _fill(a * ((m + 127) // 128), 4 * 132)
    wide = _fill(a * ((m + 255) // 256), 4 * 132)
    return (
        6.661 * (m % 4 == 0)
        + 5.218 * d / 32
        + 0.276 * math.log2(h * m * m * d / 2**24)
        + 10.844 * narrow
        - 3.950 * wide
    ) >= 10.662


def value(h, m, d):
    """0 for serial, 1 for tail padding and 2 for leading residue."""
    if m % 4 == 0:
        return 2 if m % 8 and m * d <= 16384 else 1
    if m < 128 and (m <= 64 or h * m * d <= 20480):
        return 0
    if m < 128:
        return 1
    n64, n32, n128 = (m + 63) // 64, (m + 31) // 32, (m + 127) // 128
    full = _fill(h * n64, 132)
    partial = _fill(h * n32, 66)
    large = _fill(h * n128, 264)
    take = (
        1.292 * d / 32
        + 0.608 * m / 1024
        + 12.629 * full * m / (64 * n64)
        - 7.517 * partial * m / (32 * n32)
        + 12.727 * full
        - 4.968 * large
    )
    return 2 if take >= 7.698 else 1
