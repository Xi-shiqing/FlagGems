"""Dimensionless screen for extra BF16 reduction checks.

Use the linear scale for R dependent FP32 rounds, R * u32.
Spend up to 1/1024 of a BF16 unit roundoff on that scale before
invoking explicit carry repair. This is a routing heuristic for the
operator, not a relative error bound under cancellation. Tile padding
does not create new contributions. No shape tables or run state.
"""


def extra_check(length, terms):
    if length < 1 or terms < 1:
        return False
    rounds = (length + terms - 1) // terms
    # u32 == 2^-24 and u_bf16 == 2^-8. Use integer comparisons.
    return rounds * (1 << 10) > (1 << (24 - 8))
