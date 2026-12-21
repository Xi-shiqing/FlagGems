"""Bound a dense BF16 reduction-tree change to one less FP32 partial."""

from .aspect19 import div_up, original
from .merge19 import choose as propose


def choose(m, n, k):
    prior = original(m, n, k)
    new = propose(m, n, k)
    if new > prior and div_up(k, prior) - div_up(k, new) == 1:
        return new
    return prior


def approve(lost, won):
    # A conservative directional guard, not a statistical claim.
    excess = lost - won
    return excess <= 0 or excess * excess <= 4 * (lost + won)
