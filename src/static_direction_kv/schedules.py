"""Restore the archived original and slow-reset policies."""

from static_direction_kv.codec import schedule


def intervals(family, theta):
    if family in ("uniform256", "uniform512", "global"):
        return schedule(family, base=theta, horizon=16384)
    if family not in ("mra", "reset"):
        raise ValueError(family)
    w = schedule("multirate", base=theta, horizon=16384)
    # Slow pairs with intervals >=4096 were all global in the original 16K scheme.
    if family == "mra":
        w[w >= 4096] = 16384
    else:
        import math

        import torch

        f = theta ** (-torch.arange(64).float() / 64)
        w[(w >= 4096) & (64 * f <= 2 * math.pi)] = 4096
    return w
