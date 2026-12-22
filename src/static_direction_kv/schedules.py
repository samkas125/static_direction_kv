"""Restore the archived original and slow-reset policies."""

import torch as t

from static_direction_kv.codec import schedule


def intervals(family, theta, horizon=16384):
    """Frame interval per rotary pair. `horizon` is the interval of the global pairs."""
    if family in ("uniform256", "uniform512", "uniform2048", "global"):
        return schedule(family, base=theta, horizon=horizon)
    if family == "shuffled":
        w = intervals("mra", theta, horizon)
        return w[t.randperm(len(w), generator=t.Generator().manual_seed(2026))]
    if family not in ("mra", "reset"):
        raise ValueError(family)
    w = schedule("multirate", base=theta, horizon=horizon)
    # Slow pairs with intervals >=4096 were all global in the original 16K scheme.
    if family == "mra":
        w[w >= 4096] = horizon
    else:
        import math

        f = theta ** (-t.arange(64).float() / 64)
        w[(w >= 4096) & (64 * f <= 2 * math.pi)] = 4096
    return w
