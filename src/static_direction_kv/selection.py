"""Constrained greedy direction exchange (A0, paper Algorithm 1) and its budgeted variants."""

import hashlib

import numpy as np
import torch as t

from static_direction_kv.calibration import loss, objective, swaps

CAPS = (0, 1, 2, 4, 6, 8, 12)
EPSILONS = (0.0, 0.01, 0.03)


def normalized(matrix, excluded):
    matrix = matrix.double()
    matrix = (matrix + matrix.mT) * 0.5
    return matrix / loss(matrix, excluded).clamp_min(1e-14)[:, None, None]


def deltas(gram, excluded, rank):
    """Exact change for every retained-to-omitted replacement."""
    diag = gram.diagonal(dim1=-2, dim2=-1)
    v = (gram @ excluded.unsqueeze(-1)).squeeze(-1)
    return (
        diag[:, :rank, None]
        + diag[:, None, rank:]
        - 2 * gram[:, :rank, rank:]
        + 2 * (v[:, :rank, None] - v[:, None, rank:])
    )


def trajectory(grams, alloc, epsilon=None, limit=12):
    """Return group-local ordered prefixes including the empty prefix."""
    pooled, prose, code = grams
    groups, rank = alloc.shape
    width = pooled.shape[1]
    device = alloc.device
    removed = (t.arange(width, device=device) >= rank).expand(groups, width).double().clone()
    zero = removed.clone()
    # Preserve the original pooled score-only normalization and algebra.
    g = objective(pooled, pooled, rank, 0.0)
    gprose, gcode = normalized(prose, zero), normalized(code, zero)
    base = t.arange(rank, device=device).expand(groups, rank).clone()
    keep = base.clone()
    outgoing = alloc > 0
    incoming = t.ones((groups, width - rank), dtype=t.bool, device=device)
    group = t.arange(groups, device=device)
    ids = [keep.clone()]
    losses = [t.stack([loss(a, removed) for a in (g, gprose, gcode)], dim=1)]
    for _ in range(min(limit, rank, width - rank)):
        change = deltas(g, removed, rank)
        legal = outgoing[:, :, None] & incoming[:, None, :]
        if epsilon is not None:
            for index, domain in enumerate((gprose, gcode), 1):
                legal &= (
                    losses[-1][:, index, None, None] + deltas(domain, removed, rank)
                    <= 1 + epsilon + 1e-12
                )
        change.masked_fill_(~legal, t.inf)
        best, index = change.flatten(1).min(1)
        active = best < -1e-9
        i, j = index // (width - rank), index % (width - rank)
        keep[group, i] = t.where(active, j + rank, keep[group, i])
        removed[group, i] += active.to(removed.dtype)
        removed[group, rank + j] -= active.to(removed.dtype)
        outgoing[group, i] = False
        incoming[group, j] = False
        after = t.stack([loss(a, removed) for a in (g, gprose, gcode)], dim=1)
        if not t.isfinite(after).all() or (after[:, 0] > losses[-1][:, 0] + 1e-10).any():
            raise ArithmeticError("Invalid score trajectory")
        if epsilon is not None and (after[:, 1:][active] > 1 + epsilon + 1e-10).any():
            raise ArithmeticError("Accepted swap exceeded a cumulative language bound")
        ids.append(keep.clone())
        losses.append(after)
    result = t.stack(ids, dim=1).cpu()
    scores = t.stack(losses, dim=1).cpu()
    counts = (result >= rank).sum(-1)
    assert result[:, 0].equal(base.cpu())
    for i in range(groups):
        end = int(counts[i, -1])
        assert t.equal(counts[i, : end + 1], t.arange(end + 1))
    return result, scores, counts


def assert_original(score, alloc, ids):
    rank = alloc.size(1)
    expected, _, _, _ = swaps(objective(score, score, rank, 0.0), alloc, 12, 0)
    t.testing.assert_close(ids[:, -1], expected.cpu(), atol=0, rtol=0)


def pack_directions(traces, counts):
    """Materialize one prefix per group in layer/head order."""
    output = []
    offset = 0
    for ids, scores, actual in traces:
        g = ids.shape[0]
        chosen = t.tensor(counts[offset : offset + g])
        group = t.arange(g)
        assert (chosen <= actual[:, -1]).all()
        selected = ids[group, chosen]
        actual_counts = actual[group, chosen]
        assert actual_counts.equal(chosen)
        output.append(
            dict(
                ids=selected.tolist(),
                counts=chosen.tolist(),
                loss=scores[group, chosen].tolist(),
                initial=scores[:, 0].tolist(),
            )
        )
        offset += g
    assert offset == len(counts)
    return output


def cap_counts(traces, cap):
    return [min(cap, int(n)) for _, _, actual in traces for n in actual[:, -1]]


def utility_curves(traces):
    curves = []
    for _, scores, counts in traces:
        for s, n in zip(scores, counts[:, -1]):
            state = s[: int(n) + 1]
            gain = state[0, 0] - state[:, 0]
            penalty = (state[:, 1:] - state[0, 1:]).clamp_min(0).sum(1)
            utility = (gain - 0.5 * penalty).numpy()
            utility[0] = 0.0
            curves.append(utility)
    return curves


def knapsack(curves, total):
    if total < 0 or total > sum(len(v) - 1 for v in curves):
        raise ValueError(f"Unattainable matched swap total {total}")
    score = np.full(total + 1, -np.inf)
    score[0] = 0
    choices = np.zeros((len(curves), total + 1), dtype=np.int8)
    for row, curve in enumerate(curves):
        current = np.full_like(score, -np.inf)
        for n, value in enumerate(curve[: total + 1]):
            proposal = score[: total + 1 - n] + value
            target = current[n:]
            improved = proposal > target
            target[improved] = proposal[improved]
            choices[row, n:][improved] = n
        score = current
    assert np.isfinite(score[total])
    result = []
    remaining = total
    for row in range(len(curves) - 1, -1, -1):
        n = int(choices[row, remaining])
        result.append(n)
        remaining -= n
    result.reverse()
    assert remaining == 0 and sum(result) == total
    return result


def round_robin(traces, total):
    caps = cap_counts(traces, 12)
    if not 0 <= total <= sum(caps):
        raise ValueError("Round-robin total is unattainable")
    output = [0] * len(caps)
    # Independent of outcomes and fixed across comparison budgets.
    order = np.random.default_rng(77113).permutation(len(caps))
    for _ in range(12):
        for i in order:
            if total and output[i] < caps[i]:
                output[i] += 1
                total -= 1
    assert total == 0
    return output


def map_hash(ids, slots, frame):
    digest = hashlib.sha256(frame.encode())
    for coords, bits in zip(ids, slots):
        for item in (coords, bits):
            digest.update(np.asarray(item, dtype=np.uint8).tobytes())
    return digest.hexdigest()
