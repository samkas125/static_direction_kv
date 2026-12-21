"""Ablations on the archived score-only selector. Shapes are grouped by KV head."""

import torch as t

from static_direction_kv.calibration import grams, selected_codec, trace
from static_direction_kv.codec import Codec, frames, rotate
from static_direction_kv.selection import trajectory

CUT = 15872


def diagonal(x):
    return t.diag_embed(x.diagonal(dim1=-2, dim2=-1))


def moments(x, keys, pos, w, theta):
    """Marginals of the same four uniform pairs used by retrieval.grams."""
    g, n, k, d = keys.shape
    anchors = frames(pos.reshape(-1), w).reshape(g, n, k, -1)
    q = rotate(x[:, :, None, :], -anchors, theta).reshape(g, n * k, d).double()
    z = rotate(keys, -anchors, theta).reshape(g, n * k, d).double()
    return q.mT @ q / (n * k), z.mean(1, keepdim=True), z.mT @ z / (n * k)


def refit(mom):
    q, mu, kk = mom
    c = kk - mu.mT @ mu
    d = q.size(-1)
    eye = t.eye(d, device=q.device, dtype=q.dtype)
    ridge = 1e-4 * q.diagonal(dim1=-2, dim2=-1).mean(1)[:, None, None]
    L = t.linalg.cholesky(q + ridge * eye)
    a = L.mT @ c @ L
    U = t.linalg.eigh((a + a.mT) / 2).eigenvectors.flip(-1)
    E = L @ U
    var = (E.mT @ c @ E).diagonal(dim1=-2, dim2=-1)
    return (
        mu.float(),
        E.float(),
        t.linalg.inv(E).float(),
        var.clamp_min(1e-12).sqrt()[:, None].float(),
    )


def collect_stats(model, fitted, cases, draw, cut=CUT):
    """Six original units then four replacement units. Never retain the full prefix."""
    records = {mode: [[] for _ in params] for mode, params in fitted.items()}
    rms = [None] * len(fitted["mra"])
    for i, (p, x) in enumerate(cases):
        prefix = model.prefill(p[None].to(model.device))[0]

        def observe(layer, queries, pk):
            # Match random index streams on each replacement and its original unit.
            seed = 11701 + 100 * (i if i < 6 else i - 6) + layer + 10000 * draw
            if i < 6:
                v = pk[:, 8:cut].float().square().mean(1, keepdim=True)
                rms[layer] = v if i == 0 else rms[layer] + v
            data = trace(queries, pk, cut, top=5, random_keys=4, seed=seed)
            a, k, pos, _ = data
            assert a.shape[1] == 96 * (model.heads // model.groups)
            for mode, fit in fitted.items():
                w, params = fit[layer]
                score = grams(data, w, params, model.theta)[1]
                marginal = moments(a, k[:, :, 5:], pos[:, :, 5:], w, model.theta)
                records[mode][layer].append((score, marginal))

        model.decode(x.to(model.device), prefix, None, observer=observe)
        del prefix
    return records, [(v / 6).sqrt() for v in rms]


def pool(units, natural):
    assert len(units) == 10
    idx = [6, 7, 8, 9, 4, 5] if natural else list(range(6))
    scores = [units[i][0] for i in idx]
    pooled = scores[0].clone()
    for z in scores[1:]:
        pooled.add_(z)
    marg = tuple(sum(units[i][1][j] for i in idx) / 6 for j in range(3))
    return (pooled, scores[4], scores[5]), marg


def random_incoming(ids, seed):
    """Preserve each outgoing slot, incoming count and slot rate."""
    gen = t.Generator().manual_seed(seed)
    g, r = ids.shape
    out = ids.cpu().clone()
    for row in out:
        mask = row >= r
        row[mask] = r + t.randperm(128 - r, generator=gen)[: int(mask.sum())]
    return out


def selectors(matrices, bits, extended=True):
    g, p, c = matrices

    def path(gs, eps=0.0):
        return trajectory(gs, bits, epsilon=eps, limit=12)

    full = path((g, p, c))
    diag = path((diagonal(g), p, c))
    ret = {"a0": full[0][:, -1], "diag": diag[0][:, -1]}
    if extended:
        unc = path((g, p, c), None)
        ret["no_guard"] = unc[0][:, -1]
        ret["all_diag"] = path(tuple(diagonal(x) for x in (g, p, c)))[0][:, -1]
        order = t.argsort(g.diagonal(dim1=-2, dim2=-1), dim=1, descending=True, stable=True)
        # Give the most energetic coordinates the highest-rate slots.
        slots = t.argsort(bits, dim=1, descending=True, stable=True)
        ret["top"] = t.empty_like(bits).scatter_(1, slots, order[:, : bits.size(1)]).cpu()
        for name, other in [("diag", diag), ("no_guard", unc)]:
            n = t.minimum(full[2][:, -1], other[2][:, -1])
            group = t.arange(len(n))
            ret["a0_match_" + name] = full[0][group, n]
            ret[name + "_match"] = other[0][group, n]
    return ret


def make_layer(w, params, bits, units, layer, draw, random_maps, mode, theta):
    bits = t.as_tensor(bits, device=w.device, dtype=t.long)
    g, r = bits.shape
    assert (bits > 0).all() and (bits <= 6).all()
    base = Codec(
        w, params[0], params[1][:, :, :r], params[2][:, :r], params[3][:, :, :r], bits, theta
    )
    banks, ids = {}, {}

    def add(name, axes, basis=params):
        banks[name] = selected_codec(base, basis, axes)
        ids[name] = axes.tolist()

    head = "" if mode == "mra" else mode + "_"
    initial = t.arange(r).expand(g, r)
    add(head + "parent", initial)
    for natural in [False, True] if mode == "mra" else [False]:
        label = head + ("natural_" if natural else "")
        matrices, marg = pool(units, natural)
        if mode != "mra":
            add(head + "a0", trajectory(matrices, bits, epsilon=0.0)[0][:, -1])
            continue
        variants = selectors(matrices, bits, extended=not natural)
        for k, v in variants.items():
            add(label + k, v)
        add(label + "refit", initial, refit(marg))
        if not natural:
            for j in range(random_maps):
                add(
                    f"random_{j:02}",
                    random_incoming(variants["a0"], 77113 + 100000 * draw + 1000 * j + layer),
                )
    return banks, ids


def static3(pk, rms, cut=CUT):
    """Three bits per post-RoPE coordinate. Symmetric midrise, fixed range +/-3 RMS."""
    step = (0.75 * rms).clamp_min(1e-9)
    z = pk[:, 8:cut]
    idx = t.floor(z / step + 4).clamp(0, 7).byte()
    rec = (idx.float() - 3.5) * step
    return t.cat([pk[:, :8], rec, pk[:, cut:]], 1)
