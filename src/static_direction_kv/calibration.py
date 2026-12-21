"""Fit the rotary basis, collect score moments G, and exchange directions without constraints."""

import math

import torch as t
from safetensors.torch import load_file, save_file

from static_direction_kv.codec import Codec, fit, frames, rotate
from static_direction_kv.schedules import intervals


def trace(q, pk, cut, top=5, random_keys=4, seed=0):
    """Dense old-key competitors. q [batch,heads,tokens,d]. pk [groups,prefix,d]."""
    b, h, s, d = q.shape
    g = len(pk)
    assert h % g == 0 and 8 + top <= cut <= pk.shape[1]
    # Preserve head-major GQA membership. Each row belongs to one student-query head.
    take = q[:, :, -3:] if b > 1 else q
    x = take.transpose(0, 1).reshape(g, -1, d).float()
    scores = (x @ pk[:, 8:cut].float().mT) / math.sqrt(d)
    vals, ids = scores.topk(top, dim=-1)
    del scores
    gen = t.Generator(device="cpu").manual_seed(seed)
    random = t.randint(8, cut, (*x.shape[:2], random_keys), generator=gen).to(x.device)
    pos = t.cat([ids + 8, random], -1)
    selected = pk[t.arange(g, device=pk.device)[:, None, None], pos].float()
    gap = vals[:, :, :1] - vals[:, :, 1:]
    return x, selected, pos, 1 / (1 + gap.square())


def contributions(x, keys, pos, w, stats, theta):
    """Columns sum to dense logit minus affine mean. Each key has its own query anchor."""
    mu, e, dec, _ = stats
    a = frames(pos.reshape(-1), w).reshape(*pos.shape, -1)
    qloc = rotate(x[:, :, None, :], -a, theta)
    kloc = rotate(keys, -a, theta)
    g, n, k, d = keys.shape
    latent = (kloc.reshape(g, n * k, d) - mu) @ e
    dual = qloc.reshape(g, n * k, d) @ dec.mT
    return (latent * dual).view(g, n, k, d) / math.sqrt(d)


def grams(batch, w, stats, theta):
    x, keys, pos, weight = batch
    contrib = contributions(x, keys, pos, w, stats, theta)
    end = 1 + weight.size(-1)
    margin = contrib[:, :, :1] - contrib[:, :, 1:end]
    # Average over all query/competitor pairs in the unit, weighting near ties more.
    a = (margin * weight.sqrt()[..., None]).flatten(1, 2)
    b = contrib[:, :, end:].flatten(1, 2)
    return (a.mT @ a) / a.size(1), (b.mT @ b) / b.size(1)


def loss(gram, excluded):
    return ((gram @ excluded.unsqueeze(-1)).squeeze(-1) * excluded).sum(-1)


def objective(margin, score, rank, alpha):
    """Normalize each term to the unmodified rank-r loss within a KV group."""
    assert 0 <= alpha <= 1
    out = 0
    for matrix, weight in ((margin, alpha), (score, 1 - alpha)):
        matrix = matrix.double()
        matrix = (matrix + matrix.mT) * 0.5
        m = t.ones_like(matrix[:, 0])
        m[:, :rank] = 0
        denom = loss(matrix, m).clamp_min(1e-14)
        out = out + weight * matrix / denom[:, None, None]
    return out


def swaps(gram, alloc, steps, seed):
    """Best exact one-for-one improvement, with no reuse of removed or inserted axes."""
    g, d, _ = gram.shape
    r = alloc.size(1)
    assert 0 < r <= d and steps >= 0
    group = t.arange(g, device=gram.device)
    keep = t.arange(r, device=gram.device).expand(g, r).clone()
    excluded = (t.arange(d, device=gram.device) >= r).expand(g, d).to(gram.dtype).clone()
    before = loss(gram, excluded)
    diag = gram.diagonal(dim1=-2, dim2=-1)
    quadratic = diag[:, :r, None] + diag[:, None, r:] - 2 * gram[:, :r, r:]
    remove = alloc > 0
    insert = t.ones((g, d - r), dtype=t.bool, device=gram.device)
    for _ in range(min(steps, r, d - r)):
        v = (gram @ excluded.unsqueeze(-1)).squeeze(-1)
        delta = quadratic + 2 * (v[:, :r, None] - v[:, None, r:])
        delta.masked_fill_(~(remove[:, :, None] & insert[:, None, :]), t.inf)
        best, index = delta.flatten(1).min(1)
        i, j = index // (d - r), index % (d - r)
        active = best < -1e-9
        keep[group, i] = t.where(active, j + r, keep[group, i])
        excluded[group, i] += active.to(gram.dtype)
        excluded[group, r + j] -= active.to(gram.dtype)
        remove[group, i] = False
        insert[group, j] = False
    after = loss(gram, excluded)
    if not t.isfinite(after).all() or (after > before + 1e-7).any():
        raise ArithmeticError("Nonmonotone or nonfinite swap objective")
    # Same changed slots and rates. Randomize only the newly admitted directions.
    control = keep.cpu().clone()
    gen = t.Generator().manual_seed(seed)
    for row in control:
        changed = row >= r
        row[changed] = r + t.randperm(d - r, generator=gen)[: int(changed.sum())]
    return keep, control.to(gram.device), before, after


def selected_codec(base, stats, ids):
    """Keep the original slots and bit depths. No selection lookup at inference."""
    mu, e, dec, scale = stats
    ids = t.as_tensor(ids, device=e.device, dtype=t.long)
    g, r = base.alloc.shape
    d = e.size(-1)
    assert ids.shape == (g, r) and int(ids.min()) >= 0 and int(ids.max()) < d
    assert (ids.sort(1).values.diff(dim=1) > 0).all()
    return Codec(
        base.w,
        mu,
        e.gather(2, ids[:, None, :].expand(g, d, r)).contiguous(),
        dec.gather(1, ids[:, :, None].expand(g, r, d)).contiguous(),
        scale.gather(2, ids[:, None, :]),
        base.alloc,
        base.base,
    )


def collect(q, stats, families, cases, cut, params, retain_units=False):
    """One dense pass per calibration unit. Accumulate small matrices, discard traces."""
    result = {fam: [] for fam in families}
    separate = []
    for index, (p, x) in enumerate(cases):
        prefix = q.prefill(p[None].to(q.device))[0]
        unit = {fam: [] for fam in families}

        def observe(layer, queries, pk):
            batch = trace(
                queries,
                pk,
                cut,
                top=1 + params["competitors"],
                random_keys=params["random_keys"],
                seed=11701 + 100 * index + layer,
            )
            for fam in families:
                w, basis = stats[fam][layer]
                pair = grams(batch, w, basis, q.theta)
                if retain_units:
                    unit[fam].append(pair[1].detach().cpu().clone())
                if index == 0:
                    result[fam].append(pair)
                else:
                    for current, delta in zip(result[fam][layer], pair):
                        current.add_(delta)

        q.decode(x.to(q.device), prefix, None, observer=observe)
        del prefix
        print(f"Calibrated margins on unit {index + 1}", flush=True)
        if retain_units:
            separate.append(unit)
    return (result, separate) if retain_units else result


# Study arms that share a fitted basis.
FAMILY = {
    "margin": "mra",
    "random": "mra",
    "score": "mra",
    "rankbase": "mra",
    "rankmargin": "mra",
    "uniformMargin": "uniform512",
}


def family(name):
    return FAMILY.get(name, name)


def calibrate(q, ids, modes, path=None):
    families = list(dict.fromkeys(family(name) for name in modes))
    maps = {k: intervals(k, q.theta).to(q.device) for k in families}
    stats = {k: [] for k in families}
    if path is not None and path.is_file():
        saved = load_file(str(path), device="cpu")
        for name in families:
            for l in range(q.layers):
                stats[name].append(
                    (maps[name], tuple(saved[f"{name}.{l}.{j}"].to(q.device) for j in range(4)))
                )
    else:

        def capture(layer, queries, keys):
            qfit, kfit = queries.half().float(), keys.half().float()
            for name, w in maps.items():
                horizon = 4096 if name == "reset" else 16384
                stats[name].append((w, fit(qfit, kfit, w, horizon=horizon, base=q.theta)))

        q.prefill(ids, record=capture)
        if path is not None:
            tmp = path.with_suffix(".tmp")
            save_file(
                {
                    f"{name}.{l}.{j}": tensor.detach().cpu().contiguous()
                    for name in families
                    for l, (_, params) in enumerate(stats[name])
                    for j, tensor in enumerate(params)
                },
                str(tmp),
            )
            tmp.replace(path)
    table = {mode: maps[family(mode)].tolist() for mode in modes}
    for bank in stats.values():
        for i, (w, values) in enumerate(bank):
            bank[i] = (w, tuple(v.contiguous() for v in values))
    return stats, [dict(layer=l, intervals=table) for l in range(q.layers)]
