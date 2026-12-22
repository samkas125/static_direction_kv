"""Paired crossed bootstrap over calibration draws and shared evaluation units.

Generalises experiments/ablations/analyze.py (same generator, resampling order and percentiles).
Arrays are [m, n]: m independent draws (1 for a single-condition experiment, then only units are
resampled) by n shared evaluation units (catalogs, documents or benchmark items).

Assumptions: generation scores are already on 0..100 per example (benchmarks.py). The
two-sided p-value is 2 * min(P(boot <= 0), P(boot >= 0)) with add-one smoothing, capped at 1; it
is a percentile-bootstrap p-value, so its smallest value is 2 / (reps + 1).
"""

import numpy as np

SEED, REPS = 4201, 10000
LANGUAGE = ("prose", "code")


def resample(m, n, seed=SEED, reps=REPS):
    rng = np.random.default_rng(seed)
    maps = rng.integers(m, size=(reps, m))
    units = rng.integers(n, size=(reps, n))
    return maps, units


def bootstrap(delta, indices):
    """Replicate means; the same unit sample is used for every draw within a replicate."""
    a, b = indices
    return np.concatenate(
        [
            delta[a[j : j + 500, :, None], b[j : j + 500, None, :]].mean((1, 2))
            for j in range(0, len(a), 500)
        ]
    )


def pvalue(vals):
    tail = min((vals <= 0).sum(), (vals >= 0).sum())
    return float(min(1.0, 2 * (1 + tail) / (1 + len(vals))))


def paired(left, right, ppl=False, indices=None):
    """Paired difference left - right of two [m, n] arrays.

    With ppl=True the inputs are per-document mean NLLs and the result is the perplexity change
    100 * expm1(mean NLL difference). One unit gives a point estimate only.
    """
    delta = np.asarray(left, float) - np.asarray(right, float)
    scale = (lambda v: 100 * np.expm1(v)) if ppl else (lambda v: v)
    m, n = delta.shape
    each = scale(delta.mean(1))
    out = dict(
        delta=float(scale(delta.mean())),
        lo95=None,
        hi95=None,
        p=None,
        n_draws=m,
        n_units=n,
        draw_sd=float(each.std(ddof=1)) if m > 1 else None,
        per_draw=each.tolist(),
    )
    if n > 1:
        vals = scale(bootstrap(delta, indices or resample(m, n)))
        out["lo95"], out["hi95"] = np.percentile(vals, [2.5, 97.5]).tolist()
        out["p"] = pvalue(vals)
    return out


def holm(ps):
    """Holm step-down adjusted p-values. None entries are ignored and returned as None."""
    order = sorted((p, i) for i, p in enumerate(ps) if p is not None)
    out, running = [None] * len(ps), 0.0
    for rank, (p, i) in enumerate(order):
        running = max(running, min(1.0, (len(order) - rank) * p))
        out[i] = running
    return out


def unit_values(result, domain):
    """Per-unit summary of one method's record: metric name -> float."""
    if "score" in result:
        return {"score": float(result["score"])}
    out = {}
    if domain not in LANGUAGE and "correct" in result:
        out["accuracy_pct"] = 100 * float(np.mean(result["correct"]))
    for key in ("nll", "kl"):
        if key in result:
            out[key] = float(np.mean(result[key]))
    if domain in LANGUAGE and "agree" in result:
        out["agree_pct"] = 100 * float(np.mean(result["agree"]))
    return out


# unit metric -> (name of the paired difference, is a perplexity change)
CONTRASTS = {
    "score": [("score", False)],
    "accuracy_pct": [("accuracy_pp", False)],
    "nll": [("nll_nats", False)],
    "kl": [("kl_nats", False)],
    "agree_pct": [("agree_pp", False)],
}


def contrasts(metric, domain):
    extra = [("ppl_pct", True)] if metric == "nll" and domain in LANGUAGE else []
    return extra + CONTRASTS[metric]


def arrays(draws, domain):
    """draws: one list of unit records per draw. Returns (unit ids, {method: {metric: [m, n]}}).

    Units are those of this domain present in every draw, in the first draw's order; methods are
    those present in every such record. Gold answers and positions must agree across draws.
    """
    maps = [{str(r["unit"]): r for r in group if r["domain"] == domain} for group in draws]
    units = [u for u in maps[0] if all(u in m for m in maps[1:])]
    if not units:
        return [], {}
    for m in maps[1:]:
        for u in units:
            for key in ("gold", "position"):
                if m[u].get(key) != maps[0][u].get(key):
                    raise ValueError(f"{key} differs across draws for {domain} unit {u}")
    methods = list(maps[0][units[0]]["results"])
    methods = [k for k in methods if all(k in m[u]["results"] for m in maps for u in units)]
    out = {}
    for k in methods:
        rows = [[unit_values(m[u]["results"][k], domain) for u in units] for m in maps]
        metrics = [x for x in rows[0][0] if all(x in v for row in rows for v in row)]
        out[k] = {x: np.array([[v[x] for v in row] for row in rows]) for x in metrics}
    randoms = [v for k, v in out.items() if k.startswith("random_")]
    if randoms:
        out["random_mean"] = {x: np.mean([v[x] for v in randoms], axis=0) for x in randoms[0]}
    return units, out


def position_quarters(draws, domain, context):
    """Per draw and context quarter: (draw index, quarter, method, n questions, n correct)."""
    for i, group in enumerate(draws):
        rows = [r for r in group if r["domain"] == domain and r.get("position") is not None]
        if not rows:
            continue
        quarter = np.concatenate([np.array(r["position"]) for r in rows]) * 4 // context
        for method in rows[0]["results"]:
            if not all("correct" in r["results"].get(method, {}) for r in rows):
                continue
            hit = np.concatenate([np.array(r["results"][method]["correct"]) for r in rows])
            for q in range(4):
                mask = quarter == q
                yield i, q + 1, method, int(mask.sum()), int(hit[mask].sum())
