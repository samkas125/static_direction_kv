"""External key-cache baselines. Keys only: values stay dense, as do positions 0..7 and cut onward.

Sources: KIVI arXiv 2402.02750 (code github.com/jy-yuan/KIVI), KQ-SVD arXiv 2512.05916,
GRACE arXiv 2604.16983, ThinK arXiv 2407.21018. FAITHFUL / ADAPTED per method is in LABELS.

Stored bits are per compressed key per KV head and include all metadata that depends on the data.
Static per-model tables (bases, slot bits, calibrated scales) are not counted, as for our methods.

Assumptions and deviations:
- Everything works on post-RoPE keys, and statistics of K use only the compressed positions.
- KIVI: groups of 32 keys start at position 8. The last, short group is quantised too (the paper
  keeps a residual in full precision; here the dense tail is the only full-precision window).
  Scale and zero point are rounded to BF16, the 16 bits that are counted.
- KQ-SVD: K is the keys and Q all queries (prefix and question) of the six calibration cases, per
  layer and KV head, grouped queries stacked. Rank comes from the bit budget, not the paper's
  energy threshold. No centring. A 1e-6 relative ridge is added only if Cholesky fails.
  Coefficients of the unquantised variant are rounded to BF16.
- KQ-SVD quantised: directions in singular-value order, highest-rate slot first, static
  calibration RMS per direction as the scale.
- GRACE and ThinK: per prompt, layer and KV head from the queries of the last 32 prefix positions
  (ThinK's and SnapKV's window; GRACE states none), grouped queries stacked. The question is not
  part of the compressed prefix in the retrieval protocol, so it is not observed there.
- GRACE: the clamp bounds [a, b] of the protected fraction are not published, so no clamp is
  applied: protected are the channels whose key norm exceeds mean + std (population std) of the
  head's channel norms, cut to the number kept, largest first.
- GRACE/ThinK quantised: static calibration RMS per raw channel as the scale. Among the kept
  channels the larger RMS gets the higher-rate slot, so only the channel mask is per prompt.
"""

import hashlib
import json
from pathlib import Path

import torch as t
from safetensors.torch import load_file, save_file

from static_direction_kv import engine
from static_direction_kv.codec import Codec
from static_direction_kv.engine import CodecMethod, KeyMethod
from static_direction_kv.evaluation import reconstruct
from static_direction_kv.panels import ARCH, digest
from static_direction_kv.schedules import intervals

PROTECTED = 8
CUT = 15872
CTX = 16384
GROUP = 32
WINDOW = 32
BUDGET = 384
FLOAT_BITS = 16
NO_ROTATION = 1 << 30  # interval longer than any context: the global frame

LABELS = {
    "kivi2": ("FAITHFUL (keys-only)", "KIVI arXiv 2402.02750, 2-bit keys, G=32"),
    "kivi3": ("ADAPTED: 3-bit is not in KIVI", "KIVI arXiv 2402.02750 rule at 3 bits"),
    "kivi4": ("FAITHFUL (keys-only)", "KIVI arXiv 2402.02750 rule at 4 bits"),
    "kq_svd": ("FAITHFUL (keys-only), rank set by budget", "KQ-SVD arXiv 2512.05916, 24 BF16"),
    "kq_svd_q": ("ADAPTED: scalar-quantised at our slots", "KQ-SVD arXiv 2512.05916 ordering"),
    "grace_24": ("FAITHFUL (keys-only), no clamp, 24 channels", "GRACE arXiv 2604.16983"),
    "grace_51": ("FAITHFUL (keys-only), no clamp", "GRACE arXiv 2604.16983 at 60% pruning"),
    "grace_q": ("ADAPTED: our widths and scalar quantiser", "GRACE arXiv 2604.16983 selection"),
    "think_24": ("FAITHFUL (keys-only), 24 channels", "ThinK arXiv 2407.21018 query-driven"),
    "think_q": ("ADAPTED: our widths and scalar quantiser", "ThinK arXiv 2407.21018 selection"),
    "channel4": ("repository reference", "evaluation.reconstruct channel4 (64-key min-max)"),
}
NAMES = tuple(LABELS)
EXTERNAL = tuple(n for n in NAMES if n != "channel4")


def _splice(pk, rec, cut):
    return t.cat((pk[:, :PROTECTED], rec, pk[:, cut:]), 1)


class Kivi(KeyMethod):
    """Per-channel asymmetric uniform quantisation in groups of GROUP keys."""

    def __init__(self, bits, cut=CUT, width=128):
        self.name, self.code = f"kivi{bits}", bits
        n = cut - PROTECTED
        groups = -(-n // GROUP)
        self.bits = bits * width + groups * width * 2 * FLOAT_BITS / n

    def keys(self, layer, pk, cut, q=None):
        x = pk[:, PROTECTED:cut]
        g, n, d = x.shape
        pad = -n % GROUP
        if pad:
            x = t.cat((x, x[:, -1:].expand(g, pad, d)), 1)  # repeats leave min and max unchanged
        x = x.reshape(g, -1, GROUP, d)
        top = 2**self.code - 1
        low, high = x.aminmax(dim=2, keepdim=True)
        zero = low.bfloat16().float()
        scale = ((high - low) / top).bfloat16().float()
        codes = ((x - zero) / t.where(scale > 0, scale, 1)).round().clamp(0, top)
        return _splice(pk, (codes * scale + zero).flatten(1, 2)[:, :n], cut)


class Channel4(KeyMethod):
    """The repository's existing 64-key, 4-bit channel mode."""

    def __init__(self, cut=CUT, width=128):
        self.name = "channel4"
        self.bits = 4 * width + cut // 64 * width * 2 * FLOAT_BITS / (cut - PROTECTED)

    def keys(self, layer, pk, cut, q=None):
        return reconstruct(pk, None, cut, "channel4")


class Projection(KeyMethod):
    """Unquantised low-rank coefficients, stored in BF16."""

    def __init__(self, name, bases):
        self.name, self.bases = name, bases
        self.bits = float(FLOAT_BITS * bases[0][0].size(-1))

    def keys(self, layer, pk, cut, q=None):
        enc, dec = self.bases[layer]
        coefficients = (pk[:, PROTECTED:cut] @ enc).bfloat16().float()
        return _splice(pk, coefficients @ dec, cut)


def kq_svd_basis(gq, gk, ridge=1e-6):
    """Query and key second moments [groups, d, d] -> (enc [g,d,d], dec [g,d,d]), ordered.

    With Gq = L L^T and V the eigenvectors of L^T Gk L, K L V_r V_r^T L^-1 is the rank-r
    truncation that minimises ||(K - K~) Q^T||, i.e. KQ-SVD's K A B^T.
    """
    gq, gk = gq.double(), gk.double()
    low, info = t.linalg.cholesky_ex(gq)
    if info.any():
        eye = t.eye(gq.size(-1), device=gq.device, dtype=gq.dtype)
        mean = gq.diagonal(dim1=-2, dim2=-1).mean(-1)[:, None, None]
        low = t.linalg.cholesky(gq + ridge * mean * eye)
    a = low.mT @ gk @ low
    v = t.linalg.eigh((a + a.mT) / 2).eigenvectors.flip(-1)
    dec = t.linalg.solve_triangular(low, v.mT, upper=False, left=False)
    return (low @ v), dec


def slot_order(alloc):
    """Slot index of the i-th most important direction: highest rate first, stable."""
    return alloc.argsort(dim=1, descending=True, stable=True)


def kq_svd_codecs(gq, gk, count, slots, theta):
    """Per-layer global-frame Codec over the leading KQ-SVD directions at the given slot bits."""
    bank = []
    for layer, bits in enumerate(slots):
        enc, dec = kq_svd_basis(gq[layer], gk[layer])
        alloc = t.as_tensor(bits, device=enc.device, dtype=t.long)
        g, r = alloc.shape
        d = enc.size(-1)
        ids = t.empty_like(alloc).scatter_(1, slot_order(alloc), t.arange(r, device=enc.device).expand(g, r))  # fmt: skip
        enc = enc.gather(2, ids[:, None, :].expand(g, d, r))
        dec = dec.gather(1, ids[:, :, None].expand(g, r, d))
        second = (enc * (gk[layer].double() @ enc)).sum(1) / count
        bank.append(
            Codec(
                t.full((d // 2,), NO_ROTATION, dtype=t.long, device=enc.device),
                t.zeros(g, 1, d, device=enc.device),
                enc.float().contiguous(),
                dec.float().contiguous(),
                second.clamp_min(1e-24).sqrt().float()[:, None],
                alloc,
                theta,
            )
        )
    return bank


def protected_channels(gk, n_keep):
    """Channels with key norm above mean + std, at most n_keep of them. gk [groups,d,d]."""
    norm = gk.diagonal(dim1=-2, dim2=-1).clamp_min(0).sqrt()
    salient = norm > norm.mean(1, keepdim=True) + norm.std(1, correction=0, keepdim=True)
    rank = norm.argsort(dim=1, descending=True, stable=True).argsort(dim=1)
    return salient & (rank < n_keep)


def grace_mask(gq, gk, n_keep):
    """GRACE Algorithm 1 (MIES) on all KV heads at once -> kept channels [groups, d]."""
    w = gq * gk
    g, d, _ = w.shape
    rows = t.arange(g, device=w.device)
    score = w.diagonal(dim1=-2, dim2=-1).clone()
    keep = t.ones(g, d, dtype=t.bool, device=w.device)
    candidate = ~protected_channels(gk, n_keep)
    for _ in range(d - n_keep):
        j = score.masked_fill(~candidate, t.inf).argmin(1)
        keep[rows, j] = False
        candidate[rows, j] = False
        score += 2 * w[rows, :, j]
    return keep


def think_mask(gq, gk, n_keep):
    """ThinK: top n_keep of ||Q[:,j] K[:,j]^T||_F = |Q[:,j]| |K[:,j]|."""
    score = gq.diagonal(dim1=-2, dim2=-1) * gk.diagonal(dim1=-2, dim2=-1)
    top = score.argsort(dim=1, descending=True, stable=True)[:, :n_keep]
    return t.zeros_like(score, dtype=t.bool).scatter_(1, top, True)


RULES = {"grace": grace_mask, "think": think_mask}


class Pruned(KeyMethod):
    """Per-prompt channel selection. BF16 channels, or scalar-quantised when rms and slots given."""

    needs_queries = True
    query_tokens = WINDOW

    def __init__(self, name, rule, n_keep=None, rms=None, slots=None, cut=CUT, width=128):
        self.name, self.rule, self.n_keep = name, RULES[rule], n_keep
        self.rms, self.slots = rms, slots
        mask_bits = width / (cut - PROTECTED)
        if slots is None:
            self.bits = FLOAT_BITS * n_keep + mask_bits
        else:
            rates = [sum(map(sum, layer)) / len(layer) for layer in slots]
            self.bits = sum(rates) / len(rates) + mask_bits

    def mask(self, x, q, n_keep):
        """x [groups, n, d] compressed keys, q [groups, heads/groups, m, d]."""
        q = q[:, :, -self.query_tokens :].flatten(1, 2).double()
        x = x.double()
        return self.rule(q.mT @ q, x.mT @ x, n_keep)

    def keys(self, layer, pk, cut, q=None):
        x = pk[:, PROTECTED:cut]
        if q is None:
            raise ValueError(f"{self.name} needs prompt queries")
        if self.slots is None:
            keep = self.mask(x, q, self.n_keep)
            return _splice(pk, x.bfloat16().float() * keep[:, None, :], cut)
        alloc = t.as_tensor(self.slots[layer], device=x.device, dtype=t.long)
        g, r = alloc.shape
        keep = self.mask(x, q, r)
        rms = self.rms[layer].to(x.device)
        best = rms.masked_fill(~keep, -1).argsort(dim=1, descending=True, stable=True)[:, :r]
        ids = t.empty_like(alloc).scatter_(1, slot_order(alloc), best)
        index = ids[:, None, :].expand(g, x.size(1), r)
        codec = Codec(None, None, None, None, rms.gather(1, ids)[:, None], alloc)
        values = codec.quantize(x.gather(2, index))
        return _splice(pk, t.zeros_like(x).scatter_(2, index, values), cut)


def collect_moments(model, cases, cut=CUT, cache=None):
    """Summed Gq (all queries), Gk (keys 8..cut-1), [layers, groups, d, d], over the cases."""
    path = None
    if cache is not None:
        key = [str(getattr(model, "path", "")), str(model.dtype), model.layers, cut]
        key.append([digest([p.tolist(), x.tolist()]) for p, x in cases])
        name = hashlib.sha256(json.dumps(key).encode()).hexdigest()[:20]
        path = Path(cache) / f"baseline_moments_{name}.safetensors"
        if path.is_file():
            saved = load_file(str(path), device="cpu")
            return {k: v.to(model.device) for k, v in saved.items()}
    d, g = model.width, model.groups
    shape = (model.layers, g, d, d)
    gq, gk = (t.zeros(shape, dtype=t.float64, device=model.device) for _ in range(2))
    queries, keys = 0, 0

    for p, x in cases:

        def record(layer, q, k):  # q [b,groups,heads/groups,s,d], k [b,groups,s,d]
            rows = q[0].flatten(1, 2).double()
            old = k[0, :, PROTECTED:cut].double()
            gq[layer] += rows.mT @ rows
            gk[layer] += old.mT @ old

        def observe(layer, q, pk):  # q [b,heads,s,d], heads of one KV group are consecutive
            rows = q.transpose(0, 1).reshape(g, -1, d).double()
            gq[layer] += rows.mT @ rows

        ids = p[None].to(model.device)
        model.prefill(ids, record=record)
        prefix = model.prefill(ids)[0]
        model.decode(x.to(model.device), prefix, None, observer=observe)
        queries += (len(p) + x.numel()) * (model.heads // g)
        keys += min(cut, len(p)) - PROTECTED
        del prefix
    out = dict(gq=gq / queries, gk=gk / keys, count=t.ones((), device=model.device))
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        save_file({k: v.cpu().contiguous() for k, v in out.items()}, str(tmp))
        tmp.replace(path)
    return out


def our_slots(model, ctx=CTX, cache=None):
    """The 384-bit slot plan of our methods: the archived table on Qwen3-4B."""
    conf = getattr(model, "conf", {})
    if (model.layers, model.groups, conf.get("hidden_size")) == (36, 8, 2560):
        return ARCH["slots"]
    horizon = max(ctx, CTX)
    w = intervals("mra", model.theta, horizon=horizon).to(model.device)
    fit = engine.default_fit_ids(model)
    params = engine.fit_basis(model, fit, {"mra": w}, horizon=ctx, cache=cache)["mra"]
    return engine.slot_plan(model, w, params, BUDGET)


def make_all(model, names=NAMES, *, cases=None, ctx=CTX, cut=None, cache=None, slots=None):
    """{name: KeyMethod} sharing one calibration. cases default to engine.calibration_inputs."""
    cut = engine.cut_for(ctx) if cut is None else cut
    d = getattr(model, "width", 128)
    unknown = set(names) - set(NAMES)
    if unknown:
        raise ValueError(f"Unknown baselines {sorted(unknown)}")
    moments = None
    if set(names) & {"kq_svd", "kq_svd_q", "grace_q", "think_q"}:
        cases = engine.calibration_inputs(model, 0, ctx) if cases is None else cases
        moments = collect_moments(model, cases, cut, cache)
    if slots is None and set(names) & {"kq_svd_q", "grace_q", "think_q"}:
        slots = our_slots(model, ctx, cache)

    def build(name):
        if name.startswith("kivi"):
            return Kivi(int(name[-1]), cut, d)
        if name == "channel4":
            return Channel4(cut, d)
        if name == "kq_svd":
            bases = []
            for gq, gk in zip(moments["gq"], moments["gk"]):
                enc, dec = kq_svd_basis(gq, gk)
                r = BUDGET // FLOAT_BITS
                bases.append((enc[..., :r].float(), dec[:, :r].float()))
            return Projection(name, bases)
        if name == "kq_svd_q":
            # gk is already a mean, so the count entering the RMS is one.
            bank = kq_svd_codecs(moments["gq"], moments["gk"], 1, slots, model.theta)
            return CodecMethod(name, bank)
        rule, kind = name.split("_")
        if kind == "q":
            rms = [v.diagonal(dim1=-2, dim2=-1).clamp_min(1e-24).sqrt().float() for v in moments["gk"]]  # fmt: skip
            return Pruned(name, rule, rms=rms, slots=slots, cut=cut, width=d)
        keep = BUDGET // FLOAT_BITS if kind == "24" else int(0.4 * d)
        return Pruned(name, rule, keep, cut=cut, width=d)

    return {n: build(n) for n in names}


def make(name, model, *, cases=None, ctx=CTX, cut=None, cache=None, slots=None):
    """Rebuild one baseline by name, e.g. the selected one in another experiment."""
    return make_all(
        model, (name,), cases=cases, ctx=ctx, cut=cut, cache=cache, slots=slots
    )[name]  # fmt: skip


def quant_baseline(target_bits, cut=CUT, width=128):
    """KIVI width with the most stored bits (codes and metadata) within 1.17 * target_bits.

    At cut 15872 KIVI stores about 384/512/640 bits at 2/3/4-bit codes. Targets 256 and 384 both
    give 2-bit; at 256 even that is over budget (1.5x), and it is returned as the smallest.
    """
    options = [Kivi(b, cut, width) for b in (2, 3, 4)]
    fitting = [m for m in options if m.bits <= 1.17 * target_bits]
    return max(fitting, key=lambda m: m.bits) if fitting else options[0]


def select_external(accuracy, bits, limit=448):
    """Highest accuracy among EXTERNAL methods within `limit` bits; ties to fewer bits."""
    eligible = [n for n in EXTERNAL if n in accuracy and bits[n] <= limit]
    return min(eligible, key=lambda n: (-accuracy[n], bits[n], n))


def load_selected(root):
    return json.loads((Path(root) / "baselines" / "main" / "selected.json").read_text())["name"]
