"""Shared engine of the follow-up experiments: key methods, resumable runs, scoring, map building.

Map building follows experiments/ablations/run.py build(): at frame=mra, ctx=16384, bits=384 and
draw=d the parent/a0/diag/top maps are those of that script. Only the six original calibration
units enter those selectors (variants.pool with natural=False), so only they are run.

Assumptions beyond the archived protocol:
- Other contexts, or a tokenizer that does not reproduce the archived token hashes, regenerate the
  calibration catalogs with catalog_at and the prose/code spans at that context (draw 0 only,
  except at 16384 where later draws also use natural units).
- Catalog pieces are tokenized without special tokens (a no-op for Qwen).
- Slot plans for models other than Qwen3-4B default to DEFAULT_PLAN (80 directions/384 bits per
  layer) with per-head bits from Codec.build; pass `plan` to override.
- The 512-bit plan (16 more directions and 128 more bits per layer) is our own extrapolation.
"""

import argparse
import hashlib
import json
import random
import tarfile
import time
from collections.abc import Mapping
from pathlib import Path

import torch as t
from safetensors.torch import load_file, save_file

from static_direction_kv.calibration import selected_codec
from static_direction_kv.codec import Codec, fit
from static_direction_kv.corpora import COLORS, wiki_text
from static_direction_kv.evaluation import metrics, reconstruct
from static_direction_kv.panels import ARCH, natural_stream, prepare
from static_direction_kv.paths import CPYTHON, QWEN, RESOURCES
from static_direction_kv.runs import atomic, freeze, hash_file, source_hashes
from static_direction_kv.schedules import intervals
from static_direction_kv.variants import collect_stats, selectors

REPO = Path(__file__).resolve().parents[2]
QUERY_TOKENS = 512
DEFAULT_PLAN = {256: (64, 256), 384: (80, 384), 512: (96, 512)}
SMOKE_SEED = 490000


class KeyMethod:
    """Dense key cache -> compressed-then-decoded cache of the same shape."""

    name: str
    bits: float  # stored bits per old key per KV head, including per-key metadata
    needs_queries: bool = False  # keys() then receives q [groups, heads/groups, m, width]

    def keys(self, layer: int, pk, cut: int, q=None):
        raise NotImplementedError


class CodecMethod(KeyMethod):
    """One Codec per layer."""

    def __init__(self, name, bank):
        self.name, self.bank = name, bank
        self.bits = sum(float(c.alloc.sum(-1).float().mean()) for c in bank) / len(bank)

    def keys(self, layer, pk, cut, q=None):
        return reconstruct(pk, self.bank[layer], cut, "projected")


class Run:
    """root/experiment/condition/{config.json, units/, complete.json, launch_*.json}."""

    def __init__(self, root, experiment, condition, config, study=None):
        self.path = Path(root) / experiment / condition
        self.raw = self.path / "units"
        self.raw.mkdir(parents=True, exist_ok=True)
        study = Path(study or REPO / "experiments" / experiment.removeprefix("smoke_"))
        cfg = json.loads(json.dumps(config, default=str))
        cfg.update(
            experiment=experiment,
            condition=condition,
            source_hashes=source_hashes(study if study.is_dir() else _Empty(study.name)),
            torch=str(t.__version__),
            cuda=str(t.version.cuda),
            gpu=t.cuda.get_device_name() if t.cuda.is_available() else None,
        )
        freeze(self.path / "config.json", cfg)
        self.begin = time.monotonic()
        self.count = self.new = 0

    def units(self, items, fn):
        """items yields (domain, unit_id, case). fn(case) returns the row; id fields are added."""
        total = len(items) if hasattr(items, "__len__") else "?"
        for j, (domain, unit, case) in enumerate(items):
            self.count = j + 1
            path = self.raw / f"{j:06}.json"
            if path.exists():
                old = json.loads(path.read_text())
                if (old["domain"], old["unit"]) != (domain, unit):
                    raise ValueError(f"{path} holds another unit. Use a fresh output path.")
                continue
            start = time.monotonic()
            row = fn(case)
            row = {**row, "domain": domain, "unit": unit, "seconds": time.monotonic() - start}
            atomic(path, json.dumps(row, allow_nan=False))
            self.new += 1
            print(
                f"{self.path.name} {j + 1}/{total} {domain} {unit} {row['seconds']:.1f}s",
                flush=True,
            )

    def complete(self):
        record = dict(
            count=self.count,
            new_units=self.new,
            this_launch_s=time.monotonic() - self.begin,
            peak_bytes=t.cuda.max_memory_allocated() if t.cuda.is_available() else 0,
        )
        atomic(self.path / f"launch_{time.time_ns()}.json", json.dumps(record))
        atomic(self.path / "complete.json", json.dumps(record))
        print("Completed", self.path, flush=True)


class _Empty:
    """Stands in for a study folder that does not exist: only the package is hashed."""

    def __init__(self, name):
        self.name = name

    def iterdir(self):
        return iter(())


class _Compressed(Mapping):
    """Keys are built on access, so only the method in use is held in memory."""

    def __init__(self, prefix, methods, cut, queries):
        self.prefix, self.methods, self.cut, self.queries = prefix, methods, cut, queries

    def __getitem__(self, name):
        method = self.methods[name]
        out = []
        for layer, (k, _) in enumerate(self.prefix):
            if not method.needs_queries:
                out.append(method.keys(layer, k, self.cut))
                continue
            if self.queries is None:
                raise ValueError(f"{name} needs prompt queries")
            m = getattr(method, "query_tokens", QUERY_TOKENS)
            out.append(method.keys(layer, k, self.cut, q=self.queries[layer][:, :, -m:]))
        return out

    def __iter__(self):
        return iter(self.methods)

    def __len__(self):
        return len(self.methods)


def _named(methods):
    return dict(methods) if isinstance(methods, Mapping) else {m.name: m for m in methods}


def compress(model, prefix, methods, cut, queries=None):
    """Lazy {name: [keys per layer]}. queries: per layer [groups, heads/groups, m, width]."""
    return _Compressed(prefix, _named(methods), cut, queries)


def prefill_with_queries(model, ids, count):
    """One dense prefill of ids [1, s] that also keeps the last `count` post-RoPE queries."""
    queries = [None] * model.layers
    saved = vars(model).get("layer")
    inner = model.layer

    def layer(index, x, positions, attend):
        def spy(i, q, k, v):
            take = q[0, :, -count:]
            shape = (model.groups, model.heads // model.groups, *take.shape[1:])
            queries[i] = take.reshape(shape).clone()
            return attend(i, q, k, v)

        return inner(index, x, positions, spy)

    model.layer = layer
    try:
        prefix = model.prefill(ids)[0]
    finally:
        if saved is None:
            del model.layer
        else:
            model.layer = saved
    return prefix, queries


def evaluate(model, case, methods, cut):
    """case = (p, x, y, pos). Same row as the ablation score(); "dense" is always included."""
    p, x, y, pos = case
    x, y = x.to(model.device), y.to(model.device)
    methods = _named(methods)
    methods.pop("dense", None)
    need = [getattr(m, "query_tokens", QUERY_TOKENS) for m in methods.values() if m.needs_queries]
    ids = p[None].to(model.device)
    prefix, queries = (
        prefill_with_queries(model, ids, max(need)) if need else (model.prefill(ids)[0], None)
    )
    dense, _ = model.decode(x, prefix, None)
    out = {"dense": metrics(dense, y, dense)}
    compressed = compress(model, prefix, methods, cut, queries)
    for name in methods:
        keys = compressed[name]
        z, _ = model.decode(x, prefix, keys)
        out[name] = metrics(z, y, dense)
        del keys, z
    return dict(gold=y.tolist(), position=None if pos is None else pos.tolist(), results=out)


def cut_for(ctx):
    return 64 * ((ctx - 512) // 64)


def _encoder(tok):
    return lambda s: tok.encode(s, add_special_tokens=False).ids


_HEADER = "Read this catalog of numbered records and their colors. Each record has one color.\n"
_TEMPLATES = (
    "\nLooking back at the catalog, the color for record {} is",
    "\nAccording to the list, record {} has the color",
)


def _record_count(enc, ctx):
    """1256 at 16384 when it fits there, else the largest count that fits both question forms."""
    header = len(enc(_HEADER))
    record = max(len(enc(f"The color for record 54321 is {c}.\n")) for c in COLORS)
    question = max(len(enc(q.format(54321))) for q in _TEMPLATES)
    room = ctx - header - question
    if ctx == 16384 and 0 <= room - 1256 * record < 64:
        return 1256
    return room // record


def catalog_at(tok, seed, form, ctx, count=None):
    """panels.catalog at any context: (prefix, questions [32, s], gold, target positions)."""
    if form not in ("fixed", "jitter", "wording", "both"):
        raise ValueError(form)
    enc = _encoder(tok)
    colors = [enc(" " + c) for c in COLORS]
    assert all(len(c) == 1 for c in colors)
    n = _record_count(enc, ctx) if count is None else count
    while True:
        rng = random.Random(seed)
        keys = rng.sample(range(10000, 100000), n)
        vals = [rng.randrange(16) for _ in range(n)]
        labs = list(range(16)) * 2
        rng.shuffle(labs)
        jr = random.Random(seed + 7170101)
        if form in ("jitter", "both"):
            targets = [jr.randrange(i * n // 32, (i + 1) * n // 32) for i in range(32)]
        else:
            targets = [int((i + 0.5) * n / 32) for i in range(32)]
        for i, v in zip(targets, labs):
            vals[i] = v
        prefix = enc(_HEADER)
        loc = []
        for i, k in enumerate(keys):
            loc.append(len(prefix))
            prefix += enc(f"The color for record {k} is {COLORS[vals[i]]}.\n")
        template = _TEMPLATES[form in ("wording", "both")]
        qs = [enc(template.format(keys[i])) for i in targets]
        assert len(set(map(len, qs))) == 1
        room = ctx - len(prefix) - len(qs[0])
        if room >= 0 or count is not None or n <= 32:
            break
        n -= 1
    if not 0 <= room < 64:
        raise ValueError(f"{n} records leave padding {room} at context {ctx}")
    prefix += enc("\n")[:1] * room
    return (
        t.tensor(prefix),
        t.tensor(qs),
        t.tensor([colors[v][0] for v in labs]),
        t.tensor([loc[i] for i in targets]),
    )


def _digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def _model_key(model):
    theta = model.theta.tolist() if t.is_tensor(model.theta) else model.theta
    return [str(getattr(model, "path", type(model).__name__)), str(getattr(model, "dtype", "")),
            theta, getattr(model, "layers", None)]  # fmt: skip


def _save(path, tensors):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    save_file({k: v.detach().cpu().contiguous() for k, v in tensors.items()}, str(tmp))
    tmp.replace(path)


def _load(path, width, device):
    saved = load_file(str(path), device="cpu")
    layers = len(saved) // width
    return [tuple(saved[f"{i}.{j}"].to(device) for j in range(width)) for i in range(layers)]


def default_fit_ids(model, offset=0):
    """Two 1024-token WikiText validation windows; offset 0 is the archived fit data."""
    ids = model.tokenizer.encode(wiki_text("validation")).ids
    if len(ids) < offset + 2048:
        raise ValueError(f"Validation split has {len(ids)} tokens, need {offset + 2048}")
    return t.tensor(ids[offset : offset + 2048]).reshape(2, 1024)


def fit_basis(model, fit_ids, maps, horizon=16384, cache=None):
    """maps {frame: intervals [64]} -> {frame: [(mu, enc, dec, scale) per layer]}."""
    out, todo = {}, {}
    for name, w in maps.items():
        key = _digest([_model_key(model), fit_ids.tolist(), name, w.tolist(), horizon])
        path = None if cache is None else Path(cache) / f"fit_{name}_{key[:20]}.safetensors"
        if path is not None and path.is_file():
            out[name] = _load(path, 4, model.device)
        else:
            out[name] = []
            todo[name] = (w.to(model.device), path)
    if not todo:
        return out

    def capture(layer, queries, keys):
        q, k = queries.half().float(), keys.half().float()
        for name, (w, _) in todo.items():
            params = fit(q, k, w, horizon=horizon, base=model.theta)
            out[name].append(tuple(v.contiguous() for v in params))

    model.prefill(fit_ids.to(model.device), record=capture)
    for name, (_, path) in todo.items():
        if path is not None:
            _save(path, {f"{i}.{j}": v for i, p in enumerate(out[name]) for j, v in enumerate(p)})
    return out


def _archived_tokenizer(model, validation):
    blob = json.dumps(validation[:2048], separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest() == ARCH["cal"]["fit_hash"]


def calibration_inputs(model, draw=0, ctx=16384):
    """The six calibration (prefix, question) pairs: four lookup, one prose, one code."""
    tok = model.tokenizer
    val = tok.encode(wiki_text("validation")).ids
    if ctx == 16384 and _archived_tokenizer(model, val):
        return prepare(model, draw, "pilot", 0, False)[1][:6]
    if draw and ctx != 16384:
        raise ValueError("Later calibration draws are defined at 16384 only")
    seeds = ARCH["cal"]["lookup"] if not draw else range(350000 + draw * 10, 350004 + draw * 10)
    cases = [catalog_at(tok, s, "fixed", ctx)[:2] for s in seeds]

    def inputs(z):
        assert len(z) >= ctx
        return t.tensor(z[: ctx - 96]), t.tensor([z[ctx - 96 : ctx]])

    if not draw:
        with tarfile.open(CPYTHON, "r:gz") as arc:
            code = "\n\n".join(
                arc.extractfile("cpython-3.13.0/Lib/" + n).read().decode("utf-8")
                for n in ("inspect.py", "argparse.py")
            )
        return cases + [inputs(val[4096 : 4096 + ctx]), inputs(tok.encode(code).ids)]
    for domain in ("prose", "code"):
        pool = natural_stream(tok, domain)
        units = [next(pool) for _ in range(2 + (draw - 1) * 3 + 3)]
        pool.close()
        cases.append(inputs(units[-1][1].tolist()))
    return cases


def collect_moments(model, fitted, cases, draw, cut, cache=None):
    """fitted {frame: (w, params per layer)} -> {frame: [(pooled, prose, code) per layer]}.

    cases are the six calibration pairs; one dense pass each, shared by all frames.
    """
    calib = _digest([[p.tolist(), x.tolist()] for p, x in cases])
    out, todo, paths = {}, {}, {}
    for name, (w, params) in fitted.items():
        sample = [float(v.double().sum()) for p in params for v in p]
        key = _digest([_model_key(model), calib, name, w.tolist(), sample, cut, draw])
        path = None if cache is None else Path(cache) / f"moments_{name}_{key[:20]}.safetensors"
        paths[name] = path
        if path is not None and path.is_file():
            out[name] = _load(path, 3, model.device)
        else:
            todo[name] = [(w.to(model.device), p) for p in params]
    if not todo:
        return out
    # collect_stats expects a key called "mra" to size its channel statistics.
    alias = {("mra" if i == 0 else f"frame{i}"): name for i, name in enumerate(todo)}
    records, _ = collect_stats(model, {a: todo[n] for a, n in alias.items()}, cases, draw, cut)
    for a, name in alias.items():
        out[name] = []
        for units in records[a]:
            scores = [u[0] for u in units[:6]]
            pooled = scores[0].clone()
            for z in scores[1:]:
                pooled.add_(z)
            out[name].append((pooled, scores[4].contiguous(), scores[5].contiguous()))
        if paths[name] is not None:
            tensors = {f"{i}.{j}": v for i, m in enumerate(out[name]) for j, v in enumerate(m)}
            _save(paths[name], tensors)
    return out


def layer_plan(bits, layers):
    """(rank, rate) per layer for Qwen3-4B (36 layers)."""
    archived = [(len(s[0]), sum(s[0])) for s in ARCH["slots"]]
    if bits == 384:
        return archived
    if bits == 512:
        return [(r + 16, rate + 128) for r, rate in archived]
    if bits == 256:
        alloc = json.loads((RESOURCES / "allocation.json").read_text())
        plan = alloc["16384"]["multirate-256-adaptive"]["plan"]
        assert len(plan) == layers
        return [tuple(p) for p in plan]
    raise ValueError(f"No plan for {bits} bits")


def slot_plan(model, w, params, bits=384, plan=None):
    """Bits per slot, [layer][group][rank]. 384 on Qwen3-4B is the archived table."""
    conf = getattr(model, "conf", {})
    reference = (model.layers, model.groups, conf.get("hidden_size")) == (36, 8, 2560)
    if plan is None:
        if reference and bits == 384:
            return ARCH["slots"]
        plan = layer_plan(bits, model.layers) if reference else [DEFAULT_PLAN[bits]] * len(params)
    return [
        Codec.build(w, p, rank, rate, model.theta).alloc.tolist()
        for p, (rank, rate) in zip(params, plan, strict=True)
    ]


def select(moments, slots, names=("parent", "a0", "diag", "top")):
    """{name: [direction per slot, LongTensor [groups, rank], per layer]} (variants.selectors)."""
    out = {name: [] for name in names}
    for matrices, bits in zip(moments, slots, strict=True):
        bits = t.as_tensor(bits, device=matrices[0].device, dtype=t.long)
        g, r = bits.shape
        found = selectors(matrices, bits) if set(names) - {"parent"} else {}
        found["parent"] = t.arange(r).expand(g, r)
        for name in names:
            out[name].append(found[name].cpu().clone())
    return out


def build_bank(params, w, slots, axes=None, *, theta):
    """One Codec per layer keeping directions `axes` (default: the leading ones) in `slots`."""
    bank = []
    for layer, ((mu, e, dec, scale), bits) in enumerate(zip(params, slots, strict=True)):
        bits = t.as_tensor(bits, device=e.device, dtype=t.long)
        g, r = bits.shape
        base = Codec(
            w.to(e.device), mu, e[:, :, :r], dec[:, :r], scale[:, :, :r], bits, theta
        )  # fmt: skip
        ids = t.arange(r).expand(g, r) if axes is None else axes[layer]
        bank.append(selected_codec(base, (mu, e, dec, scale), ids))
    return bank


def prepare_basis(
    model, *, draw=0, frames=("mra",), ctx=16384, fit_ids=None, cache=None, cases=None
):
    """{frame: (w, params per layer, moments per layer)}; fit horizon = ctx."""
    fit_ids = default_fit_ids(model) if fit_ids is None else fit_ids
    horizon = max(ctx, 16384)
    maps = {f: intervals(f, model.theta, horizon=horizon).to(model.device) for f in frames}
    params = fit_basis(model, fit_ids, maps, horizon=ctx, cache=cache)
    cases = calibration_inputs(model, draw, ctx) if cases is None else cases
    fitted = {f: (maps[f], params[f]) for f in frames}
    moments = collect_moments(model, fitted, cases, draw, cut_for(ctx), cache=cache)
    return {f: (maps[f], params[f], moments[f]) for f in frames}


def maps_from_basis(model, basis, names=("parent", "a0", "diag", "top"), bits=384, plan=None):
    """(CodecMethods, axes) from one prepare_basis() entry (w, params, moments)."""
    w, params, moments = basis
    slots = slot_plan(model, w, params, bits, plan)
    axes = select(moments, slots, names)
    methods = {
        n: CodecMethod(n, build_bank(params, w, slots, axes[n], theta=model.theta)) for n in names
    }
    return methods, axes


def standard_methods(
    model,
    *,
    draw=0,
    names=("parent", "a0", "diag", "top"),
    frame="mra",
    ctx=16384,
    bits=384,
    fit_ids=None,
    cache=None,
    plan=None,
):
    """Fit, calibrate and build the selected maps as {name: CodecMethod}."""
    basis = prepare_basis(model, draw=draw, frames=(frame,), ctx=ctx, fit_ids=fit_ids, cache=cache)[
        frame
    ]
    return maps_from_basis(model, basis, names, bits, plan)[0]


def script_parser(description):
    """Options common to the experiment scripts."""
    a = argparse.ArgumentParser(description=description)
    a.add_argument("--root", type=Path, default=Path("runs"))
    a.add_argument("--limit", type=int, help="Smoke test: first N units into smoke_<experiment>")
    a.add_argument("--model", type=Path, default=QWEN)
    a.add_argument("--device", default="cuda")
    return a


def script_setup(o):
    """Seeds, backend flags and the model."""
    from static_direction_kv.qwen import Qwen

    if not __debug__:
        raise RuntimeError("Run without python -O")
    if o.device != "cpu" and not t.cuda.is_available():
        raise RuntimeError("Use the CUDA host for model evaluation, or pass --device cpu")
    if Path.cwd() != REPO:
        raise RuntimeError("Run from the repository root")
    t.manual_seed(4201)
    t.set_num_threads(4)
    t.backends.cuda.matmul.allow_tf32 = False
    return Qwen(o.model, "bf16", o.device)


def script_config(o, **extra):
    files = {
        p.name: hash_file(p)
        for p in sorted(o.model.glob("*"))
        if p.is_file() and p.suffix in (".safetensors", ".json")
    }
    return dict(model=str(o.model), device=o.device, limit=o.limit, input_files=files, **extra)


def experiment_name(o, name):
    return name if o.limit is None else "smoke_" + name


def catalog_units(tok, o, start, count, ctx=16384, form="both"):
    """(domain, seed, case) list; smoke runs use their own seeds and keep the first --limit."""
    start = start if o.limit is None else SMOKE_SEED
    count = count if o.limit is None else min(count, o.limit)
    return [(form, str(s), catalog_at(tok, s, form, ctx)) for s in range(start, start + count)]
