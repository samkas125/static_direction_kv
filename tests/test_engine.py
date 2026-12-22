import math
import re
import tarfile
from types import SimpleNamespace

import numpy as np
import pytest
import torch as t

from experiments.ablations.run import score
from experiments.precision.run import assignments
from static_direction_kv import engine
from static_direction_kv.calibration import calibrate
from static_direction_kv.codec import schedule
from static_direction_kv.panels import catalog
from static_direction_kv.qwen import Qwen
from static_direction_kv.schedules import intervals
from static_direction_kv.variants import collect_stats, make_layer

t.set_num_threads(1)
NAMES = ("parent", "a0", "diag", "top")


def tiny_qwen():
    model = Qwen.__new__(Qwen)
    model.device, model.dtype = t.device("cpu"), t.bfloat16
    model.eps, model.theta, model.conf = 1e-6, 1e6, {"model_type": "qwen3"}
    model.layers, model.width, model.groups, model.heads = 1, 128, 1, 2

    def weight(a, b):
        return (t.randn(a, b) / math.sqrt(b)).bfloat16()

    model.embed, model.head = weight(64, 64), weight(64, 64)
    model.w = {"norm.weight": t.ones(64)}
    for name in ("input_layernorm", "post_attention_layernorm"):
        model.w[f"layers.0.{name}.weight"] = t.ones(64)
    for name in ("self_attn.q_norm", "self_attn.k_norm"):
        model.w[f"layers.0.{name}.weight"] = t.ones(128)
    for name, a, b in [
        ("self_attn.q_proj", 256, 64),
        ("self_attn.k_proj", 128, 64),
        ("self_attn.v_proj", 128, 64),
        ("self_attn.o_proj", 64, 256),
        ("mlp.gate_proj", 128, 64),
        ("mlp.up_proj", 128, 64),
        ("mlp.down_proj", 64, 128),
    ]:
        model.w[f"layers.0.{name}.weight"] = weight(a, b)
    return model


@pytest.fixture(scope="module")
def world():
    t.manual_seed(7)
    model = tiny_qwen()
    fit_ids = t.randint(0, 64, (2, 256))
    cases = [
        (t.randint(0, 64, (256,)), t.randint(0, 64, (32, 5) if i < 4 else (1, 96)))
        for i in range(10)
    ]
    return model, fit_ids, cases


def test_maps_equal_ablation_maps(world, monkeypatch, tmp_path):
    model, fit_ids, cases = world
    monkeypatch.setattr(engine, "calibration_inputs", lambda *a: cases[:6])
    monkeypatch.setattr(engine, "cut_for", lambda ctx: 192)
    kwargs = dict(draw=1, fit_ids=fit_ids, cache=tmp_path)
    methods = engine.standard_methods(model, **kwargs)
    stats, _ = calibrate(model, fit_ids, ["mra"])
    records, rms = collect_stats(model, stats, cases, 1, 192)
    w, params = stats["mra"][0]
    bits = engine.slot_plan(model, w, [params])[0]
    banks, _ = make_layer(w, params, bits, records["mra"][0], 0, 1, 1, "mra", model.theta)
    for name in NAMES:
        ours, theirs = methods[name].bank[0], banks[name]
        for field in ("w", "mu", "enc", "dec", "scale", "alloc"):
            assert t.equal(getattr(ours, field), getattr(theirs, field)), (name, field)
        assert methods[name].bits == 384

    # A second call reads fits and moments from the cache without a dense pass.
    with monkeypatch.context() as m:
        m.setattr(Qwen, "prefill", None)
        again = engine.standard_methods(model, **kwargs)
    assert t.equal(again["a0"].bank[0].enc, methods["a0"].bank[0].enc)

    case = (cases[0][0], cases[0][1], t.arange(32), None)
    ref, _ = score(model, case, {n: [banks[n]] for n in NAMES}, rms, False, 192)
    got = engine.evaluate(model, case, methods, 192)
    assert got["gold"] == ref["gold"] and list(got["results"]) == ["dense", *NAMES]
    for name, row in got["results"].items():
        assert row == ref["results"][name]


class Recorder(engine.KeyMethod):
    name, bits, needs_queries, query_tokens = "spy", 0.0, True, 16

    def keys(self, layer, pk, cut, q=None):
        self.seen = q
        return pk


def test_queries_reach_methods_that_need_them(world):
    model, _, cases = world
    spy = Recorder()
    case = (cases[0][0], cases[0][1], t.arange(32), None)
    out = engine.evaluate(model, case, {"spy": spy}, 192)
    assert spy.seen.shape == (1, 2, 16, 128) and "layer" not in vars(model)
    assert np.allclose(out["results"]["spy"]["kl"], 0, atol=1e-5)
    direct = []
    model.prefill(case[0][None], record=lambda i, q, k: direct.append(q))
    assert t.equal(spy.seen, direct[0][0, :, :, -16:])


def test_precision_assignments():
    g = t.Generator().manual_seed(3)
    matrices = []
    for _ in range(3):
        a = t.randn(2, 128, 128, generator=g) * t.linspace(1, 3, 128)[t.randperm(128, generator=g)]
        matrices.append(a.mT @ a)
    moments = [(matrices[0], matrices[1], matrices[2])]
    slots = [[[5] * 16 + [6] * 16 + [4] * 48] * 2]
    axes = engine.select(moments, slots)
    energy = [matrices[0].diagonal(dim1=-2, dim2=-1)]
    maps, stats = assignments(axes, slots, energy)
    assert len(maps) == 9 and t.equal(maps["top__ranked"][0], axes["top"][0])
    assert t.equal(maps["parent__preserved"][0], axes["parent"][0])
    for name in NAMES:
        a, b = maps[f"{name}__preserved"][0], maps[f"{name}__ranked"][0]
        assert t.equal(a.sort(1).values, axes[name][0].sort(1).values)
        assert t.equal(b.sort(1).values, axes[name][0].sort(1).values)
        kept = a < 80
        assert t.equal(a[kept], t.arange(80).expand(2, 80)[kept])
    assert stats["slots_total"] == 160 and 0 <= stats["slots_differ"] <= 2 * stats["incoming"]


class Words:
    """Splits like Qwen on the catalog text: one token per word and digit."""

    def __init__(self):
        self.vocab = {}

    def encode(self, s, add_special_tokens=True):
        parts = re.findall(r"\.\n| ?[A-Za-z]+|\d|\s|[^\sA-Za-z\d]", s)
        return SimpleNamespace(ids=[self.vocab.setdefault(p, len(self.vocab)) for p in parts])


def test_catalog_at_matches_panels():
    tok = Words()
    for form in ("fixed", "jitter", "wording", "both"):
        for a, b in zip(engine.catalog_at(tok, 490001, form, 16384), catalog(tok, 490001, form)):
            assert t.equal(a, b)
    p, x, y, pos = engine.catalog_at(tok, 490001, "both", 2048)
    assert 2048 - 13 < len(p) + x.shape[1] <= 2048 and x.shape[0] == 32 and pos.max() < len(p)
    assert engine.cut_for(16384) == 15872 and engine.cut_for(32768) == 32256


def test_schedules():
    mra = intervals("mra", 1e6)
    assert t.equal(intervals("global", 1e6), schedule("global", horizon=16384))
    assert (intervals("uniform2048", 1e6) == 2048).all()
    shuffled = intervals("shuffled", 1e6)
    assert not t.equal(shuffled, mra) and t.equal(shuffled.sort().values, mra.sort().values)
    wide = intervals("mra", 1e6, horizon=32768)
    assert t.equal(wide, t.where(mra == 16384, 32768, mra))


def test_run_resumes(tmp_path):
    calls = []

    def fn(case):
        calls.append(case)
        return {"domain": "d", "value": case}

    items = [("d", "a", 1), ("d", "b", 2)]
    for _ in range(2):
        run = engine.Run(tmp_path, "smoke_frames", "main", {"seed": 1})
        run.units(items, fn)
        run.complete()
    assert calls == [1, 2] and len(list(run.raw.glob("*.json"))) == 2
    assert "frames/run.py" in (run.path / "config.json").read_text()
    with pytest.raises(ValueError):
        engine.Run(tmp_path, "smoke_frames", "main", {"seed": 2})


def test_regenerated_calibration_inputs(monkeypatch, tmp_path):
    (tmp_path / "code.py").write_text("x = 1\n" * 1000)
    with tarfile.open(tmp_path / "py.tar.gz", "w:gz") as arc:
        for name in ("inspect.py", "argparse.py"):
            arc.add(tmp_path / "code.py", "cpython-3.13.0/Lib/" + name)
    monkeypatch.setattr(engine, "CPYTHON", tmp_path / "py.tar.gz")
    monkeypatch.setattr(engine, "wiki_text", lambda split: "word " * 8000)
    model = SimpleNamespace(tokenizer=Words())
    cases = engine.calibration_inputs(model, ctx=2048)
    assert len(cases) == 6
    for p, x in cases[:4]:
        assert x.shape[0] == 32 and engine.cut_for(2048) <= len(p) <= 2048
    for p, x in cases[4:]:
        assert len(p) == 2048 - 96 and x.shape == (1, 96)
    with pytest.raises(ValueError):
        engine.calibration_inputs(model, draw=1, ctx=2048)
    assert engine.default_fit_ids(model, offset=100).shape == (2, 1024)
