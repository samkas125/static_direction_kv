import math

import pytest
import torch as t
from torch.nn import functional as F

from static_direction_kv.engine import KeyMethod
from static_direction_kv.generate import footprint, generate
from static_direction_kv.qwen import Qwen

t.set_num_threads(1)

CUT, NEW = 40, 8


class Letters:
    """One character per token id."""

    def decode(self, ids):
        return "".join(chr(ord("0") + i) for i in ids)


def tiny(dtype):
    """Random two-layer Qwen3: 4 heads, 2 KV heads, width 128."""
    model = Qwen.__new__(Qwen)
    model.device, model.dtype, model.eps, model.theta = "cpu", dtype, 1e-6, 1e6
    model.conf = {"model_type": "qwen3"}
    model.layers, model.width, model.groups, model.heads = 2, 128, 2, 4
    model.tokenizer = Letters()
    g = t.Generator().manual_seed(3)

    def weight(a, b):
        return (t.randn(a, b, generator=g) * 3 / math.sqrt(b)).to(dtype)

    model.embed, model.head = weight(64, 64), weight(64, 64)
    model.w = {"norm.weight": t.ones(64)}
    for layer in range(model.layers):
        p = f"layers.{layer}."
        for name, size in (("input_layernorm", 64), ("post_attention_layernorm", 64)):
            model.w[p + name + ".weight"] = t.ones(size)
        for name in ("q_norm", "k_norm"):
            model.w[p + f"self_attn.{name}.weight"] = t.ones(128)
        for name, a, b in [
            ("self_attn.q_proj", 512, 64),
            ("self_attn.k_proj", 256, 64),
            ("self_attn.v_proj", 256, 64),
            ("self_attn.o_proj", 64, 512),
            ("mlp.gate_proj", 128, 64),
            ("mlp.up_proj", 128, 64),
            ("mlp.down_proj", 64, 128),
        ]:
            model.w[p + name + ".weight"] = weight(a, b)
    return model


class Scaled(KeyMethod):
    def __init__(self, name, factor, needs_queries=False):
        self.name, self.factor, self.needs_queries = name, factor, needs_queries
        self.query_tokens = 5

    def keys(self, layer, pk, cut, q=None):
        if self.needs_queries:
            assert q.shape == (2, 2, 5, 128)
        out = pk.clone()
        out[:, 8:cut] *= self.factor
        return out


def prompt(seed=1):
    return t.randint(0, 64, (64,), generator=t.Generator().manual_seed(seed))


def naive_gaps(model, ids, tokens):
    """Full recompute at every step: how far each generated token lies below the top logit."""
    seq, gaps = ids.tolist(), []
    for token in tokens:
        x = model.prefill(t.tensor(seq)[None])[1][0, -1]
        logits = F.linear(model.norm(x, "norm.weight").to(model.dtype), model.head).float()
        gaps.append(float(logits.max() - logits[token]))
        seq.append(token)
    return gaps


@pytest.mark.parametrize("dtype", [t.float32, t.bfloat16])
def test_greedy_and_methods(dtype):
    model, ids = tiny(dtype), prompt()
    methods = {"same": Scaled("same", 1.0), "zero": Scaled("zero", 0.0, True)}
    methods["half"] = Scaled("half", -2.0)
    out = generate(model, ids, methods, CUT, NEW)
    assert list(out) == ["dense", "same", "zero", "half"]
    # BF16 causal and incremental attention round differently, which can flip a one-ulp tie.
    assert len(out["dense"]["ids"]) == NEW
    assert max(naive_gaps(model, ids, out["dense"]["ids"])) <= (0 if dtype == t.float32 else 0.05)
    assert out["same"] == out["dense"]
    assert out["dense"]["text"] == model.tokenizer.decode(out["dense"]["ids"])
    for name in ("zero", "half"):
        assert out[name] == generate(model, ids, {name: methods[name]}, CUT, NEW)[name]
    assert len({tuple(v["ids"]) for v in out.values()}) > 1


def test_compressed_matches_teacher_forced_decode():
    model, ids = tiny(t.float32), prompt()
    method = Scaled("zero", 0.0)
    got = generate(model, ids, [method], CUT, NEW)["zero"]["ids"]
    prefix = model.prefill(ids[None, :-1])[0]
    keys = [method.keys(i, k, CUT) for i, (k, _) in enumerate(prefix)]
    x = t.tensor([[int(ids[-1]), *got[:-1]]])
    assert model.decode(x, prefix, keys)[0].argmax(-1).tolist() == got


def test_stops():
    model, ids = tiny(t.float32), prompt()
    methods = [Scaled("zero", 0.0)]
    full = generate(model, ids, methods, CUT, NEW)
    a, b = full["dense"]["ids"], full["zero"]["ids"]
    stop = a[2]
    got = generate(model, ids, methods, CUT, NEW, stop_ids=[stop])
    for name, seq in (("dense", a), ("zero", b)):
        end = seq.index(stop) if stop in seq else len(seq)
        assert got[name]["ids"] == seq[:end]
    word = model.tokenizer.decode(a[3:5])
    got = generate(model, ids, methods, CUT, NEW, stop_strings=[word])
    for name, seq in (("dense", a), ("zero", b)):
        text = model.tokenizer.decode(seq).split(word)[0]
        assert got[name] == {"ids": seq[: len(text)], "text": text}


def test_dense_only_and_errors():
    model, ids = tiny(t.float32), prompt()
    assert list(generate(model, ids, {}, 0, 2)) == ["dense"]
    with pytest.raises(ValueError):
        generate(model, ids, [Scaled("x", 1.0)], 64, 2)


def test_footprint():
    class Shape:
        layers, groups, heads, width, dtype = 36, 8, 32, 128, t.bfloat16

    assert footprint(Shape, 32768 - 1, 1, 6) == 36 * 8 * 128 * 2 * (32768 * 7 + 6)
