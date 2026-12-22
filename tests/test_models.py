import json
import math
import subprocess
import sys
import tarfile
import types
from pathlib import Path

import pytest
import torch as t
from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, processors

from static_direction_kv import codec, engine, hf_check, second_model
from static_direction_kv.corpora import COLORS
from static_direction_kv.qwen import Qwen, check_config, rope
from static_direction_kv.schedules import intervals

transformers = pytest.importorskip("transformers")
t.set_num_threads(1)
ROOT = Path(__file__).resolve().parents[1]
LLAMA3 = dict(
    rope_type="llama3",
    factor=8.0,
    low_freq_factor=1.0,
    high_freq_factor=4.0,
    original_max_position_embeddings=64,
    rope_theta=500000.0,
)
PROSE = "the cat sat on a mat and a dog ran by the old red barn . " * 200


def make_tokenizer(marked):
    """Word-level stand-ins: SentencePiece-like (marked) or Llama-like (digits in threes)."""
    words = r"▁?[A-Za-z]+|▁|[0-9]|[^▁A-Za-z0-9]" if marked else r" ?[A-Za-z]+|[0-9]{1,3}|[^ ]| "
    split = pre_tokenizers.Split(Regex(words), behavior="removed", invert=True)
    norm = normalizers.Sequence([normalizers.Prepend("▁"), normalizers.Replace(" ", "▁")])
    corpus = [
        "Read this catalog of numbered records and their colors. Each record has one color.\n",
        "\nLooking back at the catalog, the color for record 1 is\n",
        "\nAccording to the list, record 1 has the color\n",
        "The color for record 1 is\n",
        ".\nThe color",
        PROSE,
        "".join(f" {c}." for c in (*COLORS, *second_model.REPLACEMENTS) if c != "violet"),
        " ".join(map(str, range(10))),
    ]
    if not marked:
        corpus += [" ".join(map(str, range(1000))), " ".join(f"{i:02}" for i in range(100))]
        corpus += [" ".join(f"{i:03}" for i in range(100)), "a =( )[]:_"]
    vocab = {"<unk>": 0, "<s>": 1}
    for text in corpus:
        text = norm.normalize_str(text) if marked else text
        for piece, _ in split.pre_tokenize_str(text):
            vocab.setdefault(piece, len(vocab))
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    if marked:
        tok.normalizer = norm
        tok.decoder = decoders.Sequence(
            [decoders.Replace("▁", " "), decoders.Fuse(), decoders.Strip(" ", 1, 0)]
        )
    else:
        tok.decoder = decoders.Fuse()
    tok.pre_tokenizer = split
    tok.add_special_tokens(["<s>"])
    tok.post_processor = processors.TemplateProcessing(single="<s> $A", special_tokens=[("<s>", 1)])
    return tok


def tiny(tmp_path, kind, scaling=None, layers=2):
    t.manual_seed(3)
    args = dict(
        vocab_size=1600,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=128,
        max_position_embeddings=4096,
        tie_word_embeddings=False,
        bos_token_id=1,
        initializer_range=0.1,
        rope_parameters=scaling or dict(rope_type="default", rope_theta=10000.0),
    )
    if kind == "mistral":
        args["sliding_window"] = None
        hf = transformers.MistralForCausalLM(transformers.MistralConfig(**args))
    else:
        hf = transformers.LlamaForCausalLM(transformers.LlamaConfig(**args))
    hf.save_pretrained(tmp_path)
    make_tokenizer(kind == "mistral").save(str(tmp_path / "tokenizer.json"))
    return Qwen(tmp_path, "fp32", "cpu"), hf.eval()


@pytest.mark.parametrize("kind,scaling", [("llama", None), ("llama", LLAMA3), ("mistral", None)])
@t.inference_mode()
def test_matches_transformers(tmp_path, kind, scaling):
    model, hf = tiny(tmp_path, kind, scaling)
    ids = t.randint(2, 1600, (2, 200))
    ref = hf(ids).logits
    for row, want in zip(ids, ref):
        prefix, x = model.prefill(row[None, :150])
        first = model.norm(x, "norm.weight") @ model.head.T
        t.testing.assert_close(first[0], want[:150], atol=1e-4, rtol=1e-4)
        rest = model.decode(row[None, 150:], prefix, None)[0]
        t.testing.assert_close(rest, want[150:], atol=1e-4, rtol=1e-4)
    prompts = {"a": ids[0], "b": ids[1]}
    passed, rows = hf_check.forward_check(tmp_path, prompts, "cpu")
    assert all(r["exact"]["top1"] == 1 and r["exact"]["mean_kl"] < 1e-6 for r in rows.values())
    rows["b"]["exact"]["top1"] = 0.98
    assert not hf_check.judge(rows)
    rows["b"]["exact"] = None
    rows["b"]["ours_bf16"]["mean_kl"] = 1.6 * rows["b"]["hf_bf16"]["mean_kl"] + 1e-5
    assert not hf_check.judge(rows)


def test_rope_config(tmp_path):
    conf = transformers.LlamaConfig(head_dim=128, rope_parameters=dict(LLAMA3))
    from transformers.modeling_rope_utils import _compute_llama3_parameters

    want = _compute_llama3_parameters(conf)[0]
    old = dict(model_type="llama", rope_theta=LLAMA3["rope_theta"], rope_scaling=dict(LLAMA3))
    del old["rope_scaling"]["rope_theta"]
    for c in (old, dict(model_type="llama", rope_parameters=LLAMA3)):
        assert t.equal(rope(c, 128), want)
    assert not t.equal(want, codec.inv_freq(LLAMA3["rope_theta"], 64))
    assert rope(dict(model_type="mistral", rope_theta=1e4), 128) == 1e4
    for bad in (
        dict(model_type="gpt2"),
        dict(model_type="mistral", sliding_window=4096),
        dict(model_type="llama", attention_bias=True),
        dict(model_type="llama", hidden_act="gelu"),
    ):
        with pytest.raises(ValueError):
            check_config(bad)
    with pytest.raises(ValueError):
        rope(dict(model_type="llama", rope_theta=1e4, rope_scaling={"rope_type": "yarn"}), 128)
    check_config(dict(model_type="qwen2", sliding_window=4096, use_sliding_window=False))


def test_float_theta_is_bit_identical():
    source = subprocess.run(
        ["git", "show", "HEAD:src/static_direction_kv/codec.py"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    old = types.ModuleType("head_codec")
    sys.modules["head_codec"] = old
    exec(compile(source, "head_codec", "exec"), old.__dict__)
    t.manual_seed(0)
    for base in (1e6, 500000.0, 1e4):
        x, offsets = t.randn(2, 300, 128), (t.arange(300) * 53)[:, None]
        for v in (x, x.double()):
            assert t.equal(codec.rotate(v, offsets, base), old.rotate(v, offsets, base))
        w = codec.schedule("multirate", base=base, horizon=16384)
        assert t.equal(w, old.schedule("multirate", base=base, horizon=16384))
        q, k = t.randn(1, 2, 2, 200, 128), t.randn(1, 2, 200, 128)
        a, b = codec.fit(q, k, w, 16384, base), old.fit(q, k, w, 16384, base)
        assert all(t.equal(u, v) for u, v in zip(a, b))
        new, ref = (m.Codec.build(w, a, 80, 384, base) for m in (codec, old))
        pos = t.arange(300)
        h = new.quantize(new.encode(x, pos))
        assert t.equal(h, ref.quantize(ref.encode(x, pos)))
        for s, hh, queries in ((new, h, x), (ref, h, x)):
            assert t.equal(new.scores(queries, hh, 70), ref.scores(queries, hh, 70))


def test_tensor_base():
    inv = rope(dict(model_type="llama", rope_parameters=LLAMA3 | {"factor": 8.0}), 128)
    x, offsets = t.randn(3, 128), t.tensor([0, 5, 77])
    a = offsets[:, None] * inv
    u, v = x.chunk(2, -1)
    want = t.cat((u * a.cos() - v * a.sin(), u * a.sin() + v * a.cos()), -1)
    t.testing.assert_close(codec.rotate(x, offsets[:, None], inv), want)
    w = intervals("mra", inv)
    for wj, f in zip(w.tolist(), inv.tolist()):
        raw = 64 * 2 ** max(0, math.floor(math.log2(1 / (64 * f))))
        assert wj == (16384 if raw >= 4096 or 64 * f > 2 * math.pi else raw)
    q, k = t.randn(1, 1, 2, 200, 128), t.randn(1, 1, 200, 128)
    stats = codec.fit(q, k, w, 16384, inv)
    c = codec.Codec.build(w, stats, 80, 384, inv)
    pos = t.arange(130, 390)
    h = c.quantize(c.encode(t.randn(1, 260, 128), pos)).double()
    c = codec.Codec(w, *(v.double() for v in (c.mu, c.enc, c.dec, c.scale)), c.alloc, inv)
    qq = t.randn(1, 4, 128).double()
    direct = c.scores(qq, h, start=130)
    t.testing.assert_close(
        direct, qq @ c.reconstruct(h, pos).mT / math.sqrt(128), rtol=1e-9, atol=1e-9
    )


@pytest.mark.parametrize("marked", [False, True])
def test_catalog(marked):
    tok = make_tokenizer(marked)
    names, ids = second_model.colours(tok)
    assert len(set(ids)) == 16 and "violet" not in names and names[-1] == "cyan"
    for form in ("fixed", "both"):
        p, x, y, pos = second_model.catalog(tok, 1, 490000, form, ctx=2048)
        assert len(p) + x.shape[1] == 2048 and x.shape[0] == 32
        assert p[0] == 1 and (t.cat((p[1:], x.flatten())) != 1).all()
        assert (pos.diff() > 0).all() and set(y.tolist()) == set(ids)
        for loc, gold in zip(pos.tolist(), y.tolist()):
            line = tok.decode(p[loc : loc + 20].tolist(), skip_special_tokens=False)
            assert line.split(".\n")[0].endswith(" is " + names[ids.index(gold)])
        text = tok.decode(p[1:].tolist() + x[0].tolist(), skip_special_tokens=False)
        assert text.startswith("Read this catalog") and "  " not in text and "▁" not in text


@pytest.mark.parametrize("kind,scaling", [("llama", LLAMA3), ("mistral", None)])
@t.inference_mode()
def test_methods_end_to_end(tmp_path, monkeypatch, kind, scaling):
    model, _ = tiny(tmp_path / "m", kind, scaling, layers=1)
    code = tmp_path / "code.py"
    code.write_text("a = ( 1 ) [ 2 ] : _\n" * 400)
    with tarfile.open(tmp_path / "cpython.tar.gz", "w:gz") as arc:
        for name in ("inspect.py", "argparse.py"):
            arc.add(code, "cpython-3.13.0/Lib/" + name)
    monkeypatch.setattr(second_model, "CPYTHON", tmp_path / "cpython.tar.gz")
    monkeypatch.setattr(second_model, "wiki_text", lambda split: PROSE * 3)
    monkeypatch.setattr(second_model, "CTX", 1024)
    fit_ids, cases = second_model.calibration(model, 0, ctx=1024)
    assert fit_ids.shape == (2, 1024) and (fit_ids[:, 0] == 1).all() and len(cases) == 6
    assert [tuple(x.shape)[0] for _, x in cases] == [32] * 4 + [1] * 2
    assert all(p[0] == 1 for p, _ in cases)
    methods = second_model.second_model_methods(model, 0, tmp_path / "cache", (fit_ids, cases))
    assert set(methods) == {"parent", "a0", "diag", "top"}
    assert all(m.bits == 384 for m in methods.values())
    p, x, y, pos = second_model.catalog(model.tokenizer, 1, 490000, ctx=1024)
    row = engine.evaluate(model, (p, x, y, pos), methods, engine.cut_for(1024))
    assert set(row["results"]) == {"dense", *methods}
    assert all(math.isfinite(v) for r in row["results"].values() for v in r["kl"])
    json.dumps(row, allow_nan=False)


def test_documents(monkeypatch):
    def stream(tok, domain):
        for i in range(40):
            yield str(i), t.arange(100) + i

    monkeypatch.setattr(second_model, "natural_stream", stream)
    model = types.SimpleNamespace(conf={"bos_token_id": 1}, tokenizer=None)
    out = second_model.documents(model, "prose", count=8, scored=16, ctx=64)
    assert [u[1] for u in out] == [str(i) for i in range(26, 34)]
    p, x, y, pos = out[0][2]
    assert len(p) == 48 and x.shape == (1, 16) and pos is None and p[0] == 1
    assert t.equal(y[:-1], x[0, 1:]) and y[-1] == x[0, -1] + 1
