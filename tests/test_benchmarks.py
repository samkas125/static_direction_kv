import ast
import importlib.util
import json
import math
import re
import string
from collections import Counter
from pathlib import Path

import pytest
import torch as t
from safetensors.torch import save_file
from tokenizers import Tokenizer, models, pre_tokenizers, processors

from scripts import prepare_benchmarks as prep
from static_direction_kv import benchmarks as b
from static_direction_kv import engine, second_model
from static_direction_kv.runs import hash_file

t.set_num_threads(1)


def clone(name, part):
    roots = (Path("/home/claude/ext"), Path("~/work").expanduser())
    found = [r / name / part for r in roots if (r / name / part).exists()]
    if not found:
        pytest.skip(f"no {name} clone")
    return found[0]


def official(path, names, scope):
    """Execute only the named functions of an official script (its imports need extra packages)."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert len(body) == len(names)
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec"), scope)
    return scope


PREDS = [
    "The answer is 12345.\n",
    "  ALPHA beta\x00gamma ",
    "",
    "Paris, France",
    "an apple a day; the Apple!",
]
GOLDS = [["12345", "999"], ["alpha", "Gamma", "delta"], ["x"], ["paris"], ["The apple.", "banana"]]


def test_ruler_scoring_matches_official():
    path = clone("RULER", "scripts/eval/synthetic/constants.py")
    spec = importlib.util.spec_from_file_location("ruler_constants", path)
    constants = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(constants)
    post = official(path.parents[1] / "evaluate.py", ["postprocess_pred"], {"re": re})
    for pred, gold in zip(PREDS, GOLDS):
        clean = post["postprocess_pred"](pred, {})
        assert b.postprocess_ruler(pred) == clean
        assert b.score_ruler("vt", pred, gold) == constants.string_match_all([clean], [gold])
        assert b.score_ruler("qa_1", pred, gold) == constants.string_match_part([clean], [gold])
    assert b.score_ruler("vt", PREDS[1], GOLDS[1]) == 66.67
    assert b.score_ruler("qa_1", PREDS[1], GOLDS[1]) == 100.0


def test_longbench_scoring_matches_official():
    path = clone("LongBench", "LongBench/metrics.py")
    scope = official(
        path,
        ["normalize_answer", "f1_score", "qa_f1_score"],
        {"re": re, "string": string, "Counter": Counter, "List": list},
    )
    for pred, gold in zip(PREDS, GOLDS):
        for answer in gold:
            assert b.qa_f1_score(pred, answer) == scope["qa_f1_score"](pred, answer)
    assert b.score_longbench("qasper", "the apple", ["banana", "An Apple!"]) == 100.0
    assert b.score_longbench("hotpotqa", "red apple", ["apple"]) == pytest.approx(200 / 3)


def test_tables_match_the_official_configs():
    path = clone("RULER", "scripts/data/synthetic/constants.py")
    scope = {}
    exec(path.read_text(), scope)
    tasks = {"vt": "variable_tracking", "cwe": "common_words_extraction"}
    tasks |= {"fwe": "freq_words_extraction", "qa_1": "qa"}
    for name, max_new in b.RULER_MAX_NEW.items():
        assert scope["TASKS"][tasks.get(name, "niah")]["tokens_to_generate"] == max_new
    limits = json.loads(clone("LongBench", "LongBench/config/dataset2maxlen.json").read_text())
    assert all(limits[k] == v for k, v in b.LONGBENCH_MAX_NEW.items())


def word_tokenizer(bos=False):
    vocab = {"<unk>": 0, "<eos>": 1, "<s>": 2} | {f"w{i}": i + 3 for i in range(61)}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.add_special_tokens(["<s>"])
    if bos:
        tok.post_processor = processors.TemplateProcessing(
            single="<s> $A", special_tokens=[("<s>", 2)]
        )
    return tok


def words(n, offset=0):
    return " ".join(f"w{(i * 7 + offset) % 61}" for i in range(n))


def test_truncation_order_cut_and_bos():
    tok = word_tokenizer()
    text = words(20)
    assert b.truncate_middle(text, tok, 20) == (text, False)
    short, cut = b.truncate_middle(text, tok, 9)
    parts = text.split()
    assert cut and short == " ".join(parts[:4]) + " ".join(parts[-4:])
    order = b.fixed_order(200)
    assert order == b.fixed_order(200) != list(range(200)) == sorted(order)
    assert b.compression_cut(16384) == 15872
    assert b.compression_cut(639) is None and b.compression_cut(640) == 128

    class Model:
        tokenizer = word_tokenizer(bos=True)
        conf = {"model_type": "llama", "bos_token_id": 2}

    ids = b.encode_prompt(Model, "w1 w2")
    assert ids == [2, 4, 5]
    Model.conf = {"model_type": "qwen3"}
    assert b.encode_prompt(Model, "w1 w2") == [4, 5]


def test_prepared_data_roundtrip_and_interleave(tmp_path):
    rows = [{"index": i, "input": f"a\u2028b{i}", "outputs": ["x"]} for i in range(3)]
    for task in ("vt", "cwe"):
        b.write_task(tmp_path, task, rows, {"seed": 42})
    loaded, meta = b.load_task(tmp_path, "vt", 2)
    assert loaded == rows[:2] and meta["count"] == 3
    items = b.interleave({"vt": rows, "cwe": rows})
    assert [(d, u) for d, u, _ in items[:4]] == [("vt", 0), ("cwe", 1), ("vt", 2), ("cwe", 3)]
    with pytest.raises(ValueError):
        b.load_task(tmp_path, "vt", 4)
    (tmp_path / "vt.jsonl").write_text("{}\n")
    with pytest.raises(ValueError):
        b.load_task(tmp_path, "vt")


def test_lfs_pointer_is_replaced_and_verified(tmp_path, monkeypatch):
    (tmp_path / "real").write_bytes(b'{"a": 1}')
    oid = hash_file(tmp_path / "real")
    pointer = f"version https://git-lfs.github.com/spec/v1\noid sha256:{oid}\nsize 8\n"
    (tmp_path / "words.json").write_text(pointer)

    def fake(url, target):
        target.write_bytes(b'{"a": 1}')
        return target

    monkeypatch.setattr(prep, "fetch", fake)
    assert prep.lfs_file(tmp_path, "words.json") == oid
    assert (tmp_path / "words.json").read_bytes() == b'{"a": 1}'
    assert prep.lfs_file(tmp_path, "words.json") == oid


def tiny_model(folder, kind):
    """A one-layer checkpoint that the real Qwen class loads from disk."""
    folder.mkdir()
    conf = dict(
        model_type=kind,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        hidden_size=64,
        head_dim=128,
        rope_theta=1e6,
        rms_norm_eps=1e-6,
        tie_word_embeddings=False,
        eos_token_id=1,
        bos_token_id=2,
        hidden_act="silu",
    )
    (folder / "config.json").write_text(json.dumps(conf))
    word_tokenizer(bos=kind == "llama").save(str(folder / "tokenizer.json"))
    g = t.Generator().manual_seed(3)

    def weight(a, c):
        return (t.randn(a, c, generator=g) / math.sqrt(c)).bfloat16()

    w = {"model.embed_tokens.weight": weight(64, 64), "lm_head.weight": weight(64, 64)}
    w["model.norm.weight"] = t.ones(64)
    layer = "model.layers.0."
    norms = [("input_layernorm", 64), ("post_attention_layernorm", 64)]
    if kind == "qwen3":
        norms += [("self_attn.q_norm", 128), ("self_attn.k_norm", 128)]
    for name, size in norms:
        w[layer + name + ".weight"] = t.ones(size)
    for name, a, c in [
        ("self_attn.q_proj", 256, 64),
        ("self_attn.k_proj", 128, 64),
        ("self_attn.v_proj", 128, 64),
        ("self_attn.o_proj", 64, 256),
        ("mlp.gate_proj", 128, 64),
        ("mlp.up_proj", 128, 64),
        ("mlp.down_proj", 64, 128),
    ]:
        w[layer + name + ".weight"] = weight(a, c)
    save_file(w, str(folder / "model.safetensors"))


def small_calibration():
    g = t.Generator().manual_seed(5)

    def ids(*shape):
        return t.randint(3, 64, shape, generator=g)

    fit_ids = ids(2, 256)
    return fit_ids, [(ids(256), ids(32, 5) if i < 4 else ids(1, 96)) for i in range(6)]


@pytest.mark.parametrize(
    "benchmark,task,kind",
    [("ruler", "vt", "qwen3"), ("longbench", "hotpotqa", "qwen3"), ("ruler", "vt", "llama")],
)
def test_end_to_end(tmp_path, monkeypatch, capsys, benchmark, task, kind):
    """Real Qwen, engine, generate and baselines; only the calibration inputs are replaced."""
    fit_ids, cases = small_calibration()
    monkeypatch.setattr(engine, "default_fit_ids", lambda model, offset=0: fit_ids)
    monkeypatch.setattr(engine, "calibration_inputs", lambda *a, **k: cases)
    monkeypatch.setattr(engine, "cut_for", lambda ctx: 192)
    monkeypatch.setattr(second_model, "calibration", lambda *a, **k: (fit_ids, cases))
    monkeypatch.setitem(b.MAX_NEW[benchmark], task, 3)
    model_dir, data, root = tmp_path / "model", tmp_path / "data", tmp_path / "runs"
    tiny_model(model_dir, kind)
    rows = [
        {"index": i, "input": words(n, i), "answer_prefix": " w1", "outputs": ["w1", "w2"]}
        for i, n in enumerate([700, 80])
    ]
    tok_hash = hash_file(model_dir / "tokenizer.json")
    b.write_task(data / benchmark, task, rows, {"tokenizer_sha256": tok_hash})
    argv = ["--root", str(root), "--model-dir", str(model_dir), "--data-dir", str(data)]
    argv += ["--device", "cpu", "--tasks", task, "--num-samples", "2"]
    second = kind == "llama"
    if second:
        argv += ["--second-model"]
        external = None
    else:
        (root / "baselines/main").mkdir(parents=True)
        (root / "baselines/main/selected.json").write_text('{"name": "grace_q"}')
        external = "grace_q"
        if benchmark == "longbench":
            argv += ["--external", "kivi2"]
            external = "kivi2"
    study = Path(__file__).resolve().parents[1] / "experiments" / benchmark
    b.main(benchmark, study, argv)
    b.main(benchmark, study, argv)  # resumes without recomputing

    out = root / benchmark / "main"
    config = json.loads((out / "config.json").read_text())
    assert config["external"] == external
    units = [json.loads(p.read_text()) for p in sorted((out / "units").glob("*.json"))]
    assert [u["unit"] for u in units] == [0, 1]
    names = ["dense", "parent", "a0", "diag", "top"] if second else list(b.METHODS[benchmark])
    assert all(list(u["results"]) == names for u in units)
    bos = 1 if second else 0
    assert units[0]["length"] == 701 + bos and units[0]["cut"] == 128
    assert (
        units[1]["dense_fallback"]
        and units[1]["results"]["top"]["text"] == (units[1]["results"]["dense"]["text"])
    )
    for u in units:
        assert all(0 <= r["score"] <= 100 and r["tokens"] <= 3 for r in u["results"].values())
    assert (out / "complete.json").exists()
    assert "projected total" in capsys.readouterr().out
