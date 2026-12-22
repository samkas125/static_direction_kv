"""RULER and LongBench: prepared-data loading, prompts, official scoring and the generation runner.

Data comes from scripts/prepare_benchmarks.py, which drives the official RULER generators and reads
LongBench's official prompt and length configs. Scoring functions are copies of the official ones
(RULER db43f92 scripts/eval, LongBench 2e00731 metrics.py); tests compare them with the clones.

Assumptions and deviations:
- Scores are on 0..100 per example; a task score is the mean over its examples.
- LongBench models are base models, so no chat template is applied (official build_chat is a no-op
  for unknown model names). Truncation keeps max_len // 2 tokens from each end, decodes and
  re-encodes them, as official pred.py does, with max_len = 16384 - max generation.
- No stop strings: RULER's run.sh sets none, and LongBench cuts to the first line only for trec,
  triviaqa, samsum and lsht. Generation stops at the model's EOS or the task's token limit.
- Prompts get no special tokens for Qwen and exactly one BOS for Llama and Mistral.
- --second-model builds our maps with second_model.second_model_methods (no external baseline).
- An external baseline reports its stored bits at cut 15872, whatever the prompt length.
"""

import argparse
import json
import random
import re
import string
import time
from collections import Counter
from pathlib import Path

from static_direction_kv.paths import INPUTS, QWEN
from static_direction_kv.runs import atomic, hash_file

CONTEXT = 16384
SEED = 4201
RULER_SEED = 42
# tokens_to_generate per official task (RULER scripts/data/synthetic/constants.py).
RULER_MAX_NEW = {
    "niah_single_1": 128,
    "niah_multikey_1": 128,
    "niah_multivalue": 128,
    "niah_multiquery": 128,
    "vt": 30,
    "cwe": 120,
    "fwe": 50,
    "qa_1": 32,
}
# LongBench config/dataset2maxlen.json.
LONGBENCH_MAX_NEW = {"qasper": 128, "hotpotqa": 32}
DATA = INPUTS / "bench"
METHODS = {
    "ruler": ("dense", "parent", "a0", "diag", "top", "external"),
    "longbench": ("dense", "parent", "a0", "top", "external"),
}


# Official scoring


def string_match_part(preds, refs):
    score = sum(
        max([1.0 if r.lower() in pred.lower() else 0.0 for r in ref])
        for pred, ref in zip(preds, refs)
    )
    return round(score / len(preds) * 100, 2)


def string_match_all(preds, refs):
    score = sum(
        sum([1.0 if r.lower() in pred.lower() else 0.0 for r in ref]) / len(ref)
        for pred, ref in zip(preds, refs)
    )
    return round(score / len(preds) * 100, 2)


def postprocess_ruler(text):
    """RULER eval/evaluate.py postprocess_pred."""
    return re.sub(r"[\x00-\x1f]", "\n", text.strip()).strip()


def normalize_answer(s):
    s = "".join(ch for ch in s.lower() if ch not in set(string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


def qa_f1_score(prediction, ground_truth):
    pred, gold = normalize_answer(prediction).split(), normalize_answer(ground_truth).split()
    same = sum((Counter(pred) & Counter(gold)).values())
    if same == 0:
        return 0
    precision, recall = same / len(pred), same / len(gold)
    return 2 * precision * recall / (precision + recall)


def score_ruler(task, text, gold):
    metric = string_match_part if task.startswith("qa") else string_match_all
    return metric([postprocess_ruler(text)], [gold])


def score_longbench(task, text, answers):
    assert task in LONGBENCH_MAX_NEW, f"scorer rules not checked for {task}"
    return 100.0 * max((qa_f1_score(text, a) for a in answers), default=0.0)


SCORERS = {"ruler": score_ruler, "longbench": score_longbench}
MAX_NEW = {"ruler": RULER_MAX_NEW, "longbench": LONGBENCH_MAX_NEW}


# Prompts and data


def truncate_middle(prompt, tokenizer, max_len):
    """Official LongBench truncation. Returns (prompt, was_truncated)."""
    ids = tokenizer.encode(prompt).ids
    if len(ids) <= max_len:
        return prompt, False
    half = max_len // 2
    head, tail = (tokenizer.decode(x, skip_special_tokens=True) for x in (ids[:half], ids[-half:]))
    return head + tail, True


def fixed_order(n, seed=SEED):
    order = list(range(n))
    random.Random(seed).shuffle(order)
    return order


def read_jsonl(path):
    # Not splitlines(): LongBench strings may contain unescaped U+2028.
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_task(folder, task, rows, meta):
    """Write one task file and record its hash and provenance in folder/manifest.json."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{task}.jsonl"
    atomic(path, "".join(json.dumps(r) + "\n" for r in rows))
    manifest = folder / "manifest.json"
    record = json.loads(manifest.read_text()) if manifest.exists() else {}
    record[task] = dict(meta, count=len(rows), sha256=hash_file(path))
    atomic(manifest, json.dumps(record, indent=2, sort_keys=True) + "\n")


def load_task(folder, task, limit=None):
    """First `limit` prepared examples of a task, verified against the manifest."""
    folder = Path(folder)
    meta = json.loads((folder / "manifest.json").read_text())[task]
    path = folder / f"{task}.jsonl"
    if hash_file(path) != meta["sha256"]:
        raise ValueError(f"{path} does not match its manifest hash")
    rows = read_jsonl(path)
    if limit is not None and limit > len(rows):
        raise ValueError(f"{task}: asked for {limit} examples, {len(rows)} prepared")
    return rows[:limit], meta


def prompt_text(row):
    """RULER's official client sends input followed by answer_prefix."""
    return row["input"] + row.get("answer_prefix", "")


def interleave(per_task):
    """Round robin (domain, unit_id, case) over tasks, so that a partial run is balanced."""
    n = len(per_task)
    items = [
        (task, i * n + j, row)
        for j, (task, rows) in enumerate(per_task.items())
        for i, row in enumerate(rows)
    ]
    return sorted(items, key=lambda item: item[1])


def encode_prompt(model, text):
    """Token ids with one BOS for Llama/Mistral and none otherwise."""
    ids = model.tokenizer.encode(text, add_special_tokens=False).ids
    conf = getattr(model, "conf", {})
    if conf.get("model_type") in ("llama", "mistral"):
        ids = [conf["bos_token_id"], *ids]
    return ids


def compression_cut(n_prompt):
    """End of the compressed region, or None when the prompt is too short to compress."""
    cut = 64 * ((n_prompt - 512) // 64)
    return None if cut <= 8 + 64 else cut


def eos_ids(conf):
    eos = conf.get("eos_token_id", [])
    return tuple(eos) if isinstance(eos, list) else (eos,)


# Runner


def generate_case(model, benchmark, task, row, methods, names, generate):
    """One example: all methods on a shared dense prefill, scored."""
    ids = encode_prompt(model, prompt_text(row))
    cut = compression_cut(len(ids))
    started = time.time()
    out = generate(
        model,
        _tensor(ids),
        methods if cut else {},
        cut or 0,
        MAX_NEW[benchmark][task],
        stop_ids=eos_ids(getattr(model, "conf", {})),
    )
    results = {}
    for name in names:
        got = out[name if cut else "dense"]
        results[name] = {
            "text": got["text"],
            "score": SCORERS[benchmark](task, got["text"], row["outputs"]),
            "tokens": len(got["ids"]),
        }
    return {
        "domain": task,
        "gold": row["outputs"],
        "length": len(ids),
        "cut": cut,
        "dense_fallback": cut is None,
        "index": row["index"],
        "results": results,
        "seconds": time.time() - started,
    }


def _tensor(ids):
    import torch

    return torch.tensor(ids, dtype=torch.long)


def progress(seconds, total, done):
    mean = sum(seconds) / len(seconds)
    print(
        f"measured {mean:.2f} s/example over {len(seconds)}; projected total "
        f"{mean * total / 3600:.2f} h for {total} examples ({mean * (total - done) / 3600:.2f} h left)"
    )


def build_methods(model, names, cache, *, root, external=None, second=False):
    """({name: KeyMethod} without dense, resolved external name or None)."""
    ours = tuple(n for n in names if n not in ("dense", "external"))
    methods, chosen = {}, None
    if second and "external" in names:
        raise ValueError("No external baseline is defined for the second model")
    if ours and second:
        from static_direction_kv.second_model import second_model_methods

        built = second_model_methods(model, 0, cache)
        methods.update({n: built[n] for n in ours})
    elif ours:
        from static_direction_kv.engine import standard_methods

        methods.update(standard_methods(model, draw=0, names=ours, cache=cache))
    if "external" in names:
        from static_direction_kv import baselines

        chosen = external or baselines.load_selected(root)
        methods["external"] = baselines.make(chosen, model, ctx=CONTEXT, cache=cache)
    return methods, chosen


def parser(benchmark):
    p = argparse.ArgumentParser(description=f"{benchmark} generation benchmark")
    tasks = list(MAX_NEW[benchmark])
    default_n = 100 if benchmark == "ruler" else None
    p.add_argument("--root", type=Path, default=Path("runs"))
    p.add_argument("--experiment", default=benchmark)
    p.add_argument("--condition", default="main")
    p.add_argument("--model-dir", type=Path, help=f"default {QWEN}")
    p.add_argument("--data-dir", type=Path, default=DATA)
    p.add_argument("--cache", type=Path, help="fits and moments; default <root>/cache")
    p.add_argument("--tasks", nargs="+", choices=tasks, default=tasks)
    p.add_argument("--methods", nargs="+", choices=METHODS["ruler"])
    p.add_argument("--external", help="override baselines/main/selected.json")
    p.add_argument("--second-model", action="store_true", help="Llama/Mistral calibration")
    p.add_argument("--num-samples", type=int, default=default_n, help="examples per task")
    p.add_argument("--limit", type=int, help="first N units, into <root>/smoke_<experiment>")
    p.add_argument("--device", default="cuda")
    return p


def load_items(benchmark, args, tokenizer_sha):
    per_task, hashes = {}, {}
    for task in args.tasks:
        rows, meta = load_task(args.data_dir / benchmark, task, args.num_samples)
        if meta.get("tokenizer_sha256", tokenizer_sha) != tokenizer_sha:
            raise ValueError(f"{task} was prepared with a different tokenizer than --model-dir")
        per_task[task], hashes[task] = rows, meta["sha256"]
    return interleave(per_task), hashes


def main(benchmark, study, argv=None):
    import torch

    from static_direction_kv.engine import Run
    from static_direction_kv.generate import generate
    from static_direction_kv.qwen import Qwen

    args = parser(benchmark).parse_args(argv)
    if args.second_model:
        from static_direction_kv.second_model import MODEL_DIR

        args.model_dir = args.model_dir or MODEL_DIR
        args.methods = args.methods or ("dense", "parent", "a0", "diag", "top")
    args.model_dir = args.model_dir or QWEN
    args.methods = args.methods or METHODS[benchmark]
    assert args.device == "cpu" or torch.cuda.is_available(), "CUDA required"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(SEED)
    tokenizer_sha = hash_file(args.model_dir / "tokenizer.json")
    items, hashes = load_items(benchmark, args, tokenizer_sha)
    experiment = args.experiment
    if args.limit is not None:
        items, experiment = items[: args.limit], f"smoke_{experiment}"
    names = tuple(dict.fromkeys(("dense", *args.methods)))
    model = Qwen(args.model_dir, "bf16", args.device)
    cache = args.cache or args.root / "cache"
    with torch.inference_mode():
        methods, external = build_methods(
            model, names, cache, root=args.root, external=args.external, second=args.second_model
        )
        config = {
            "benchmark": benchmark,
            "seed": SEED,
            "methods": list(names),
            "external": external,
            "second_model": args.second_model,
            "bits": {n: m.bits for n, m in methods.items()},
            "tasks": args.tasks,
            "num_samples": args.num_samples,
            "limit": args.limit,
            "max_new": {t: MAX_NEW[benchmark][t] for t in args.tasks},
            "data_sha256": hashes,
            "model_config_sha256": hash_file(args.model_dir / "config.json"),
            "tokenizer_sha256": tokenizer_sha,
            "precision": "bf16",
            "study": study.name,
        }
        run = Run(args.root, experiment, args.condition, config, study=study)
        seconds = []
        done = len(list((args.root / experiment / args.condition / "units").glob("*.json")))

        def unit(case):
            nonlocal done
            task, row = case
            record = generate_case(model, benchmark, task, row, methods, names, generate)
            seconds.append(record["seconds"])
            done += 1
            if len(seconds) == 10 or done == len(items):
                progress(seconds, len(items), done)
            return record

        run.units([(task, uid, (task, row)) for task, uid, row in items], unit)
        run.complete()
