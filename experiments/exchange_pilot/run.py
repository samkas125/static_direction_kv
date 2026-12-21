"""Direction-exchange pilot (paper Appendix A.2, Table 11). Reads compressed prefixes, no generation."""

import argparse
import json
import sys
import time
from importlib.metadata import version
from pathlib import Path

import torch as t

from static_direction_kv.calibration import (
    FAMILY,
    calibrate,
    collect,
    family,
    objective,
    selected_codec,
    swaps,
)
from static_direction_kv.checks import check_packed, fidelity, teacher
from static_direction_kv.codec import Codec
from static_direction_kv.corpora import (
    calibration_cases,
    catalogs,
    fresh_code,
    fresh_prose,
    wiki_text,
)
from static_direction_kv.evaluation import get_keys, metrics, table_cost
from static_direction_kv.paths import QWEN, RESOURCES
from static_direction_kv.qwen import Qwen
from static_direction_kv.runs import freeze, sha, source_hashes, write_csv

STUDY = Path(__file__).resolve().parent
ROOT = STUDY.parents[1]
P = json.loads((RESOURCES / "protocol.json").read_text())

MODES = (
    "mra",
    "margin",
    "random",
    "score",
    "rankbase",
    "rankmargin",
    "uniform512",
    "uniformMargin",
    "uniform256",
    "global",
    "reset",
)
CONTROL = {
    "margin": "mra",
    "random": "mra",
    "score": "mra",
    "rankmargin": "rankbase",
    "uniformMargin": "uniform512",
}


def allocation():
    data = (RESOURCES / "allocation.json").read_bytes()
    if sha(data) != P["allocation_sha256"]:
        raise ValueError("Archived 4B allocation file changed")
    return json.loads(data)


def plans(ctx, budgets, modes):
    base = allocation()[str(ctx)]
    out = {}
    for b in budgets:
        for name in modes:
            family = FAMILY.get(name, name)
            src = family if family in ("uniform256", "uniform512", "global") else "multirate"
            plan = base[f"{src}-{b}-adaptive"]["plan"]
            assert len(plan) == 36 and sum(rate for _, rate in plan) == 36 * b
            assert all(0 < rate <= 6 * r and rate % 8 == 0 and r <= 128 for r, rate in plan)
            out[f"{name}-{b}"] = (name, plan)
    return out


def accounting(ctx, mapping, desc, groups):
    cut = P["old_key_cuts"][str(ctx)]
    result = []
    for tag, (name, plan) in mapping.items():
        assert len(plan) == len(desc)
        rows = [
            table_cost(t.tensor(d["intervals"][name]), r, cut)[1] for d, (r, _) in zip(desc, plan)
        ]
        bits = sum(b for r, b in plan) / len(plan)
        result.append(
            dict(
                context=ctx,
                method=tag,
                avg_key_bits=bits if name not in ("rankbase", "rankmargin") else "",
                rank_only=name in ("rankbase", "rankmargin"),
                packed_old_key_bytes=(
                    (cut - 8) * groups * sum(b for _, b in plan) // 8
                    if name not in ("rankbase", "rankmargin")
                    else ""
                ),
                kv_saving_percent=(
                    100 * (cut - 8) / ctx * (2048 - bits) / 4096
                    if name not in ("rankbase", "rankmargin")
                    else ""
                ),
                padded_score_macs=sum(rows) / len(plan) / (cut - 8),
            )
        )
    for row in result:
        method, budget = row["method"].split("-")
        control = CONTROL.get(method)
        if control:
            ref = next(r for r in result if r["method"] == f"{control}-{budget}")
            assert all(
                row[k] == ref[k]
                for k in ("avg_key_bits", "packed_old_key_bytes", "padded_score_macs")
            )
    return result


def choose(stats, grams, mapping, theta, protocol):
    # One static set of slots per (layer,group,budget,schedule). No test labels.
    selections = {}
    for tag, (name, plan) in mapping.items():
        if name not in ("margin", "score", "uniformMargin"):
            continue
        fam = family(name)
        alpha = 0.0 if name == "score" else protocol["margin_weight"]
        for l, (rank, bits) in enumerate(plan):
            uid = f"{name}.{l}.{rank}.{bits}"
            if uid in selections:
                continue
            w, params = stats[fam][l]
            base = Codec.build(w, params, rank, bits, base=theta)
            g = objective(*grams[fam][l], rank, alpha)
            ids, sham, before, after = swaps(
                g, base.alloc, protocol["swap_limit"], protocol["placebo_seed"] + l
            )
            selections[uid] = dict(
                ids=ids.tolist(),
                random=sham.tolist(),
                count=(ids >= rank).sum(1).tolist(),
                before=before.tolist(),
                after=after.tolist(),
            )
    return selections


def build_codecs(stats, mapping, theta, selections):
    cache = {}
    codecs = {}
    for tag, (name, plan) in mapping.items():
        fam = family(name)
        codecs[tag] = []
        for l, (rank, bits) in enumerate(plan):
            w, params = stats[fam][l]
            k = fam, l, rank, bits
            if k not in cache:
                cache[k] = Codec.build(w, params, rank, bits, base=theta)
            c = cache[k]
            if name in ("margin", "random", "score", "uniformMargin", "rankmargin"):
                kind = "margin" if name in ("random", "rankmargin") else name
                decision = selections[f"{kind}.{l}.{rank}.{bits}"]
                ids = decision["random" if name == "random" else "ids"]
                c = selected_codec(c, params, ids)
            codecs[tag].append(c)
    return codecs


def evaluate(q, codecs, cut, domain, ctx, unit, case, audit=None):
    p, x, y, loc = case
    x, y = x.to(q.device), y.to(q.device)
    prefix = q.prefill(p[None].to(q.device))[0]
    assert cut <= len(p) and len(p) + x.size(1) == ctx
    watch = {}

    def observe(layer, query, pk):
        if audit is not None:
            watch[layer] = teacher(query, pk, cut)

    dense, _ = q.decode(x, prefix, None, observer=observe)
    routing = []
    if audit is not None and not (audit / "verification.json").exists():
        checks = []
        for layer in sorted(set([0, q.layers // 2, q.layers - 1])):
            for tag, bank in codecs.items():
                if tag.startswith("margin-"):
                    for start in [8] + [a - 63 for a in (4096, 12288) if a < cut]:
                        data = check_packed(
                            bank[layer],
                            watch[layer][0][:, :3],
                            prefix[layer][0][:, start : min(start + 129, cut)],
                            start,
                        )
                        checks.append(dict(method=tag, layer=layer, **data))
        freeze(audit / "verification.json", checks)

    assert len(dense) == len(y)
    rows = []
    for name in ["dense", *codecs, "channel4"]:
        if name == "dense":
            logits = dense
        else:
            mode = "rankonly" if name.split("-")[0] in ("rankbase", "rankmargin") else name
            keys = get_keys(prefix, cut, mode, codecs.get(name))
            logits, _ = q.decode(x, prefix, keys)
            if watch and name.split("-")[0] in (
                "mra",
                "margin",
                "random",
                "score",
                "rankbase",
                "rankmargin",
                "uniform512",
                "uniformMargin",
            ):
                metrics_per_layer = t.stack(
                    [fidelity(watch[l], key, cut) for l, key in enumerate(keys)]
                ).tolist()
                for l, (agreement, mse) in enumerate(metrics_per_layer):
                    routing.append(
                        dict(
                            domain=domain,
                            context=ctx,
                            unit=unit,
                            method=name,
                            layer=l,
                            old_top1_agreement=agreement,
                            margin_mse=mse,
                        )
                    )
            del keys
        scores = metrics(logits, y, dense)
        two, indices = logits.topk(2, dim=1)
        alt = t.where(indices[:, 0] == y, two[:, 1], two[:, 0])
        scores["answer_margin"] = (logits.gather(1, y[:, None]).squeeze(1) - alt).tolist()
        for i, gold in enumerate(y.tolist()):
            pos = int(loc[i]) if loc is not None else len(p) + i
            rows.append(
                dict(
                    domain=domain,
                    context=ctx,
                    unit=unit,
                    method=name,
                    item=i,
                    position=pos,
                    compressed=int(8 <= pos < cut) if loc is not None else "",
                    gold=gold,
                    **{k: v[i] for k, v in scores.items()},
                )
            )
    if routing:
        (audit / "routing").mkdir(exist_ok=True)
        write_csv(audit / "routing" / f"{domain}-{ctx}-{sha(str(unit).encode())[:16]}.csv", routing)
    return rows


def save_unit(out, domain, ctx, unit, case, runner):
    name = f"{domain}-{ctx}-" + sha(str(unit).encode())[:16]
    path = out / "units" / (name + ".csv")
    if path.exists():
        return
    rows = runner(case)
    write_csv(path, rows)
    print("Completed", domain, ctx, str(unit)[:54], flush=True)


def data_cases(q, stage, contexts, count):
    if stage == "language":
        for domain, source in [
            ("prose", fresh_prose(q.tokenizer, contexts, count)),
            ("code", fresh_code(q.tokenizer, count)),
        ]:
            for ctx, unit, seq in source:
                if ctx in contexts:
                    yield domain, ctx, unit, (seq[:-129], seq[None, -129:-1], seq[-128:], None)
    else:
        for ctx in contexts:
            first = P["seed_starts"][stage] + (500 if ctx == 4096 else 0)
            for seed in range(first, first + count):
                p, x, y, _, loc = catalogs(q.tokenizer, seed, ctx)
                yield "lookup", ctx, str(seed), (p, x, y, loc)


def setup(stage):
    if stage == "smoke":
        return [4096], 1, [384], ("mra", "margin", "random", "uniform512")
    if stage == "pilot":
        return [16384], 4, [384], MODES
    modes = tuple(m for m in MODES if stage != "language" or not m.startswith("rank"))
    return [16384, 4096], (8 if stage == "language" else 16), P["budgets"], modes


@t.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["smoke", "pilot", "full", "language"])
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = parser.parse_args()
    if Path.cwd() != ROOT:
        parser.error("Run from the repository root")
    cuda = args.device == "cuda"
    if cuda and (not t.cuda.is_available() or not t.cuda.is_bf16_supported()):
        parser.error("Use a CUDA PyTorch build with BF16 support, or explicitly pass --device cpu")
    if cuda:
        t.cuda.reset_peak_memory_stats()
    if not __debug__:
        parser.error("Use ordinary Python with assertions enabled")
    t.set_num_threads(4)
    t.manual_seed(4201)
    t.backends.cuda.matmul.allow_tf32 = False
    out = args.out
    (out / "units").mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    contexts, count, budgets, modes = setup(args.stage)
    q = Qwen(QWEN, "bf16" if cuda else "fp32", args.device)
    if (
        q.conf["model_type"],
        q.layers,
        q.heads,
        q.groups,
        q.width,
        q.theta,
        q.conf["hidden_size"],
    ) != ("qwen3", 36, 32, 8, 128, 1000000, 2560):
        raise ValueError("Expected Qwen3-4B-Base architecture")
    validation = q.tokenizer.encode(wiki_text("validation")).ids
    ids = t.tensor(validation[:2048], device=q.device).reshape(2, 1024)
    by_ctx = {str(ctx): list(modes) for ctx in contexts}
    mapping = {ctx: plans(ctx, budgets, by_ctx[str(ctx)]) for ctx in contexts}
    manifest = dict(
        stage=args.stage,
        protocol=P,
        device=str(q.device),
        precision=str(q.dtype),
        torch=str(t.__version__),
        gpu=t.cuda.get_device_name() if cuda else None,
        contexts=contexts,
        count=count,
        budgets=budgets,
        modes=modes,
        by_context=by_ctx,
        python=sys.version,
        packages={k: version(k) for k in ["safetensors", "tokenizers", "pyarrow"]},
        cuda_version=t.version.cuda,
        tokenizer_sha=sha((q.path / "tokenizer.json").read_bytes()),
        config_sha=sha((q.path / "config.json").read_bytes()),
        fit_tokens_sha=sha(str(validation[:20480]).encode()),
        sources=source_hashes(STUDY),
    )
    freeze(out / "run.json", manifest)
    print("Fitting", modes, flush=True)
    if (out / "selections.json").exists() and not (out / "basis.safetensors").exists():
        raise ValueError("Missing saved basis. Use a fresh --out.")
    stats, desc = calibrate(q, ids, modes, out / "basis.safetensors")
    freeze(out / "schedules.json", desc)
    freeze(out / "plans.json", mapping)
    write_csv(
        out / "costs.csv",
        [r for ctx in contexts for r in accounting(ctx, mapping[ctx], desc, q.groups)],
    )
    selection_path = out / "selections.json"
    if selection_path.exists():
        decisions = json.loads(selection_path.read_text())
    else:
        params = P["retrieval"]
        ctx = contexts[0]
        seeds = params["calibration_seeds"][: 1 if args.stage == "smoke" else 4]
        cases = calibration_cases(q, ctx, seeds, validation)
        families = ["mra"] + (["uniform512"] if "uniformMargin" in modes else [])
        grams = collect(q, stats, families, cases, P["old_key_cuts"][str(ctx)], params)
        decisions = {}
        for c in contexts:
            decisions.update(choose(stats, grams, mapping[c], q.theta, params))
        del grams
        freeze(selection_path, decisions)
    banks = {ctx: build_codecs(stats, mapping[ctx], q.theta, decisions) for ctx in contexts}
    changes = [n for key, v in decisions.items() if key.startswith("margin.") for n in v["count"]]
    print("Frozen margin swaps per group", sum(changes) / len(changes), flush=True)
    if cuda:
        t.cuda.synchronize()
    fit_seconds = time.monotonic() - start
    for domain, ctx, unit, case in data_cases(q, args.stage, contexts, count):
        cut = P["old_key_cuts"][str(ctx)]
        save_unit(
            out,
            domain,
            ctx,
            unit,
            case,
            lambda c: evaluate(q, banks[ctx], cut, domain, ctx, unit, c, out),
        )
    if cuda:
        t.cuda.synchronize()
    runtime = dict(
        seconds=time.monotonic() - start,
        setup_seconds=fit_seconds,
        peak_cuda_bytes=t.cuda.max_memory_allocated() if cuda else None,
    )
    with (out / "timings.jsonl").open("a") as f:
        print(json.dumps(runtime), file=f)
    print(runtime)


if __name__ == "__main__":
    main()
