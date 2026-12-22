"""Build the results/ tree from raw run folders.

python scripts/build_results.py --runs runs --ablations experiments/ablations/results --out results

Raw files are first copied into <out>/supplementary (units as units.jsonl.gz), and every table is
computed from that archive, so rebuilding is idempotent and works after runs/ is gone. Nothing in
the archive is deleted. A frozen file (config, design, panel, manifest, maps) that differs from the
archived one stops the build: delete that condition folder to replace it. --check-only verifies that
every raw file can be recovered byte for byte from the archive.

Choices: the confirmation is shown only once all planned draws are complete (the locked analysis
rule). Holm families are all A0-vs-X and top-vs-X rows of one experiment and metric, over its
contexts, domains and variants; the single confirmatory contrast is not adjusted.
"""

import argparse
import csv
import gzip
import io
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from static_direction_kv import stats  # noqa: E402

README_LINES = 120
MODEL = "Qwen3-4B-Base"
RAW_SKIP = {".tmp", ".safetensors", ".pt", ".pth", ".npz", ".bin"}
FROZEN = ("config.json", "design.json", "panel.json", "manifest.json", "maps.json")
LARGE = 500_000  # bytes; larger raw files are archived gzipped
CORE = ("dense", "parent", "a0", "diag", "top")
ABLATION_MAIN = (*CORE, "refit", "channel4", "static3", "random_mean")
FRAMES = {
    "global": "global frame",
    "uniform512": "uniform-512 frame",
    "uniform2048": "uniform-2048 frame",
    "mra": "multirate frame",
    "shuffled": "shuffled multirate frame",
}
RULER_TASKS = 8

# experiment -> (title, label, expected conditions, one neutral sentence)
EXPERIMENTS = {
    "ablations_confirm": (
        "Ablation confirmation",
        "confirmatory primary contrast; all else exploratory",
        ("draw0", "draw1", "draw2", "draw3", "draw4"),
        "Exact lookup in fresh catalogs, prose and code.",
    ),
    "precision": (
        "Direction selection vs precision assignment",
        "exploratory",
        ("draw0", "draw1", "draw2"),
        "Each direction set with preserved and energy-ranked bit assignment.",
    ),
    "baselines": ("External baselines", "exploratory", ("main",), "Lookup in fresh catalogs."),
    "ruler": ("RULER subset", "exploratory", ("main",), "Official scorers, score 0-100."),
    "longbench": ("LongBench subset", "exploratory", ("main",), "Official scorers, score 0-100."),
    "language": (
        "Language quality",
        "exploratory",
        ("main",),
        "Held-out WikiText-103 and code; PPL (change vs dense).",
    ),
    "second_model": (
        "Second model family",
        "exploratory",
        ("draw0", "draw1", "ruler"),
        "Lookup, language and four RULER tasks.",
    ),
    "sweep": (
        "Context and bit budget sweep",
        "exploratory",
        ("ctx8192_b384", "ctx16384_b256", "ctx16384_b512", "ctx32768_b384"),
        "Columns are context/bits.",
    ),
    "frames": ("Rotary frame ablation", "exploratory", ("main",), "One basis fit."),
    "basis_fits": (
        "Independent basis fits",
        "exploratory",
        ("fit1", "fit2", "fit3"),
        "Three fit datasets, one calibration.",
    ),
    "correctness": ("Numerical checks", "validation", ("main",), "Real-model checks."),
    "ablations_pilot": (
        "Ablation pilot",
        "exploratory",
        ("draw0", "draw1", "draw2"),
        "Exact lookup, prose and code.",
    ),
}
# README sections are shortened from the left of this list when the page gets too long.
COLLAPSE = (
    "ablations_pilot basis_fits frames sweep second_model longbench language baselines precision"
).split()

# id -> (name, description, stored bits per old key if fixed by design, type, source)
MRA = "static_direction_kv (multirate rotary codec)"
METHODS = {
    "dense": ("Dense", "Uncompressed BF16 keys", 2048, "control", "model"),
    "parent": ("MRA", "Leading fitted directions", 384, "control", MRA),
    "a0": ("MRA + A0", "Constrained direction exchange", 384, "ours", "selection.py"),
    "diag": ("Diagonal G", "Exchange using only diagonal of G", 384, "control", "variants.py"),
    "top": ("Top-r", "Most energetic directions", 384, "control", "variants.py"),
    "refit": ("Refit basis", "Basis refitted on calibration", 384, "control", "variants.py"),
    "static3": ("Static 3-bit", "3 bits per coordinate", 384, "control", "variants.py"),
    "channel4": ("Channel 4-bit", "64-key min-max, 4 bits", None, "control", "evaluation.py"),
    "random_mean": ("Random swaps (mean)", "Mean of random maps", 384, "control", "variants.py"),
    "external": ("External baseline", "Selected in baselines", None, "external", "baselines.py"),
    "kivi2": ("KIVI 2-bit", "Per-channel 2-bit keys", None, "external", "arXiv 2402.02750"),
    "kivi3": ("KIVI 3-bit (adapted)", "KIVI rule at 3 bits", None, "external", "arXiv 2402.02750"),
    "kivi4": ("KIVI 4-bit", "Per-channel 4-bit keys", None, "external", "arXiv 2402.02750"),
    "kq_svd": ("KQ-SVD", "Query-aware low rank, BF16", None, "external", "arXiv 2512.05916"),
    "kq_svd_q": (
        "KQ-SVD quantised (adapted)",
        "KQ-SVD order, our slots",
        None,
        "external",
        "arXiv 2512.05916",
    ),
    "grace_24": ("GRACE 24ch", "Channel pruning", None, "external", "arXiv 2604.16983"),
    "grace_51": ("GRACE 51ch", "Channel pruning", None, "external", "arXiv 2604.16983"),
    "grace_q": (
        "GRACE quantised (adapted)",
        "GRACE selection, our quantiser",
        None,
        "external",
        "arXiv 2604.16983",
    ),
    "think_24": ("ThinK 24ch", "Query-driven pruning", None, "external", "arXiv 2407.21018"),
    "think_q": (
        "ThinK quantised (adapted)",
        "ThinK selection, our quantiser",
        None,
        "external",
        "arXiv 2407.21018",
    ),
}
VARIANTS = {"preserved": "preserved bits", "ranked": "ranked bits", "trajectory": "trajectory bits"}

SUMMARY = "experiment model context bits condition domain method metric value n_units n_items"
COMPARE = (
    "experiment model context bits domain method reference metric delta lo95 hi95 p p_holm "
    "n_draws n_units per_draw analysis"
)

QUERY = '''#!/usr/bin/env python3
"""Filter the result tables. Examples:

python results/query.py --experiment ruler --method top --metric score
python results/query.py --experiment ablations_pilot --method a0 --reference diag
python results/query.py --compare --experiment precision
"""

import argparse
import csv
from pathlib import Path

KEYS = "experiment model context bits condition domain method reference metric".split()

a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
for key in KEYS:
    a.add_argument("--" + key)
a.add_argument("--compare", action="store_true", help="paired differences, comparisons.csv")
o = a.parse_args()
table = "comparisons.csv" if o.compare or o.reference else "summary.csv"
with (Path(__file__).parent / table).open() as f:
    reader = csv.DictReader(f)
    wanted = {k: getattr(o, k) for k in KEYS if getattr(o, k) and k in reader.fieldnames}
    cols = [c for c in reader.fieldnames if c != "per_draw"]
    rows = [r for r in reader if all(r[k] == v for k, v in wanted.items())]


def short(v):
    try:
        return f"{float(v):.5g}" if "." in v or "e" in v else v
    except ValueError:
        return v


rows = [[short(r[c]) for c in cols] for r in rows]
widths = [max(map(len, [c, *(r[i] for r in rows)])) for i, c in enumerate(cols)]
for row in [cols, *rows]:
    print("  ".join(v.ljust(w) for v, w in zip(row, widths)).rstrip())
print(f"{len(rows)} rows from {table}")
'''


# Archiving raw folders


def read(path):
    data = path.read_bytes()
    return gzip.decompress(data) if path.suffix == ".gz" else data


def pack(data):
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, mtime=0) as f:
        f.write(data)
    return buf.getvalue()


def write(path, data):
    data = data.encode() if isinstance(data, str) else data
    if not path.exists() or path.read_bytes() != data:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def is_experiment(folder):
    return any(folder.rglob("units/*.json")) or any(folder.rglob("config.json"))


def discover(runs, ablations):
    """(source folder, archive folder relative to supplementary)."""
    for root, only_stages in ((ablations, True), (runs, False)):
        if root is None or not root.is_dir():
            continue
        logs = "ablations_logs" if only_stages else "logs"
        for d in sorted(root.iterdir()):
            if d.name == "cache":
                continue
            if d.is_file():
                yield d, f"{logs}/{d.name}"
            elif (d / "design.json").exists() or (only_stages and any(d.glob("draw*/units"))):
                yield d, f"ablations_{d.name}"
            elif d.name == "logs" or not is_experiment(d):
                yield d, logs
            else:
                yield d, d.name


def raw_files(source, target):
    """(file, kind, archive path relative to supplementary)."""
    files = [source] if source.is_file() else sorted(source.rglob("*"))
    for f in files:
        inner = Path() if source.is_file() else f.relative_to(source)
        if not f.is_file() or f.suffix in RAW_SKIP or "cache" in inner.parts:
            continue
        if f.parent.name == "units" and f.suffix == ".json":
            yield f, "unit", (Path(target) / inner).parent.parent / "units.jsonl.gz"
        elif f.suffix != ".gz" and f.stat().st_size > LARGE:
            yield f, "gz", Path(target) / inner.parent / (inner.name + ".gz")
        else:
            yield f, "copy", Path(target) / inner


def unit_line(name, raw):
    if "\n" in raw:
        return json.dumps({"file": name, "text": raw})
    return '{"file": %s, "data": %s}' % (json.dumps(name), raw)


def read_lines(path):
    """{file name: (line, original unit text)} of one units.jsonl.gz."""
    if not path.exists():
        return {}
    out = {}
    for line in read(path).decode().split("\n"):
        if line:
            obj = json.loads(line)
            name = obj["file"]
            head = '{"file": %s, "data": ' % json.dumps(name)
            out[name] = (line, obj["text"] if "text" in obj else line[len(head) : -1])
    return out


def ingest(files, sup):
    units, copies, conflicts = {}, {}, []
    for f, kind, rel in files:
        path = sup / rel
        if kind == "unit":
            units.setdefault(path, {})[f.name] = f.read_text()
            continue
        data = f.read_bytes()
        frozen = f.name.removesuffix(".gz") in FROZEN
        old = copies.get(path) or (path.read_bytes() if path.exists() else None)
        new = pack(data) if kind == "gz" else data
        if frozen and old is not None and old != new:
            same = path.suffix == ".gz" and gzip.decompress(old) == gzip.decompress(new)
            if not same:
                conflicts.append(f"{f} differs from {path}")
            continue
        copies[path] = new
    if conflicts:
        raise SystemExit(
            "Frozen files changed; remove the archived condition to replace it:\n"
            + "\n".join(conflicts)
        )
    for path, data in copies.items():
        write(path, data)
    for path, found in units.items():
        lines = {name: line for name, (line, _) in read_lines(path).items()}
        lines.update({name: unit_line(name, raw) for name, raw in found.items()})
        write(path, pack("".join(lines[n] + "\n" for n in sorted(lines)).encode()))


def check(files, sup):
    """Raise unless every raw file is recoverable from the archive, byte for byte."""
    cache, bad = {}, []
    for f, kind, rel in files:
        path = sup / rel
        if not path.exists():
            bad.append(str(f))
        elif kind == "unit":
            if path not in cache:
                cache[path] = read_lines(path)
            got = cache[path].get(f.name)
            if got is None or got[1].encode() != f.read_bytes():
                bad.append(str(f))
        elif (gzip.decompress(path.read_bytes()) if kind == "gz" else path.read_bytes()) != (
            f.read_bytes()
        ):
            bad.append(str(f))
    if bad:
        raise SystemExit(f"Round-trip check failed for {len(bad)} files:\n" + "\n".join(bad[:20]))
    return len(files)


# Loading the archive


def load_json(path):
    for p in (path, path.with_name(path.name + ".gz")):
        if p.exists():
            return json.loads(read(p))
    return {}


def load_experiment(folder):
    """{condition: {records, complete, config}}."""
    out = {}
    for path in sorted(folder.glob("*/units.jsonl.gz")):
        cond = path.parent
        records = [json.loads(text) for _, text in read_lines(path).values()]
        config = load_json(cond / "config.json") or load_json(folder / "design.json")
        out[cond.name] = dict(
            records=records, complete=(cond / "complete.json").exists(), config=config
        )
    return out


def settings(experiment, name, config, conditions):
    point = re.fullmatch(r"ctx(\d+)_b(\d+)", name)
    bits = config.get("bits")
    ctx = config.get("ctx") or config.get("context") or 16384
    context, bits = (
        map(int, point.groups()) if point else (ctx, bits if isinstance(bits, int) else 384)
    )
    model = MODEL
    if experiment == "second_model":
        choices = [c["config"].get("choice") for c in conditions.values()]
        model = next((c["model"].split("/")[-1] for c in choices if c), "second model")
    return model, context, bits


def groups(experiment, conditions):
    """Draw or fit conditions are pooled (complete ones if any); others stand alone."""
    pooled = [n for n in conditions if re.fullmatch(r"(draw|fit)\d+", n)]
    done = [n for n in pooled if conditions[n]["complete"]]
    sets = ([done or pooled] if pooled else []) + [[n] for n in conditions if n not in pooled]
    for names in sets:
        model, context, bits = settings(
            experiment, names[0], conditions[names[0]]["config"], conditions
        )
        yield dict(
            names=names,
            label="+".join(names),
            model=model,
            context=context,
            bits=bits,
            draws=[conditions[n]["records"] for n in names],
        )


def status(experiment, conditions):
    """(status, note)."""
    if not conditions:
        return "pending", "pending"
    expected = EXPERIMENTS[experiment][2]
    if experiment == "ablations_confirm":
        design = next(iter(conditions.values()))["config"]
        expected = tuple(f"draw{i}" for i in range(design.get("planned_draws", 5)))
    done = [n for n in expected if n in conditions and conditions[n]["complete"]]
    if len(done) == len(expected):
        return "complete", ""
    note = f"{len(done)} of {len(expected)} conditions complete"
    if experiment == "ablations_confirm":
        return "withheld", (
            f"pending: {len(done)} of {len(expected)} draws complete; results are withheld until "
            "all planned draws finish"
        )
    return "partial", "partial: " + note


def rename(records, external):
    if external:
        for r in records:
            res = r.get("results")
            if isinstance(res, dict) and "external" in res:
                r["results"] = {external if k == "external" else k: v for k, v in res.items()}


def scorable(record):
    res = record.get("results")
    return isinstance(res, dict) and all(isinstance(v, dict) for v in res.values())


# Comparisons


def is_ours(method):
    return bool(re.search(r"(^|_)(a0|top)($|_)", method))


def pairs(experiment, methods):
    """(method, reference) pairs of one group."""
    out = []
    if experiment.startswith("ablations_"):
        out = [("a0", r) for r in ("diag", "parent", "refit", "natural_a0", "top", "all_diag")]
        out += [("natural_a0", f"natural_{r}") for r in ("diag", "refit")]
        out += [("natural_a0", "parent"), ("a0_match_diag", "diag_match")]
        out += [("a0_match_no_guard", "no_guard_match"), ("a0", "uniform512_a0")]
        out += [("a0", r) for r in ("no_guard", "random_mean", "channel4", "static3")]
        out += [("uniform512_a0", "uniform512_parent")]
        out += [("top", r) for r in ("parent", "diag", "channel4")]
        out += [(m, "dense") for m in ABLATION_MAIN]
    elif experiment == "precision":
        for v in ("preserved", "ranked"):
            out += [(f"a0__{v}", f"{r}__{v}") for r in ("parent", "diag", "top")]
            out += [(f"top__{v}", f"{r}__{v}") for r in ("parent", "diag")]
        out += [(f"{s}__preserved", f"{s}__ranked") for s in ("a0", "top", "diag", "parent")]
        out += [("a0__trajectory", "a0__preserved"), ("a0__preserved", "top__ranked")]
        out += [(m, "dense") for m in methods]
    elif experiment == "frames":
        out = [(f"{f}_a0", f"{f}_parent") for f in FRAMES]
        out += [("mra_a0", f"{f}_a0") for f in FRAMES if f != "mra"]
        out += [(m, "dense") for m in methods]
    else:
        usable = [m for m in methods if not m.startswith("random_0")]
        for a in ("a0", "top"):
            out += [(a, b) for b in usable if b not in (a, "dense") and (a, b) != ("top", "a0")]
        out += [(m, "dense") for m in usable]
    return [(a, b) for a, b in dict.fromkeys(out) if a in methods and b in methods and a != b]


# Tables


def evaluate_experiment(experiment, conditions, external):
    """summary, comparison, per-draw and per-position rows of one experiment."""
    summary, compare, per_draw, positions, cache = [], [], [], [], {}
    for c in conditions.values():
        rename(c["records"], external)
    for g in groups(experiment, conditions):
        draws = [[r for r in d if scorable(r)] for d in g["draws"]]
        head = dict(experiment=experiment, model=g["model"], context=g["context"], bits=g["bits"])
        domains = dict.fromkeys(r["domain"] for d in draws for r in d)
        for domain in domains:
            units, arms = stats.arrays(draws, domain)
            if not arms or not any(arms.values()):
                continue
            gold = {str(r["unit"]): r["gold"] for r in draws[0] if r["domain"] == domain}
            n = len(units)
            for method, values in arms.items():
                items = n if "score" in values else sum(len(gold[u]) for u in units)
                point = {k: float(v.mean()) for k, v in values.items()}
                if domain in stats.LANGUAGE and "nll" in point:
                    point["ppl"] = float(np.exp(point["nll"]))
                base = head | dict(condition=g["label"], domain=domain, method=method)
                summary += [
                    base | dict(metric=k, value=v, n_units=n, n_items=items)
                    for k, v in point.items()
                ]
                if len(draws) > 1:
                    per_draw += [
                        dict(condition=name, domain=domain, method=method, metric=k, value=each)
                        for k, v in values.items()
                        for name, each in zip(g["names"], v.mean(1).tolist())
                    ]
            for a, b in pairs(experiment, list(arms)):
                for metric in [m for m in arms[a] if m in arms[b]]:
                    shape = arms[a][metric].shape
                    idx = cache.setdefault(shape, stats.resample(*shape)) if n > 1 else None
                    for name, ppl in stats.contrasts(metric, domain):
                        got = stats.paired(arms[a][metric], arms[b][metric], ppl, idx)
                        compare.append(
                            head
                            | dict(domain=domain, method=a, reference=b, metric=name)
                            | {k: got[k] for k in ("delta", "lo95", "hi95", "p")}
                            | dict(
                                p_holm=None,
                                n_draws=got["n_draws"],
                                n_units=got["n_units"],
                                per_draw=json.dumps(got["per_draw"]),
                                analysis="exploratory",
                            )
                        )
            for i, q, method, count, correct in stats.position_quarters(
                draws, domain, g["context"]
            ):
                positions.append(
                    dict(
                        condition=g["names"][i],
                        domain=domain,
                        method=method,
                        quarter=q,
                        n=count,
                        correct=correct,
                        accuracy_pct=100 * correct / count if count else None,
                    )
                )
    adjust(experiment, compare)
    return summary, compare, per_draw, positions


def adjust(experiment, compare):
    primary = ("both", "a0", "diag", "accuracy_pp")
    family = {}
    for row in compare:
        key = tuple(row[k] for k in ("domain", "method", "reference", "metric"))
        if experiment == "ablations_confirm" and key == primary:
            row["analysis"], row["p_holm"] = "confirmatory", row["p"]
        elif is_ours(row["method"]):
            family.setdefault(row["metric"], []).append(row)
    for rows in family.values():
        for row, p in zip(rows, stats.holm([r["p"] for r in rows])):
            row["p_holm"] = p


def table_text(columns, rows):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=columns, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def main_rows(experiment, summary, compare):
    """Drop the secondary ablation arms from the top-level tables."""
    if experiment.startswith("ablations_"):
        keep = set(ABLATION_MAIN)
        summary = [r for r in summary if r["method"] in keep]
        compare = [r for r in compare if r["method"] in keep and r["reference"] in keep]
    return summary, compare


# README


def label(method):
    if method in METHODS:
        return METHODS[method][0]
    if "__" in method:
        base, variant = method.split("__", 1)
        return f"{label(base)}, {VARIANTS.get(variant, variant)}"
    frame, _, base = method.partition("_")
    if frame in FRAMES and base in METHODS:
        return f"{label(base)}, {FRAMES[frame]}"
    return method


def cell(values, dense, domain):
    if not values:
        return "–"
    if "score" in values:
        return f"{values['score']:.1f}"
    if "accuracy_pct" in values:
        return f"{values['accuracy_pct']:.2f}"
    if "ppl" not in values:
        return "–"
    text = f"{values['ppl']:.2f}"
    if dense and values is not dense and "nll" in dense:
        text += f" ({100 * np.expm1(values['nll'] - dense['nll']):+.2f}%)"
    return text


FORM = {
    "fixed": "Original",
    "jitter": "New positions",
    "wording": "New wording",
    "both": "Both changed",
}


def readme_table(experiment, summary):
    values, columns, methods = {}, {}, {}
    for r in summary:
        col = (r["model"], r["context"], r["bits"], r["domain"])
        columns[col] = None
        methods[r["method"]] = None
        values.setdefault((r["method"], col), {})[r["metric"]] = r["value"]
    if experiment.startswith("ablations_"):
        methods = {m: None for m in CORE if m in methods}
    methods = sorted(methods, key=lambda m: CORE.index(m) if m in CORE else len(CORE))
    points = len({c[:3] for c in columns}) > 1 and experiment == "sweep"
    headers = [
        (f"{c[1] // 1024}K/{c[2]} " if points else "")
        + FORM.get(c[3], c[3])
        + (" PPL" if c[3] in stats.LANGUAGE else "")
        for c in columns
    ]
    cells = [
        [cell(values.get((m, c)), values.get(("dense", c)), c[3]) for c in columns] for m in methods
    ]
    if experiment == "language":
        for col in list(columns):
            headers.append(f"{col[3]} agree %")
            for row, m in zip(cells, methods):
                got = values.get((m, col), {}).get("agree_pct")
                row.append("–" if got is None else f"{got:.2f}")
    if experiment == "ruler" and len(columns) == RULER_TASKS:
        headers.append("mean")
        for row, m in zip(cells, methods):
            scores = [values.get((m, c), {}).get("score") for c in columns]
            row.append("–" if None in scores else f"{np.mean(scores):.1f}")
    lines = ["| Method | " + " | ".join(headers) + " |", "|---|" + "---:|" * len(headers)]
    return lines + [f"| {label(m)} | " + " | ".join(r) + " |" for m, r in zip(methods, cells)]


def setup_line(experiment, summary, conditions):
    contexts = sorted({r["context"] for r in summary})
    bits = sorted({r["bits"] for r in summary})
    models = dict.fromkeys(r["model"] for r in summary)
    sizes = {}
    for r in summary:
        sizes.setdefault(r["domain"], r["n_units"])
    counts = {}
    for domain, n in sizes.items():
        counts.setdefault(n, []).append(domain)
    draws = max(r["condition"].count("+") + 1 for r in summary)
    text = (
        f"{EXPERIMENTS[experiment][3]} {', '.join(models)}; "
        f"{'/'.join(f'{c // 1024}K' for c in contexts)} context; "
        f"{'/'.join(map(str, bits))} bits; "
    )
    if draws > 1:
        kind = "basis fits" if experiment == "basis_fits" else "calibration draws"
        text += f"{draws} {kind} × "
    if len(counts) == 1:
        text += f"{next(iter(counts))} units per domain."
    else:
        each = (f"{n} ({', '.join(d)})" for n, d in counts.items())
        text += f"units per domain: {', '.join(each)}."
    short = sum(bool(r.get("dense_fallback")) for c in conditions.values() for r in c["records"])
    if short:
        text += f" {short} short inputs ran dense for every method."
    return text


def primary_line(compare):
    for r in compare:
        if r["analysis"] == "confirmatory" and r["lo95"] is not None:
            return (
                f"**Primary contrast** (MRA + A0 − Diagonal G, both changed): {r['delta']:+.2f} points, "
                f"95% CI {r['lo95']:.2f} to {r['hi95']:.2f}, p = {r['p']:.4f}."
            )
    return None


def check_lines(conditions):
    records = [r for c in conditions.values() for r in c["records"]]
    lines = ["| Check | Passed |", "|---|---|"]
    return lines + [f"| {r['unit']} | {'yes' if r.get('passed') else '**NO**'} |" for r in records]


def section(experiment, state, note, summary, compare, conditions):
    title, kind = EXPERIMENTS[experiment][:2]
    if state in ("pending", "withheld"):
        return [f"- {title}: {note}"]
    head = f"## {title} ({kind}{'; ' + note if note else ''})"
    link = f"[data](supplementary/{experiment}/)"
    if experiment == "correctness":
        return [head, f"{EXPERIMENTS[experiment][3]} {link}", *check_lines(conditions), ""]
    if not summary:
        return [head, f"No scorable units yet. {link}", ""]
    lines = [head, f"{setup_line(experiment, summary, conditions)} {link}"]
    lines += readme_table(experiment, summary)
    primary = primary_line(compare)
    return lines + (["", primary] if primary else []) + [""]


INTRO = [
    "# Results",
    "",
    "Cells are accuracy (%), perplexity (change vs dense) or benchmark score (0–100). Bits are "
    "stored bits per old key per KV head. Lookup forms: *Original* is the paper's format; the "
    "others change the target positions, the question wording, or both.",
    "",
    "- [summary.csv](summary.csv): every number. [methods.csv](methods.csv): method definitions.",
    "- [comparisons.csv](comparisons.csv): paired differences, 95% bootstrap intervals, "
    "Holm-adjusted p-values.",
    "- Filter with `python results/query.py --experiment ruler --method top --metric score`.",
    "- [supplementary/](supplementary/): raw outputs, logs and secondary tables.",
    "",
]


def method_rows(summary, loaded, external):
    bits = {}
    ordered = sorted(loaded, key=lambda e: e != "baselines")
    for experiment in ordered:
        for c in loaded[experiment].values():
            config = c["config"]
            if (config.get("ctx") or config.get("context") or 16384) != 16384:
                continue
            for key in ("methods", "bits"):
                if isinstance(config.get(key), dict):
                    for name, v in config[key].items():
                        v = v.get("bits") if isinstance(v, dict) else v
                        name = external if name == "external" and external else name
                        if isinstance(v, (int, float)):
                            bits.setdefault(name, v)
    for name in dict.fromkeys([*CORE, *(r["method"] for r in summary)]):
        base = re.sub(r"__.*$", "", name)
        base = base.split("_", 1)[1] if base.split("_")[0] in FRAMES and "_" in base else base
        known = METHODS.get(name) or METHODS.get(base)
        _, text, fixed, kind, source = known or (name, "", None, "", "")
        if name != base:
            text = f"{text} ({label(name)})"
        value = fixed if fixed is not None else bits.get(name)
        yield dict(
            method=name,
            description=text,
            bits=None if value is None else round(value, 2),
            type=kind,
            source=source,
        )


def build(out):
    sup = out / "supplementary"
    loaded = {e: load_experiment(sup / e) for e in EXPERIMENTS}
    selected = load_json(sup / "baselines/main/selected.json").get("name")
    summary, compare, sections = [], [], {}
    for experiment, conditions in loaded.items():
        state, note = status(experiment, conditions)
        external = selected
        for c in conditions.values():
            external = external or c["config"].get("external")
        rows, diffs = [], []
        if conditions and state != "withheld":
            rows, diffs, per_draw, positions = evaluate_experiment(experiment, conditions, external)
            secondary = dict(
                all_arms=(SUMMARY.split(), rows),
                all_comparisons=(COMPARE.split(), diffs),
                per_draw=("condition domain method metric value".split(), per_draw),
                per_position=(
                    "condition domain method quarter n correct accuracy_pct".split(),
                    positions,
                ),
            )
            for name, (columns, data) in secondary.items():
                if data:
                    write(sup / experiment / f"{name}.csv", table_text(columns, data))
            rows, diffs = main_rows(experiment, rows, diffs)
        summary += rows
        compare += diffs
        sections[experiment] = section(experiment, state, note, rows, diffs, conditions)
    for experiment in [None, *COLLAPSE]:
        if experiment and len(sections[experiment]) > 2:
            title = EXPERIMENTS[experiment][0]
            write(sup / experiment / "table.md", "\n".join(sections[experiment]) + "\n")
            kind = EXPERIMENTS[experiment][1]
            sections[experiment] = [
                f"## {title} ({kind}): [table](supplementary/{experiment}/table.md)",
                "",
            ]
        waiting = [line for s in sections.values() if len(s) == 1 for line in s]
        lines = INTRO + [line for s in sections.values() if len(s) > 1 for line in s]
        lines += ["## Not finished yet", *waiting] if waiting else []
        if len(lines) <= README_LINES + 1:
            break
    write(out / "README.md", "\n".join(lines).rstrip() + "\n")
    write(out / "summary.csv", table_text(SUMMARY.split(), summary))
    write(out / "comparisons.csv", table_text(COMPARE.split(), compare))
    columns = "method description bits type source".split()
    methods = method_rows(summary, loaded, selected)
    write(out / "methods.csv", table_text(columns, methods))
    write(out / "query.py", QUERY)


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--runs", type=Path, default=Path("runs"))
    a.add_argument("--ablations", type=Path, help="folder of ablation stages (smoke, pilot, ...)")
    a.add_argument("--out", type=Path, default=Path("results"))
    a.add_argument("--check-only", action="store_true", help="only run the round-trip check")
    o = a.parse_args(argv)
    sup = o.out / "supplementary"
    files = [f for s, t in discover(o.runs, o.ablations) for f in raw_files(s, t)]
    if not o.check_only:
        ingest(files, sup)
    print(f"Round-trip check passed for {check(files, sup)} raw files.")
    if not o.check_only:
        build(o.out)
        print("Wrote", o.out / "README.md")


if __name__ == "__main__":
    main()
