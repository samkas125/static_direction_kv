"""External baselines against our 384-bit maps on fresh catalogs. See README.md in this folder."""

import json
from pathlib import Path

import torch as t

from static_direction_kv import baselines, engine
from static_direction_kv.runs import atomic

STUDY = Path(__file__).resolve().parent
SEED, COUNT, FORMS = 430000, 64, ("fixed", "both")
CTX = 16384
OURS = ("parent", "a0", "diag", "top")


def method_table(methods, width=128):
    table = {"dense": dict(bits=16 * width, label="reference", source="uncompressed BF16 keys")}
    for name, method in methods.items():
        label, source = baselines.LABELS.get(
            name, ("ours", f"engine.standard_methods draw 0, {name}")
        )
        table[name] = dict(bits=method.bits, label=label, source=source)
    return table


def accuracies(raw, domain="both"):
    hits = {}
    for path in sorted(raw.glob("*.json")):
        row = json.loads(path.read_text())
        if row["domain"] == domain:
            for name, result in row["results"].items():
                hits.setdefault(name, []).extend(result["correct"])
    return {name: sum(v) / len(v) for name, v in hits.items()}


def write_selected(run, table):
    accuracy = accuracies(run.raw)
    if not accuracy:  # a short smoke run holds no `both` unit
        return None
    bits = {name: row["bits"] for name, row in table.items()}
    name = baselines.select_external(accuracy, bits)
    record = dict(
        name=name,
        rule="highest accuracy on both among external methods with <= 448 bits; ties: fewer bits",
        accuracy_both={n: accuracy[n] for n in baselines.EXTERNAL if n in accuracy},
        bits={n: bits[n] for n in baselines.EXTERNAL if n in bits},
    )
    atomic(run.path / "selected.json", json.dumps(record, indent=2) + "\n")
    return name


@t.inference_mode()
def main():
    o = engine.script_parser(__doc__).parse_args()
    model = engine.script_setup(o)
    cache = o.root / "cache"
    cut = engine.cut_for(CTX)
    methods = engine.standard_methods(model, draw=0, names=OURS, ctx=CTX, cache=cache)
    methods |= baselines.make_all(model, ctx=CTX, cache=cache)
    table = method_table(methods, model.width)
    config = engine.script_config(
        o, ctx=CTX, cut=cut, draw=0, seeds=[SEED, SEED + COUNT - 1], forms=FORMS, methods=table
    )
    experiment = engine.experiment_name(o, "baselines")
    run = engine.Run(o.root, experiment, "main", config, study=STUDY)
    units = [
        unit
        for form in FORMS
        for unit in engine.catalog_units(model.tokenizer, o, SEED, COUNT, CTX, form)
    ][: o.limit]
    run.units(units, lambda case: engine.evaluate(model, case, methods, cut))
    print("External baseline:", write_selected(run, table), flush=True)
    run.complete()


if __name__ == "__main__":
    main()
