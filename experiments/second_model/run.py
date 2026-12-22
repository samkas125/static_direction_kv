"""Direction selection on a second model family. See README.md."""

import json
import sys
from pathlib import Path

import torch as t
from tokenizers import Tokenizer

from static_direction_kv import engine
from static_direction_kv.corpora import wiki_text
from static_direction_kv.hf_check import forward_check
from static_direction_kv.runs import atomic, source_hashes
from static_direction_kv.second_model import (
    BITS,
    CTX,
    DRAW_SEEDS,
    MODEL_DIR,
    PLAN,
    Plain,
    calibration,
    catalog,
    colours,
    documents,
    second_model_methods,
    window,
)

__all__ = ["second_model_methods"]
STUDY = Path(__file__).resolve().parent
SEED = 450000
CATALOGS = 64


def check_prompts(path):
    """Two 2048-token WikiText windows and one 16K catalog with its first question."""
    tok = Tokenizer.from_file(str(path / "tokenizer.json"))
    bos = json.loads((path / "config.json").read_text())["bos_token_id"]
    val = Plain(tok).ids(wiki_text("validation"))
    prompts = [t.tensor(window(bos, val[8192 + i * 2047 :], 2048)) for i in range(2)]
    p, x = catalog(tok, bos, engine.SMOKE_SEED, "both")[:2]
    return dict(zip(("wiki0", "wiki1", "catalog16k"), [*prompts, t.cat((p, x[0]))]))


@t.inference_mode()
def check(o, record, config):
    """Run the numerical validation unless an identical one already passed. Returns the model."""
    key = dict(input_files=config["input_files"], source=source_hashes(STUDY))
    old = json.loads(record.read_text()) if record.exists() else {}
    if not o.check and old.get("passed") and all(old.get(k) == v for k, v in key.items()):
        return engine.script_setup(o)
    prompts = check_prompts(o.model)
    passed, rows = forward_check(o.model, prompts, o.device)
    result = dict(passed=passed, prompts=rows)
    record.parent.mkdir(parents=True, exist_ok=True)
    atomic(record, json.dumps(dict(**key, **result), indent=2))
    print(json.dumps(result), flush=True)
    if not result["passed"]:
        sys.exit("Numerical validation against Hugging Face failed. Not running.")
    return engine.script_setup(o)


def evaluation_units(model, limit):
    start = SEED if limit is None else engine.SMOKE_SEED
    count = CATALOGS if limit is None else min(CATALOGS, limit)
    bos = model.conf["bos_token_id"]
    units = [
        ("both", str(s), catalog(model.tokenizer, bos, s)) for s in range(start, start + count)
    ]
    if limit is None or limit > count:
        units += documents(model, "prose") + documents(model, "code")
    return units[:limit]


@t.inference_mode()
def main():
    a = engine.script_parser(__doc__)
    a.set_defaults(model=MODEL_DIR)
    a.add_argument("--check", action="store_true", help="Only validate against Hugging Face")
    a.add_argument("--draw", type=int, choices=(0, 1), help="Run one calibration draw")
    o = a.parse_args()
    name = engine.experiment_name(o, "second_model")
    config = engine.script_config(o)
    model = check(o, o.root / name / "check.json", config)
    if o.check:
        return
    choice = o.model / "choice.json"
    units = evaluation_units(model, o.limit)
    labels = colours(model.tokenizer)[0]
    for draw in (0, 1) if o.draw is None else (o.draw,):
        inputs = calibration(model, draw)
        run = engine.Run(
            o.root,
            name,
            f"draw{draw}",
            dict(
                **config,
                choice=json.loads(choice.read_text()) if choice.exists() else None,
                colours=labels,
                calibration_seeds=DRAW_SEEDS[draw],
                evaluation_seed=SEED if o.limit is None else engine.SMOKE_SEED,
                context=CTX,
                bits=BITS,
                slot_plan=f"uniform (width, bits) {PLAN} in every layer, per-head bits from "
                "Codec.build (no archived plan for this model)",
                cut={"both": engine.cut_for(CTX), "prose": "cut_for(prefix)", "code": "same"},
            ),
            study=STUDY,
        )
        methods = second_model_methods(model, draw, o.root / name / "cache", inputs)

        def score(case):
            # Language prefixes are 1024 tokens short of 16K: keep their last 512 dense too.
            ctx = CTX if case[3] is not None else len(case[0])
            return engine.evaluate(model, case, methods, engine.cut_for(ctx))

        run.units(units, score)
        run.complete()


if __name__ == "__main__":
    main()
