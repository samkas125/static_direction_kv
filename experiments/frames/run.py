"""Rotary frame ablation: parent and a0 under five frame layouts, one fit and calibration draw."""

import torch as t

from static_direction_kv import engine
from static_direction_kv.evaluation import table_cost
from static_direction_kv.runs import freeze

SEED0, CATALOGS = 410000, 64
FRAMES = ("global", "uniform512", "uniform2048", "mra", "shuffled")


def costs(methods, cut):
    """Modeled score MACs per old key and query head, averaged over layers."""
    out = {}
    for name, m in methods.items():
        pairs = [table_cost(c.w.cpu(), c.alloc.shape[1], cut) for c in m.bank]
        nominal, padded = (sum(v) / len(pairs) / (cut - 8) for v in zip(*pairs))
        out[name] = dict(bits=m.bits, macs_nominal=nominal, macs_padded=padded)
    return out


@t.inference_mode()
def main(argv=None):
    o = engine.script_parser(__doc__).parse_args(argv)
    model = engine.script_setup(o)
    cut = engine.cut_for(16384)
    basis = engine.prepare_basis(model, frames=FRAMES, cache=o.root / "cache")
    methods = {}
    for frame in FRAMES:
        built, _ = engine.maps_from_basis(model, basis[frame], ("parent", "a0"))
        methods.update({f"{frame}_{n}": m for n, m in built.items()})
    config = engine.script_config(
        o, seeds=[SEED0, CATALOGS], methods=list(methods), cut=cut, draw=0
    )
    run = engine.Run(o.root, engine.experiment_name(o, "frames"), "main", config)
    freeze(run.path / "costs.json", costs(methods, cut))
    units = engine.catalog_units(model.tokenizer, o, SEED0, CATALOGS)
    run.units(units, lambda case: engine.evaluate(model, case, methods, cut))
    run.complete()


if __name__ == "__main__":
    main()
