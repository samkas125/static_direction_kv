"""Direction selection versus precision assignment over three calibration draws.

Each method keeps its set of directions per layer and head; only the pairing of directions with
the parent's slot bit depths changes.
"""

import torch as t

from static_direction_kv import engine
from static_direction_kv.panels import prepare
from static_direction_kv.runs import freeze

SEED0, CATALOGS, DOCS = 400000, 64, 4
SETS = ("parent", "a0", "diag", "top")


def _by_energy(ids, energy):
    """Directions of each row, largest energy first, ties by direction index."""
    ids = ids.sort(-1).values
    order = t.argsort(energy.gather(-1, ids), dim=-1, descending=True, stable=True)
    return ids.gather(-1, order)


def ranked(ids, bits, energy):
    """The whole set by descending energy into slots by descending bits."""
    slots = t.argsort(bits, dim=1, descending=True, stable=True)
    return t.empty_like(ids).scatter_(1, slots, _by_energy(ids, energy))


def preserved(ids, bits, energy):
    """Fitted directions (< rank) keep their slot; incoming ones fill vacated slots by energy."""
    rank = ids.size(1)
    out = ids.clone()
    for g, row in enumerate(ids):
        kept, incoming = row[row < rank], row[row >= rank]
        free = t.ones(rank, dtype=t.bool)
        free[kept] = False
        vacated = free.nonzero().flatten()
        vacated = vacated[t.argsort(bits[g, vacated], descending=True, stable=True)]
        out[g, kept] = kept
        out[g, vacated] = _by_energy(incoming, energy[g])
    return out


def assignments(axes, slots, energy):
    """{method: axes per layer} and how far a0's trajectory slots are from the standard ones."""
    out = {"a0__trajectory": axes["a0"]}
    for name in SETS:
        for label, rule in (("preserved", preserved), ("ranked", ranked)):
            out[f"{name}__{label}"] = [
                rule(ids, t.as_tensor(bits), e) for ids, bits, e in zip(axes[name], slots, energy)
            ]
    changed = [a != b for a, b in zip(out["a0__trajectory"], out["a0__preserved"])]
    stats = dict(
        slots_differ=sum(int(c.sum()) for c in changed),
        slots_total=sum(c.numel() for c in changed),
        heads_differ=sum(int(c.any(1).sum()) for c in changed),
        heads_total=sum(len(c) for c in changed),
        incoming=sum(int((a >= a.size(1)).sum()) for a in axes["a0"]),
    )
    return out, stats


@t.inference_mode()
def main(argv=None):
    a = engine.script_parser(__doc__)
    a.add_argument("--draws", type=int, nargs="+", default=[0, 1, 2], choices=[0, 1, 2])
    o = a.parse_args(argv)
    model = engine.script_setup(o)
    cut = engine.cut_for(16384)
    catalogs = engine.catalog_units(model.tokenizer, o, SEED0, CATALOGS)
    # The language diagnostic depends only on stage and docs, so it is shared by all draws.
    units = (catalogs + prepare(model, 0, "pilot", DOCS, False)[2])[: o.limit]
    for draw in o.draws:
        w, params, moments = engine.prepare_basis(model, draw=draw, cache=o.root / "cache")["mra"]
        slots = engine.slot_plan(model, w, params)
        axes = engine.select(moments, slots, SETS)
        energy = [m[0].diagonal(dim1=-2, dim2=-1).cpu() for m in moments]
        maps, stats = assignments(axes, slots, energy)
        methods = {
            n: engine.CodecMethod(n, engine.build_bank(params, w, slots, v, theta=model.theta))
            for n, v in maps.items()
        }
        config = engine.script_config(
            o, draw=draw, seeds=[SEED0, CATALOGS], docs=DOCS, methods=sorted(methods), cut=cut
        )
        run = engine.Run(o.root, engine.experiment_name(o, "precision"), f"draw{draw}", config)
        freeze(run.path / "a0_slots.json", stats)
        listed = {n: [x.tolist() for x in v] for n, v in maps.items()}
        freeze(run.path / "maps.json", dict(axes=listed, slots=slots))
        run.units(units, lambda case: engine.evaluate(model, case, methods, cut))
        run.complete()


if __name__ == "__main__":
    main()
