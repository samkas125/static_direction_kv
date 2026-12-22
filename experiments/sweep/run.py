"""Context length and bit budget sweep with one calibration configuration.

The basis fit horizon equals the context; calibration draw 0 inputs are regenerated at it. The
512-bit slot plan widens each layer's 384-bit plan by 16 directions and 128 bits (our
extrapolation); the 256-bit plan is the archived adaptive allocation.
"""

import torch as t

from static_direction_kv import engine

SEED0, CATALOGS = 440000, 32
POINTS = {
    "ctx8192_b384": (8192, 384),
    "ctx16384_b256": (16384, 256),
    "ctx16384_b512": (16384, 512),
    "ctx32768_b384": (32768, 384),
}
NAMES = ("parent", "a0", "top")


@t.inference_mode()
def main(argv=None):
    a = engine.script_parser(__doc__)
    a.add_argument("--points", nargs="+", default=list(POINTS), choices=list(POINTS))
    o = a.parse_args(argv)
    from static_direction_kv.baselines import quant_baseline

    model = engine.script_setup(o)
    for point in o.points:
        ctx, bits = POINTS[point]
        cut = engine.cut_for(ctx)
        basis = engine.prepare_basis(model, ctx=ctx, cache=o.root / "cache")["mra"]
        methods, axes = engine.maps_from_basis(model, basis, NAMES, bits)
        quant = quant_baseline(bits)
        methods[quant.name] = quant
        config = engine.script_config(
            o,
            seeds=[SEED0, CATALOGS],
            ctx=ctx,
            bits=bits,
            cut=cut,
            draw=0,
            methods={n: m.bits for n, m in methods.items()},
        )
        run = engine.Run(o.root, engine.experiment_name(o, "sweep"), point, config)
        units = engine.catalog_units(model.tokenizer, o, SEED0, CATALOGS, ctx)
        run.units(units, lambda case: engine.evaluate(model, case, methods, cut))
        run.complete()


if __name__ == "__main__":
    main()
