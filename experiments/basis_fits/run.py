"""Independent basis fits under a common calibration draw."""

import torch as t

from static_direction_kv import engine
from static_direction_kv.runs import freeze

SEED0, CATALOGS = 420000, 32
# Token offsets of the 2048-token fit windows: beyond the original fit (0), the calibration span
# (4096..20480) and the windows of --vary-fit draws (20480..28672).
OFFSETS = {"fit1": 28672, "fit2": 30720, "fit3": 32768}


@t.inference_mode()
def main(argv=None):
    o = engine.script_parser(__doc__).parse_args(argv)
    model = engine.script_setup(o)
    cut = engine.cut_for(16384)
    # Fails before any model pass if a window does not exist.
    fits = {name: engine.default_fit_ids(model, off) for name, off in OFFSETS.items()}
    cases = engine.calibration_inputs(model)
    units = engine.catalog_units(model.tokenizer, o, SEED0, CATALOGS)
    for name, fit_ids in fits.items():
        basis = engine.prepare_basis(model, fit_ids=fit_ids, cache=o.root / "cache", cases=cases)
        methods, axes = engine.maps_from_basis(model, basis["mra"])
        config = engine.script_config(
            o, seeds=[SEED0, CATALOGS], offset=OFFSETS[name], methods=list(methods), cut=cut, draw=0
        )
        run = engine.Run(o.root, engine.experiment_name(o, "basis_fits"), name, config)
        freeze(run.path / "maps.json", {n: [x.tolist() for x in v] for n, v in axes.items()})
        run.units(units, lambda case: engine.evaluate(model, case, methods, cut))
        run.complete()


if __name__ == "__main__":
    main()
