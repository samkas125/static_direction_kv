# Frame ablation

`python experiments/frames/run.py --root runs` (add `--limit 2` for a GPU smoke test).

Parent and a0 under `global`, `uniform512`, `uniform2048`, `mra` and `shuffled` (mra intervals
permuted over pairs, seed 2026), e.g. `global_parent`. Same slot plan, fit tokens, draw-0
calibration and 16K fitting horizon. 64 `both` catalogs (seeds 410000+).
`costs.json` holds stored bits and modeled MACs per old key.
