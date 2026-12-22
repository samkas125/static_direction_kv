# Context and budget sweep

`python experiments/sweep/run.py --root runs` (add `--limit 2` for a GPU smoke test).

Conditions `ctx8192_b384`, `ctx16384_b256`, `ctx16384_b512`, `ctx32768_b384` (select with
`--points`). Methods dense, parent, a0, top and `baselines.quant_baseline(bits)`.
Fit horizon = context; at 32768 the global mra interval is 32768. The 512-bit plan (+16
directions, +128 bits per layer) is our extrapolation. 32 `both` catalogs (seeds 440000+).
