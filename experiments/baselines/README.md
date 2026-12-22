# External baselines

Question: how do published key-cache compression methods compare with our 384-bit maps?
Keys only. Values stay dense, as do positions 0..7 and everything from `cut` (15872) on.

```
python experiments/baselines/run.py --root runs            # GPU
python experiments/baselines/run.py --root runs --limit 2  # smoke, writes runs/smoke_baselines
```

Condition `main`: 64 catalogs, seeds 430000..430063, in each of the forms `fixed` and `both`, at
16K. Methods: dense, parent, a0, diag, top (draw 0), channel4, and the baselines below.
`config.json` records each method's stored bits, label and source.

## Selection rule (fixed before any result)

Among the external methods (KIVI, KQ-SVD, GRACE, ThinK and their variants; not channel4) whose
stored bits, metadata included, are at most 448, the one with the highest accuracy on `both`
becomes the external baseline for RULER, LongBench, the language runs and the second model. Ties
go to fewer bits. It is written to `runs/baselines/main/selected.json`.

By this rule kivi3 (about 512 bits), kivi4 (640) and grace_51 (816) are reported but not eligible.

## Methods

Bits are per compressed key per KV head at cut 15872.

| Name | Bits | Label | What it is |
|---|---|---|---|
| kivi2 / kivi3 / kivi4 | 384.1 / 512.1 / 640.1 | kivi3 adapted, others faithful | per-channel min-max in groups of 32, BF16 scale and zero |
| kq_svd | 384 | faithful, rank by budget | 24 BF16 coefficients per key |
| kq_svd_q | 384 | adapted | KQ-SVD directions, our scalar quantiser and slot plan |
| grace_24 | 384.0 | faithful, no clamp | 24 BF16 channels per head, chosen per prompt |
| grace_51 | 816.0 | faithful, no clamp | the paper's 60% pruning |
| grace_q | 384.0 | adapted | GRACE selection at widths 64/80/96, quantised |
| think_24 / think_q | 384.0 | faithful / adapted | as above with ThinK's diagonal ranking |
| channel4 | 576.0 | repository reference | 4-bit min-max in groups of 64 |

Deviations and assumptions are listed in `src/static_direction_kv/baselines.py`. The main ones:
GRACE publishes neither its observation window (32 is used, from ThinK) nor its clamp bounds (no
clamp). GRACE and ThinK select channels from the end of the catalog prefix, before the question,
because the cache is compressed once and shared by all questions.
