# A1 numerical checks

`python experiments/correctness/run.py --root runs` (needs `transformers>=4.51`; exits nonzero on failure).
Units: `runs/correctness/main/units/`. A finished check is not rerun; use a fresh root after a fix.

| check | pass criterion |
|---|---|
| dense_logits vs HF, FP32 (2048-token prompts) | per prompt: top-1 agreement >= 0.99 and mean KL < 1e-3 |
| dense_logits, BF16 (all prompts) | mean KL to FP32 HF at most 1.5 times that of HF's own BF16 |
| full_rank (128 directions, no quantisation) | relative Frobenius error of keys and scores < 1e-3, all layers |
| packed_parent, packed_a0, rotary_frames | FP32 relative error < 5e-4, FP64 within 1e-9 |
| bit_storage | a0 old keys = 219303936 bytes, exact pack/unpack round trip |
| decoding (dense vs HF, a0 vs `model.decode`) | 64 equal tokens, or reference top-2 margin < 0.25 at first split |

The first run compared BF16 with BF16 and missed the 0.99 limit (0.982 to 0.987 on WikiText, 0.852 on the 16K catalog). FP32
showed that this was rounding: agreement was at least 0.9995 and our BF16 was closer to FP32 than HF's.
Both are kept in `results/supplementary/correctness/first_run_bf16/`.
