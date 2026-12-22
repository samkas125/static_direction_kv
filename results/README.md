# Results

Cells are accuracy (%), perplexity (change vs dense) or benchmark score (0–100). Bits are stored bits per old key per KV head. Lookup forms: *Original* is the paper's format; the others change the target positions, the question wording, or both.

- [summary.csv](summary.csv): every number. [methods.csv](methods.csv): method definitions.
- [comparisons.csv](comparisons.csv): paired differences, 95% bootstrap intervals, Holm-adjusted p-values.
- Filter with `python results/query.py --experiment ruler --method top --metric score`.
- [supplementary/](supplementary/): raw outputs, logs and secondary tables.

## Direction selection vs precision assignment (exploratory)
Each direction set with preserved and energy-ranked bit assignment. Qwen3-4B-Base; 16K context; 384 bits; 3 calibration draws × units per domain: 64 (both), 4 (prose, code). [data](supplementary/precision/)
| Method | Both changed | prose PPL | code PPL |
|---|---:|---:|---:|
| Dense | 73.93 | 6.26 | 2.06 |
| MRA + A0, trajectory bits | 76.17 | 6.25 (-0.25%) | 2.09 (+1.45%) |
| MRA, preserved bits | 74.51 | 6.26 (-0.05%) | 2.09 (+1.30%) |
| MRA, ranked bits | 74.06 | 6.25 (-0.21%) | 2.09 (+1.20%) |
| MRA + A0, preserved bits | 75.88 | 6.25 (-0.13%) | 2.09 (+1.34%) |
| MRA + A0, ranked bits | 75.98 | 6.25 (-0.17%) | 2.09 (+1.32%) |
| Diagonal G, preserved bits | 75.28 | 6.25 (-0.17%) | 2.09 (+1.28%) |
| Diagonal G, ranked bits | 75.57 | 6.25 (-0.21%) | 2.09 (+1.39%) |
| Top-r, preserved bits | 76.95 | 6.26 (-0.09%) | 2.09 (+1.42%) |
| Top-r, ranked bits | 76.99 | 6.25 (-0.21%) | 2.09 (+1.29%) |

## Numerical checks (validation)
Real-model checks. [data](supplementary/correctness/)
| Check | Passed |
|---|---|
| dense_logits | yes |
| full_rank | yes |
| packed_parent | yes |
| packed_a0 | yes |
| rotary_frames | yes |
| bit_storage | yes |
| decoding | yes |

## Ablation pilot (exploratory)
Exact lookup, prose and code. Qwen3-4B-Base; 16K context; 384 bits; 3 calibration draws × units per domain: 16 (fixed, jitter, wording, both), 4 (prose, code). [data](supplementary/ablations_pilot/)
| Method | Original | New positions | New wording | Both changed | prose PPL | code PPL |
|---|---:|---:|---:|---:|---:|---:|
| Dense | 87.70 | 92.58 | 75.00 | 75.78 | 6.26 | 2.06 |
| MRA | 83.20 | 90.62 | 71.29 | 76.37 | 6.25 (-0.22%) | 2.09 (+1.24%) |
| MRA + A0 | 84.77 | 90.56 | 74.22 | 78.06 | 6.25 (-0.22%) | 2.09 (+1.38%) |
| Diagonal G | 84.57 | 90.17 | 72.79 | 76.56 | 6.25 (-0.27%) | 2.09 (+1.43%) |
| Top-r | 84.38 | 90.49 | 74.22 | 79.82 | 6.23 (-0.50%) | 2.09 (+1.21%) |

## Not finished yet
- Ablation confirmation: pending: 4 of 5 draws complete; results are withheld until all planned draws finish
- External baselines: pending
- RULER subset: pending
- LongBench subset: pending
- Language quality: pending
- Second model family: pending
- Context and bit budget sweep: pending
- Rotary frame ablation: pending
- Independent basis fits: pending
