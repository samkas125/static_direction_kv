## Ablation pilot (exploratory)
Exact lookup, prose and code. Qwen3-4B-Base; 16K context; 384 bits; 3 calibration draws × units per domain: 16 (fixed, jitter, wording, both), 4 (prose, code). [data](supplementary/ablations_pilot/)
| Method | Original | New positions | New wording | Both changed | prose PPL | code PPL |
|---|---:|---:|---:|---:|---:|---:|
| Dense | 87.70 | 92.58 | 75.00 | 75.78 | 6.26 | 2.06 |
| MRA | 83.20 | 90.62 | 71.29 | 76.37 | 6.25 (-0.22%) | 2.09 (+1.24%) |
| MRA + A0 | 84.77 | 90.56 | 74.22 | 78.06 | 6.25 (-0.22%) | 2.09 (+1.38%) |
| Diagonal G | 84.57 | 90.17 | 72.79 | 76.56 | 6.25 (-0.27%) | 2.09 (+1.43%) |
| Top-r | 84.38 | 90.49 | 74.22 | 79.82 | 6.23 (-0.50%) | 2.09 (+1.21%) |

