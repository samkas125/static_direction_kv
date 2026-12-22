# Results

Cells are accuracy (%), perplexity (change vs dense) or benchmark score (0–100). Bits are stored bits per old key per KV head. Lookup forms: *Original* is the paper's format; the others change the target positions, the question wording, or both.

- [summary.csv](summary.csv): every number. [methods.csv](methods.csv): method definitions.
- [comparisons.csv](comparisons.csv): paired differences, 95% bootstrap intervals, Holm-adjusted p-values.
- Filter with `python results/query.py --experiment ruler --method top --metric score`.
- [supplementary/](supplementary/): raw outputs, logs and secondary tables.

## Ablation confirmation (confirmatory primary contrast; all else exploratory)
Exact lookup in fresh catalogs, prose and code. Qwen3-4B-Base; 16K context; 384 bits; 5 calibration draws × units per domain: 128 (fixed, both), 8 (prose, code). [data](supplementary/ablations_confirm/)
| Method | Original | Both changed | prose PPL | code PPL |
|---|---:|---:|---:|---:|
| Dense | 90.36 | 74.51 | 7.56 | 1.79 |
| MRA | 87.26 | 74.05 | 7.59 (+0.35%) | 1.80 (+0.96%) |
| MRA + A0 | 88.82 | 75.50 | 7.59 (+0.40%) | 1.81 (+1.19%) |
| Diagonal G | 88.26 | 75.12 | 7.57 (+0.12%) | 1.81 (+1.06%) |
| Top-r | 88.87 | 77.16 | 7.58 (+0.26%) | 1.81 (+1.10%) |

**Primary contrast** (MRA + A0 − Diagonal G, both changed): +0.38 points, 95% CI -0.72 to 1.38, p = 0.4736.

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

## External baselines (exploratory)
Lookup in fresh catalogs. Qwen3-4B-Base; 16K context; 384 bits; 64 units per domain. [data](supplementary/baselines/)
| Method | Original | Both changed |
|---|---:|---:|
| Dense | 90.48 | 71.78 |
| MRA | 87.26 | 73.34 |
| MRA + A0 | 88.67 | 74.95 |
| Diagonal G | 87.50 | 74.27 |
| Top-r | 88.77 | 75.73 |
| KIVI 2-bit | 68.31 | 52.78 |
| KIVI 3-bit (adapted) | 86.96 | 69.82 |
| KIVI 4-bit | 90.04 | 71.34 |
| KQ-SVD | 9.96 | 2.20 |
| KQ-SVD quantised (adapted) | 86.23 | 64.70 |
| GRACE 24ch | 7.52 | 2.73 |
| GRACE 51ch | 65.19 | 48.73 |
| GRACE quantised (adapted) | 86.82 | 70.41 |
| ThinK 24ch | 7.37 | 2.49 |
| ThinK quantised (adapted) | 86.23 | 70.26 |
| Channel 4-bit | 89.31 | 70.95 |

## Second model family (exploratory)
Lookup, language and four RULER tasks. Llama-3.1-8B; 16K context; 384 bits; 2 calibration draws × units per domain: 64 (both), 8 (prose, code), 50 (niah_multikey_1, vt, cwe, qa_1). [data](supplementary/second_model/)
| Method | Both changed | prose PPL | code PPL | niah_multikey_1 | vt | cwe | qa_1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dense | 83.06 | 5.27 | 2.49 | 98.0 | 98.8 | 91.8 | 60.0 |
| MRA | 60.89 | 5.34 (+1.40%) | 2.52 (+1.27%) | 98.0 | 99.2 | 89.0 | 60.0 |
| MRA + A0 | 61.33 | 5.34 (+1.38%) | 2.52 (+1.12%) | 98.0 | 99.6 | 89.6 | 60.0 |
| Diagonal G | 60.40 | 5.34 (+1.32%) | 2.52 (+1.14%) | 98.0 | 99.6 | 88.0 | 60.0 |
| Top-r | 62.77 | 5.34 (+1.41%) | 2.52 (+1.17%) | 98.0 | 99.2 | 89.2 | 58.0 |

## Context and bit budget sweep (exploratory)
Columns are context/bits. Qwen3-4B-Base; 8K/16K/32K context; 256/384/512 bits; 32 units per domain. [data](supplementary/sweep/)
| Method | 16K/256 Both changed | 16K/512 Both changed | 32K/384 Both changed | 8K/384 Both changed |
|---|---:|---:|---:|---:|
| Dense | 72.36 | 72.36 | 28.52 | 92.87 |
| MRA | 67.29 | 72.36 | 27.25 | 91.50 |
| MRA + A0 | 68.16 | 73.05 | 29.69 | 92.09 |
| Top-r | 68.55 | 74.12 | 28.61 | 92.09 |
| KIVI 2-bit | 50.20 | – | 21.48 | 77.54 |
| KIVI 3-bit (adapted) | – | 68.85 | – | – |

## Rotary frame ablation (exploratory)
One basis fit. Qwen3-4B-Base; 16K context; 384 bits; 64 units per domain. [data](supplementary/frames/)
| Method | Both changed |
|---|---:|
| Dense | 73.39 |
| MRA, global frame | 68.60 |
| MRA + A0, global frame | 69.38 |
| MRA, uniform-512 frame | 68.36 |
| MRA + A0, uniform-512 frame | 70.02 |
| MRA, uniform-2048 frame | 68.02 |
| MRA + A0, uniform-2048 frame | 66.02 |
| MRA, multirate frame | 74.41 |
| MRA + A0, multirate frame | 76.37 |
| MRA, shuffled multirate frame | 66.31 |
| MRA + A0, shuffled multirate frame | 68.75 |

## Independent basis fits (exploratory): [table](supplementary/basis_fits/table.md)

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

## Ablation pilot (exploratory): [table](supplementary/ablations_pilot/table.md)

## Not finished yet
- RULER subset: pending
- LongBench subset: pending
- Language quality: pending
