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

## RULER subset (exploratory)
Official scorers, score 0-100. Qwen3-4B-Base; 16K context; 384 bits; 100 units per domain. [data](supplementary/ruler/)
| Method | niah_single_1 | niah_multikey_1 | niah_multivalue | niah_multiquery | vt | cwe | fwe | qa_1 | mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dense | 100.0 | 95.0 | 92.0 | 95.0 | 98.2 | 73.2 | 99.3 | 66.0 | 89.8 |
| MRA | 100.0 | 96.0 | 87.2 | 96.0 | 97.4 | 74.4 | 98.0 | 67.0 | 89.5 |
| MRA + A0 | 100.0 | 96.0 | 85.2 | 97.0 | 98.0 | 72.4 | 98.0 | 68.0 | 89.3 |
| Diagonal G | 100.0 | 96.0 | 88.5 | 96.5 | 98.0 | 73.3 | 98.3 | 68.0 | 89.8 |
| Top-r | 100.0 | 96.0 | 85.5 | 95.8 | 98.2 | 73.6 | 98.3 | 67.0 | 89.3 |
| GRACE quantised (adapted) | 100.0 | 95.0 | 91.0 | 97.2 | 98.6 | 74.6 | 99.0 | 67.0 | 90.3 |

## LongBench subset (exploratory)
Official scorers, score 0-100. Qwen3-4B-Base; 16K context; 384 bits; 200 units per domain. [data](supplementary/longbench/)
| Method | qasper | hotpotqa |
|---|---:|---:|
| Dense | 45.0 | 49.2 |
| MRA | 43.2 | 50.8 |
| MRA + A0 | 42.2 | 51.4 |
| Top-r | 42.8 | 51.2 |
| GRACE quantised (adapted) | 43.8 | 51.9 |

## Language quality (exploratory)
Held-out WikiText-103 and code; PPL (change vs dense). Qwen3-4B-Base; 16K context; 384 bits; 32 units per domain. [data](supplementary/language/)
| Method | prose PPL | code PPL | prose agree % | code agree % |
|---|---:|---:|---:|---:|
| Dense | 7.45 | 2.13 | 100.00 | 100.00 |
| MRA | 7.51 (+0.71%) | 2.14 (+0.59%) | 95.30 | 97.31 |
| MRA + A0 | 7.51 (+0.72%) | 2.14 (+0.63%) | 95.28 | 97.38 |
| Diagonal G | 7.51 (+0.72%) | 2.14 (+0.60%) | 95.28 | 97.39 |
| Top-r | 7.51 (+0.74%) | 2.14 (+0.60%) | 95.17 | 97.40 |
| GRACE quantised (adapted) | 7.49 (+0.52%) | 2.14 (+0.31%) | 95.81 | 97.90 |

## Second model family (exploratory)
Lookup, language and four RULER tasks. Llama-3.1-8B; 16K context; 384 bits; 2 calibration draws × units per domain: 64 (both), 8 (prose, code), 50 (niah_multikey_1, vt, cwe, qa_1). [data](supplementary/second_model/)
| Method | Both changed | prose PPL | code PPL | niah_multikey_1 | vt | cwe | qa_1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dense | 83.06 | 5.27 | 2.49 | 98.0 | 98.8 | 91.8 | 60.0 |
| MRA | 60.89 | 5.34 (+1.40%) | 2.52 (+1.27%) | 98.0 | 99.2 | 89.0 | 60.0 |
| MRA + A0 | 61.33 | 5.34 (+1.38%) | 2.52 (+1.12%) | 98.0 | 99.6 | 89.6 | 60.0 |
| Diagonal G | 60.40 | 5.34 (+1.32%) | 2.52 (+1.14%) | 98.0 | 99.6 | 88.0 | 60.0 |
| Top-r | 62.77 | 5.34 (+1.41%) | 2.52 (+1.17%) | 98.0 | 99.2 | 89.2 | 58.0 |

## Context and bit budget sweep (exploratory): [table](supplementary/sweep/table.md)

## Rotary frame ablation (exploratory): [table](supplementary/frames/table.md)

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
