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

