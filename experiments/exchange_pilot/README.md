# Direction-exchange pilot

The first test of exchanging directions (paper Appendix A.2, Table 11), before A0 added its prose and code constraints. It compares unmodified MRA with margin-weighted, score-only and random exchanges, plus fixed-schedule and rank-only controls.

```bash
python experiments/exchange_pilot/run.py full --out runs/exchange_pilot/full
```

| Stage | Evaluation |
|---|---|
| `smoke` | 1 catalog at 4K |
| `pilot` | 4 catalogs at 16K |
| `full` | 16 catalogs (512 questions) at each of 4K and 16K, 256 and 384 bits |
| `language` | 8 prose and 8 code units per context length |

Each run writes per-question CSVs, the selected directions and a frozen manifest to `--out`.
