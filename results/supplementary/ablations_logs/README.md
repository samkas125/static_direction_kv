# Ablation results

Raw outputs from `experiments/ablations`, exactly as the runner wrote them. The only change is that `maps.json` is gzipped.

| Stage | Contents | Status |
|---|---|---|
| `smoke/` | Draw 0, 1 catalog per form | Complete |
| `pilot/` | Draws 0 to 2, 16 catalogs per form, 4 language units per domain | Complete |

**Environment:** one NVIDIA A100-PCIE-40GB, driver 615.78.08, Python 3.12.16, PyTorch 2.14.1+cu132.

**Replay drift:** these runs used `--allow-replay-drift`. The refitted codec does not reproduce the archived maps bit for bit on this machine. Differences are listed under `replay_drift` in each `draw0/checks.json`:

- Bit allocation differs in 4 of 288 layer and head groups.
- The `a0` and `no_guard` map hashes differ from the archive. The `parent` hash matches.
- On archived catalog 242003, top-1 predictions match for 32/32 (dense), 30/32 (parent) and 32/32 (a0).

All projected arms use the archived slot plan, so widths and bit depths are unchanged.

Each `draw*/units/*.json` file holds per-question predictions, NLL and KL for every arm. `design.json` records the options and source hashes, and `panel.json` lists the evaluation units.

The analysis tables for each stage are `summary.csv` (every arm), `paired.csv` (paired differences with 95% intervals) and `positions.csv` (A0 minus parent by target position). Regenerate them with `python experiments/ablations/analyze.py experiments/ablations/results/pilot`.
