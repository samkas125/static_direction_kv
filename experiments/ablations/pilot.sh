#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
(cd src/static_direction_kv/resources && sha256sum -c SHA256SUMS)
python3 -m pytest -q
run=experiments/ablations/run.py
python3 $run smoke --forms fixed jitter wording both --uniform ${RUN_FLAGS:-}
for draw in 0 1 2; do
    python3 $run pilot --draw "$draw" --forms fixed jitter wording both --uniform ${RUN_FLAGS:-}
done
python3 experiments/ablations/analyze.py runs/pilot
