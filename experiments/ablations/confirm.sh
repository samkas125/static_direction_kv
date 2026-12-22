#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
(cd src/static_direction_kv/resources && sha256sum -c SHA256SUMS)
run=experiments/ablations/run.py
opts=(confirm --forms fixed both --uniform --catalogs "${CATALOGS:-128}" --docs "${DOCS:-8}" ${RUN_FLAGS:-})
python3 $run "${opts[@]}" --lock-only
for draw in 0 1 2 3 4; do
    python3 $run "${opts[@]}" --draw "$draw"
done
python3 experiments/ablations/analyze.py runs/confirm
