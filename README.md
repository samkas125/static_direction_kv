# Static Direction Selection for Compressed Key Caches

Code for the preprint by Aashka Shah\* and Samatva Kasat\* (Carnegie Mellon University, \*equal contribution).

## The idea

A low-rank key cache stores only some directions of each key. The usual choice is the leading directions of a fitted basis, which minimizes *average* error. Retrieval depends on something narrower: how the errors in one query-key score add up, since errors from different omitted directions can reinforce or cancel.

We measure this on calibration data. If `c_i` is the contribution of direction `i` to an attention score and `u` marks the omitted directions, the expected squared score error is

```
L(u) = uᵀ G u,    G = E[c cᵀ]
```

Our selector, **A0**, greedily swaps a few retained directions for omitted ones to reduce `L`, without letting the calibration loss on prose or code rise. The swaps are computed once, offline. Storage, projection width and bit depths stay fixed.

## Main result

Exact lookup in 16,384-token catalogs with Qwen3-4B-Base. Old keys use 384 bits per head on average, 5.33× smaller than BF16. MRA (multirate rotary attention) is our compressed baseline before selection.

| Method | Correct (of 4,096) | Accuracy |
|---|---:|---:|
| Dense BF16 | 3,721 | 90.84% |
| MRA | 3,576 | 87.30% |
| **MRA + A0** | **3,647** | **89.04%** |

A0 closes 49% of the gap to dense attention (+1.73 pp, 95% CI 1.20 to 2.25).

**Limits.** This is one model and one synthetic task, and the calibration catalogs share a template with the test catalogs. Perplexity rises slightly (+0.50% prose, +0.91% code). The method saves memory, not time: a regular four-bit prototype read more than 11× slower than native attention.

## Repository

```
src/static_direction_kv/   Shared library
  codec.py, schedules.py     Rotary-frame key codec and reference intervals
  calibration.py             Basis fitting and score moments G
  selection.py               A0 constrained exchange (Algorithm 1)
  variants.py                Ablation arms
  qwen.py                    Qwen forward pass with a compressed prefix
  corpora.py, panels.py      Lookup catalogs, prose and code
  evaluation.py, checks.py   Metrics, cost model, codec checks
  resources/                 Frozen slot plans, expected hashes, protocol
experiments/
  ablations/                 Why does selection help? Interactions vs. adaptation
  exchange_pilot/            First direction-exchange pilot (Appendix A.2)
scripts/fetch_inputs.py    Download the pinned model and corpora
tests/                     CPU tests, no weights needed
```

| Study | Status |
|---|---|
| [Ablations](experiments/ablations) | Code ready, GPU results pending |
| [Exchange pilot](experiments/exchange_pilot) | Code for Table 11 |
| S1 to S3 evaluation, allocation study, residual coding, GPU kernels | Not yet in this repository |

To add a study, create `experiments/<name>/` with a `run.py` and a short README, and keep reusable code in the library.

## Quick start

Requires Python 3.11+. Run everything from the repository root.

```bash
pip install -e ".[dev]"
pytest                                       # CPU only
python scripts/fetch_inputs.py --language    # Qwen3-4B-Base, WikiText-103, CPython source
bash experiments/ablations/pilot.sh          # one CUDA GPU, developed for an A100
```

Outputs go to `runs/`. Both `runs/` and `inputs/` are ignored by git.

## Citation

```bibtex
@misc{shah2026static,
  title  = {Static Direction Selection for Compressed Key Caches},
  author = {Shah, Aashka and Kasat, Samatva},
  year   = {2026},
  note   = {Preprint. Equal contribution}
}
```
