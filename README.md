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
results/                   Start here: summary tables for every experiment
  supplementary/             Raw outputs, logs and secondary tables
src/static_direction_kv/   Method, baselines, benchmarks, statistics
experiments/               One folder per study, each with a short README
scripts/                   Download inputs, prepare benchmarks, build results
tests/                     CPU tests, no weights needed
```

| Study | Question |
|---|---|
| [ablations](experiments/ablations) | Do interactions between directions matter? (pilot and confirmation) |
| [precision](experiments/precision) | Which directions are kept, or how bits are assigned to them? |
| [baselines](experiments/baselines) | Comparison with KIVI, KQ-SVD, GRACE and ThinK |
| [ruler](experiments/ruler), [longbench](experiments/longbench) | Public long-context benchmarks |
| [language](experiments/language) | Perplexity and KL on prose and code |
| [second_model](experiments/second_model) | The same method on Llama 3.1-8B |
| [basis_fits](experiments/basis_fits), [sweep](experiments/sweep), [frames](experiments/frames) | Sensitivity to fit data, bits, context and rotary frames |
| [correctness](experiments/correctness) | Numerical checks against Hugging Face |
| [exchange_pilot](experiments/exchange_pilot) | First direction-exchange pilot (paper Table 11) |

The paper's S1 to S3 evaluation, allocation study, residual coding and GPU kernels are not in this repository yet.

To add a study, create `experiments/<name>/` with a `run.py` and a short README, and keep reusable code in the library.

## Quick start

Requires Python 3.11+. Run everything from the repository root.

```bash
pip install -e ".[dev]"
pytest                                       # CPU only
python scripts/fetch_inputs.py --language    # Qwen3-4B-Base, WikiText-103, CPython source
bash experiments/ablations/pilot.sh          # one CUDA GPU, developed for an A100
```

Outputs go to `runs/` (ignored by git, like `inputs/`). Turn them into `results/` with `python scripts/build_results.py --runs runs`.

## Citation

```bibtex
@misc{shah2026static,
  title  = {Static Direction Selection for Compressed Key Caches},
  author = {Shah, Aashka and Kasat, Samatva},
  year   = {2026},
  note   = {Preprint. Equal contribution}
}
```
