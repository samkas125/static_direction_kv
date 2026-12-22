# Direction-selection ablations

**Status: smoke test, pilot (3 draws) and confirmation (5 draws) are complete; see [results](../../results/README.md).** The question is whether interaction terms in the calibrated score matrix help exact lookup at the same key storage and score width. The proposed primary comparison is A0 versus diagonal pooled G with the original full language constraints. The new test panel changes both target locations and query phrasing. The stored historical 4B baseline is a replay check.

## Setup

Use one A100 with a working CUDA PyTorch environment. The historical configuration used Python 3.12, Torch 2.14.1+cu132, BF16, TF32 off, and Qwen3-4B-Base revision 906bfd4b4dc7f14ee4320094d8b41684abff8539. Do not place new outputs inside an old study. Run every command from the repository root.

```bash
python3 -c 'import torch; print(torch.__version__, torch.cuda.get_device_name())'
python3 -m pip install -e ".[dev]"
```

Use the existing complete inputs directory if available. The expected layout is inputs/qwen3 with the original weights, index, tokenizer and config, inputs/wiki/wikitext-103-raw-v1 with validation and train parquet files, and inputs/cpython-v3.13.0.tar.gz. Link the entire inputs directory or run the pinned fetcher below once.

```bash
python3 scripts/fetch_inputs.py --language
```

Then run the pilot.

```bash
bash experiments/ablations/pilot.sh
```

This checks the integrity of the bundled resources, runs CPU tests, performs a full-context smoke test, scores three calibration draws on 16 common catalogs per form and four language units per domain, and writes the analysis. The four forms reuse seeds. Do not pool them as independent observations. For just the first GPU check, run the following. It uses the same options as the script and can be resumed.

```bash
python3 experiments/ablations/run.py smoke --forms fixed jitter wording both --uniform
```

Draw 0 checks the archived bit allocation, three map hashes and 96 top-1 predictions on archived catalog 242003. Each draw checks a 129-token packed slice crossing a frame boundary for each projected arm at layers 0, 18 and 35. A failure here warrants diagnosis before any scientific comparison. Do not silently replace the expected hashes or loosen tolerances. Keep the exact error, driver and GPU details. The code rebuilds calibration on every launch. Identical reruns skip completed evaluation units if frozen descriptors match.

## What is implemented

| Runner name | Intervention |
|---|---|
| dense / parent | Original dense model and original MRA fit in fitted order. |
| a0 | Full pooled score matrix with full prose and code constraints. |
| diag | Only the pooled objective is diagonalized. The two full language guards remain unchanged. |
| all_diag | Diagonalize the objective and both constraints. |
| top | Keep the top r diagonal energies. Highest energies receive the highest-bit slots, with stable tie order. This is an unconstrained reranking baseline. |
| refit | Fit a new query-weighted basis on exactly the four uniform pairs per calibration query used by A0. Keep original slot widths and depths. Recompute the mean, ridge, basis and scales. |
| natural_a0 / natural_diag / natural_refit | Replace four calibration catalogs with two additional prose and two additional code units. Preserve the original two language guards within each draw. |
| no_guard | Allow up to 12 swaps without the language guards. |
| a0_match_diag / diag_match | Truncate both greedy trajectories to the same attainable number of exchanges per layer and head. |
| a0_match_no_guard / no_guard_match | Same count-matching comparison for the language guards. |
| random_00 through random_09 | Preserve A0's outgoing slots and randomly assign omitted incoming axes without replacement per group. |
| uniform512_parent / uniform512_a0 | Optional uniform schedule refit, using the MRA slot plan, for identical widths and rates across schedules. This differs from the historical cost-matched uniform baseline. |
| static3 / channel4 | Full-width post-RoPE three-bit scalar control with fixed calibrated per-channel scales and the original groupwise four-bit channel control. |

All projected arms use the frozen 64/80/96 widths, 320/384/448 layer rates, 8 protected initial positions and 512 recent positions. The mean is 384 bits per old key per KV head. The scalar three-bit control has 384 nominal code bits and separate shared scales. It uses eight equal-width levels over ±3 channel RMS estimated on the six calibration prefixes. Channel4 uses approximately 576 bits including group metadata. Its score is a practical comparison at higher cost. The full-width 3-bit control is a reference simulation. Neither is a third-party implementation.

The natural calibration condition removes lookup examples from selection or refitting. It conditions on the existing layer-width and rate plan. It does not undo earlier design decisions. Each of six units contributes 96 query positions per query head and four uniformly sampled old keys per position. Sampled pairs, positional anchors and domain guards are matched wherever the intervention allows. The full objective uses cross-direction interactions. The diagonal pooled arm still uses those interactions in the guards.

Draws 1–4 vary the calibration catalogs, language examples and random key samples. The fitted basis is fixed by default. To vary the two original fitting windows as well, use --vary-fit on every run of a separate pilot in a new --root. Keep the slot plan fixed. The optional uniform arms have equal rates and width to MRA, with different modeled work.

## Read the pilot before confirmation

The fixed form uses the original template and target grid. Jitter randomly chooses one target in each of 32 equal record bins. Wording changes the question while preserving the record grid. Both combines the two changes. The generator preserves context length, label balance, fixed record-count and per-seed IDs. It does not randomize the length of each record. Every form has a separate analysis.

- Check dense accuracy on every form and both quality metrics for the parent. A weak dense score can make changes difficult to interpret.
- Report A0 minus diag as the main mechanistic contrast and A0 minus parent as the replication. Compare full and diagonal selectors again under natural calibration. Check the refit and top-r alternatives before crediting interactions.
- Check all ten random maps. The random_mean comparison averages within each evaluation unit over the ten maps. Its interval does not separately estimate finite random-control uncertainty.
- Inspect count-matched contrasts, each draw's effect, the two language domains and position quarters. A zero-crossing interval is inconclusive. Do not choose a preferred seed, template or rate after viewing confirmation.
- Estimate the SD of the paired per-catalog accuracy differences for A0 and diag on the pilot. For an initial fixed-map power calculation at 80% power, use ceil((2.802 × SD / desired effect)^2), with both quantities in pp. Fit variability and multiplicity may require additional data. Five calibration draws give a limited estimate of map variability.

## Optional independent confirmation

Lock the plan after inspecting development results. The supplied confirmation script fixes the primary contrast to A0 minus diag on the both panel, with 5 calibration draws. By default it scores 128 new catalogs per form on fixed and both, and 8 fresh language units per domain. Eight units are a small language diagnostic. They cannot establish a tight preservation claim. Use more truly disjoint language sources for a high-precision study. If the CPython pool is insufficient, stop and report that limitation.

```bash
bash experiments/ablations/confirm.sh
```

Set CATALOGS and DOCS in the environment before locking to select a different advance sample size. Confirmation requires completed smoke and pilot draw zero under the same output root. Source, model-file hashes, options, seeds, panel and maps are frozen on disk. Only the design is locked before all five draws. Each draw's maps are saved before that draw's evaluation. This is a local safeguard, not a public preregistration. Reusing the confirmation seeds after tuning invalidates a claim of fresh testing.

## Outputs to return

Return the complete runs directory and command logs. Source hashes are recorded in design.json. Include summary.csv, paired.csv, positions.csv, design.json, panel.json, each draw's manifest, map metadata, checks, launch logs and raw per-unit predictions. Do not include weights or raw corpora.

The paired analysis uses 10,000 percentile bootstrap replicates, seed 4201. It resamples calibration draws and evaluation units independently while sharing unit draws across maps. The per_draw column follows increasing draw number. Positive accuracy changes favor the first method. Negative NLL, KL and PPL changes favor it. Accuracy changes are percentage points and PPL changes are percentages from paired mean NLL differences. Small pilot intervals are descriptive. Secondary intervals are unadjusted. Position tables are exploratory, based on target start positions.

This is a quality study of reading reconstructed keys from dense prefixes. It does not benchmark serving speed. It does not include a second checkpoint family, RULER, LongBench, published external codecs or a full incremental generation path. None of the new GPU results are known yet.
