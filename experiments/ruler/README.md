# RULER subset (8 tasks, 16K, base template)

    python scripts/prepare_benchmarks.py ruler --ruler-dir ~/work/RULER
    python experiments/ruler/run.py --root runs            # 100 per task, 6 methods
    # second model: --second-model --model-dir M --data-dir D --tasks ... --num-samples 50
    #   --experiment second_model --condition ruler

Official generators (RULER db43f92, seed 42) and string-match scoring; scores are 0..100.
Prompt is input + answer_prefix, greedy, no stop strings.
External: selected.json or --external. `--limit N` writes smoke_ruler.
Needs for preparation: transformers nltk wonderwords pyyaml scipy tenacity html2text
beautifulsoup4 tqdm. The data scripts need no NeMo at this commit, so nothing is patched.
