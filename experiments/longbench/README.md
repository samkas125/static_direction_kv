# LongBench: qasper and hotpotqa (all 200 each, order seed 4201)

    python scripts/prepare_benchmarks.py longbench --longbench-dir ~/work/LongBench
    python experiments/longbench/run.py --root runs        # --num-samples 100 takes a prefix

Official prompts, token limits (128, 32), middle truncation to 16384 minus the limit and
qa_f1 (max over references), from LongBench 2e00731; data.zip from HF revision 5e628be.
Base model: no chat template, no stop strings. Raw text is kept; scores are 0..100.
Methods: dense, parent, a0, top, external. `--limit N` writes to smoke_longbench.
