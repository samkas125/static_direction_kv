# Second model family

Same method on Llama-3.1-8B if the machine has access to it, else Mistral-7B-v0.3.

```
python scripts/fetch_inputs.py --language
python scripts/fetch_second_model.py      # writes inputs/second_model/choice.json
python experiments/second_model/run.py --check   # HF validation (needs transformers)
python experiments/second_model/run.py
```

Per draw (0, 1): 64 `both` catalogs (seeds 450000+) and 8 prose + 8 code documents with 1,024
scored tokens, methods dense, parent, a0, diag, top, 16K, 384 bits.
No archived slot plan exists for this model: width 80 and 384 bits in every layer.
Retrieval compresses positions 8..15871; language prefixes (15360 tokens) positions 8..14847.
A full run first runs the check if no passing one is recorded. `--limit N` is the smoke test.
The check compares FP32 logits with FP32 Hugging Face (see `hf_check.py` for the criteria).
