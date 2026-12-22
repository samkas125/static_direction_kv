# Language quality

32 held-out WikiText-103 articles and 32 code groups (CPython 3.13, topped up from pinned Django
and SymPy sdists if needed), 1,024 scored tokens each after a 15,360-token prefix. Methods: dense,
parent, A0, diagonal, top-r and the external baseline chosen by `experiments/baselines`.
Stored per token: NLL, KL to dense, top-1 agreement.

```
python experiments/language/run.py --list        # available documents, tokenizer only
python experiments/language/run.py --limit 2 --external kivi2   # GPU smoke test
python experiments/language/run.py               # after experiments/baselines
```
