# Direction selection vs precision assignment

`python experiments/precision/run.py --root runs` (add `--limit 2` for a GPU smoke test).

Sets {parent, a0, diag, top}, each with `__preserved` (fitted slots kept, incoming directions fill
vacated slots by energy) and `__ranked` (whole set by energy), plus `a0__trajectory`.
Conditions `draw0..2`; units: 64 `both` catalogs (seeds 400000+) and 4 prose + 4 code documents.
Per condition: `maps.json`, and `a0_slots.json` (trajectory vs preserved slot differences).
