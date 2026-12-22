#!/usr/bin/env python3
"""Filter the result tables. Examples:

python results/query.py --experiment ruler --method top --metric score
python results/query.py --experiment ablations_pilot --method a0 --reference diag
python results/query.py --compare --experiment precision
"""

import argparse
import csv
from pathlib import Path

KEYS = "experiment model context bits condition domain method reference metric".split()

a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
for key in KEYS:
    a.add_argument("--" + key)
a.add_argument("--compare", action="store_true", help="paired differences, comparisons.csv")
o = a.parse_args()
table = "comparisons.csv" if o.compare or o.reference else "summary.csv"
with (Path(__file__).parent / table).open() as f:
    reader = csv.DictReader(f)
    wanted = {k: getattr(o, k) for k in KEYS if getattr(o, k) and k in reader.fieldnames}
    cols = [c for c in reader.fieldnames if c != "per_draw"]
    rows = [r for r in reader if all(r[k] == v for k, v in wanted.items())]


def short(v):
    try:
        return f"{float(v):.5g}" if "." in v or "e" in v else v
    except ValueError:
        return v


rows = [[short(r[c]) for c in cols] for r in rows]
widths = [max(map(len, [c, *(r[i] for r in rows)])) for i, c in enumerate(cols)]
for row in [cols, *rows]:
    print("  ".join(v.ljust(w) for v, w in zip(row, widths)).rstrip())
print(f"{len(rows)} rows from {table}")
