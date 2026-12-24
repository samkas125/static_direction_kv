"""Reproduce Table 1 and Figures 2 and 3 from revision 3a87b65.
Run python scripts/short_analysis.py from the repository root with NumPy installed.
"""
import gzip
import json
from pathlib import Path
import sys

import numpy as np


def read_draw(path, domain):
    with gzip.open(path, "rt") as f:
        rows = [json.loads(line)["data"] for line in f]
    return [r for r in rows if r["domain"] == domain]


def interval(delta):
    # First average the 32 linked questions. Resample shared catalogs and draws.
    points = 100 * delta.mean(axis=2)
    draws, catalogs = points.shape
    rng = np.random.default_rng(4201)
    i = rng.integers(draws, size=(10000, draws, 1))
    j = rng.integers(catalogs, size=(10000, 1, catalogs))
    boot = points[i, j].mean(axis=(1, 2))
    return np.array([points.mean(), *np.percentile(boot, [2.5, 97.5])])


def load_scores(root, domain):
    base = root / "results" / "supplementary" / "ablations_confirm"
    draws = [read_draw(base / f"draw{i}" / "units.jsonl.gz", domain) for i in range(5)]
    assert len({r["unit"] for r in draws[0]}) == 128
    for draw in draws:
        for field in ("unit", "position", "gold"):
            assert [r[field] for r in draw] == [r[field] for r in draws[0]]
    scores = {}
    for method in ("dense", "parent", "top", "a0", "diag"):
        scores[method] = np.array([[r["results"][method]["correct"] for r in d]
                                   for d in draws], dtype=int)
        assert scores[method].shape == (5, 128, 32)
    return scores


def main(root):
    original = load_scores(root, "fixed")
    scores = load_scores(root, "both")
    print("Accuracy (%) on original and changed catalogs")
    for method, values in scores.items():
        print(method, f"{100 * original[method].mean():.2f}", f"{100 * values.mean():.2f}")
    print("Paired differences on changed catalogs in percentage points")
    parent = scores["parent"]
    assert np.all(parent == parent[0])
    for left, right in [("diag", "parent"), ("a0", "parent"),
                        ("top", "parent"), ("a0", "diag")]:
        z = scores[left] - scores[right]
        print(left, "minus", right, "mean and 95% interval", interval(z))
        print("Draws", 100 * z.mean(axis=(1, 2)))
    delta = scores["top"] - parent
    wins = np.bincount((delta > 0).sum(axis=0).ravel(), minlength=6)[1:]
    losses = np.bincount((delta < 0).sum(axis=0).ravel(), minlength=6)[1:]
    print("Count by number of draws (1 through 5)")
    print("Corrected", wins, "Lost", losses)
    total = np.arange(1, 6) @ (wins - losses)
    assert total == delta.sum()
    repeated = 5 * (wins[-1] - losses[-1])
    print("Net from changes in all five draws", repeated, "of", total)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path.cwd())
