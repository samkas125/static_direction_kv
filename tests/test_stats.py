import csv
import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from static_direction_kv import stats

PILOT = Path(__file__).resolve().parents[1] / "results/supplementary/ablations_pilot"


def pilot_draws():
    return [
        [json.loads(x)["data"] for x in gzip.open(PILOT / f"draw{i}/units.jsonl.gz", "rt")]
        for i in range(3)
    ]


@pytest.mark.skipif(not (PILOT / "paired.csv").exists(), reason="committed pilot results absent")
def test_reproduces_pilot_paired_csv():
    draws = pilot_draws()
    with (PILOT / "paired.csv").open() as f:
        rows = list(csv.DictReader(f))
    cache, indices = {}, {}
    metric_of = {"accuracy_pp": "accuracy_pct", "nll_nats": "nll", "kl_nats": "kl"}
    metric_of["ppl_pct"] = "nll"
    for row in rows:
        domain = row["domain"]
        if domain not in cache:
            cache[domain] = stats.arrays(draws, domain)[1]
        a = cache[domain][row["method"]][metric_of[row["metric"]]]
        b = cache[domain][row["reference"]][metric_of[row["metric"]]]
        idx = indices.setdefault(a.shape, stats.resample(*a.shape))
        got = stats.paired(a, b, row["metric"] == "ppl_pct", idx)
        assert (got["n_draws"], got["n_units"]) == (int(row["draws"]), int(row["units"]))
        for key in ("delta", "lo95", "hi95", "draw_sd"):
            assert got[key] == pytest.approx(float(row[key]), abs=1e-10), (row, key)
        assert got["per_draw"] == pytest.approx(json.loads(row["per_draw"]), abs=1e-10)


def test_single_condition_and_one_unit():
    z = np.array([[1.0, 2.0, 3.0, 4.0]])
    got = stats.paired(z, np.zeros_like(z))
    assert got["delta"] == 2.5 and 1 <= got["lo95"] <= got["hi95"] <= 4 and got["draw_sd"] is None
    assert got["p"] == pytest.approx(2 / 10001)
    one = stats.paired(z[:, :1], z[:, :1])
    assert (one["lo95"], one["p"]) == (None, None)
    assert stats.paired(z, z)["p"] == 1.0


def test_ppl_is_expm1_of_mean_nll_difference():
    a, b = np.array([[1.1, 1.3]]), np.array([[1.0, 1.0]])
    got = stats.paired(a, b, ppl=True)
    assert got["delta"] == pytest.approx(100 * np.expm1(0.2))
    assert got["lo95"] == pytest.approx(100 * np.expm1(0.1))


def test_holm():
    assert stats.holm([0.01, None, 0.04, 0.03]) == [0.03, None, 0.06, 0.06]
    assert stats.holm([0.9, 0.8]) == [1.0, 1.0]


def test_scores_draw_alignment_and_quarters():
    def unit(u, s):
        return dict(domain="qa", unit=u, gold=["x"], results={"dense": {"score": s}})

    units, arms = stats.arrays([[unit(1, 100.0), unit(2, 0.0)], [unit(2, 50.0)]], "qa")
    assert units == ["2"] and arms["dense"]["score"].tolist() == [[0.0], [50.0]]
    rec = dict(
        domain="both",
        unit="0",
        gold=[1, 2],
        position=[10, 8000],
        results={"a0": {"correct": [1, 0]}},
    )
    got = list(stats.position_quarters([[rec]], "both", 8192))
    assert got[0] == (0, 1, "a0", 1, 1) and got[3] == (0, 4, "a0", 1, 0)
    with pytest.raises(ValueError):
        stats.arrays([[rec], [rec | {"gold": [2, 2]}]], "both")
