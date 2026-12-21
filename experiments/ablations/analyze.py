"""Paired crossed bootstrap over independent fit draws and shared evaluation units."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text())


def resample(m, n, seed=4201, reps=10000):
    rng = np.random.default_rng(seed)
    maps = rng.integers(m, size=(reps, m))
    units = rng.integers(n, size=(reps, n))
    return maps, units


def interval(delta, indices, ppl=False):
    """Same unit sample for every map within a bootstrap replicate."""
    point = delta.mean()
    if ppl:
        point = 100 * np.expm1(point)
    if delta.shape[1] < 2:
        return float(point), None, None
    a, b = indices
    vals = np.concatenate(
        [
            delta[a[j : j + 500, :, None], b[j : j + 500, None, :]].mean((1, 2))
            for j in range(0, len(a), 500)
        ]
    )
    if ppl:
        vals = 100 * np.expm1(vals)
    return float(point), *np.percentile(vals, [2.5, 97.5]).tolist()


def compare(arms, domain):
    names = list(arms)
    pairs = [
        ("a0", "diag"),
        ("a0", "parent"),
        ("a0", "refit"),
        ("a0", "natural_a0"),
        ("natural_a0", "natural_diag"),
        ("natural_a0", "natural_refit"),
        ("natural_a0", "parent"),
        ("a0", "top"),
        ("a0", "all_diag"),
        ("a0", "no_guard"),
        ("a0", "random_mean"),
        ("a0_match_diag", "diag_match"),
        ("a0_match_no_guard", "no_guard_match"),
        ("a0", "dense"),
        ("a0", "channel4"),
        ("a0", "static3"),
        ("uniform512_a0", "uniform512_parent"),
        ("a0", "uniform512_a0"),
    ]
    lookup = domain not in ("code", "prose")
    m, n, _ = arms["dense"].shape
    idx = resample(m, n)
    for left, right in pairs:
        if left not in names or right not in names:
            continue
        dif = arms[left] - arms[right]
        keys = (
            [("accuracy_pp", dif[:, :, 0], False)] if lookup else [("ppl_pct", dif[:, :, 1], True)]
        )
        keys += [("nll_nats", dif[:, :, 1], False), ("kl_nats", dif[:, :, 2], False)]
        for metric, z, ppl in keys:
            point, lo, hi = interval(z, idx, ppl)
            each = z.mean(1)
            if ppl:
                each = 100 * np.expm1(each)
            yield dict(
                domain=domain,
                method=left,
                reference=right,
                metric=metric,
                draws=m,
                units=n,
                delta=point,
                lo95=lo,
                hi95=hi,
                draw_sd=float(each.std(ddof=1)) if m > 1 else None,
                per_draw=json.dumps(each.tolist()),
            )


def save(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def analyze(root):
    panel = read(root / "panel.json")
    draws = sorted(p for p in root.glob("draw*") if p.is_dir())
    if not draws or draws[0].name != "draw0":
        raise ValueError("Run draw zero first")
    if (root / "design.json").exists():
        cfg = read(root / "design.json")
        if cfg["stage"] == "confirm" and [d.name for d in draws] != [
            f"draw{i}" for i in range(cfg["planned_draws"])
        ]:
            raise ValueError("All locked confirmation draws are needed before analysis.")
    all_rows = []
    for dr in draws:
        assert read(dr / "complete.json")["count"] == len(panel)
        rows = [read(dr / "units" / f"{j:06}.json") for j in range(len(panel))]
        assert [(a["domain"], a["unit"]) for a in rows] == [(a["domain"], a["unit"]) for a in panel]
        if all_rows:
            for x, y in zip(rows, all_rows[0]):
                assert x["gold"] == y["gold"] and x["position"] == y["position"]
                assert x["results"]["dense"]["pred"] == y["results"]["dense"]["pred"]
        all_rows.append(rows)
    domains = list(dict.fromkeys(row["domain"] for row in panel))
    names = set(all_rows[0][0]["results"])
    assert all(set(row["results"]) == names for draw in all_rows for row in draw)
    summary = []
    paired = []
    positions = []
    for domain in domains:
        lookup = domain not in ("code", "prose")
        selected = [[r for r in draw if r["domain"] == domain] for draw in all_rows]

        def one(r, k):
            x = r["results"][k]
            assert len(x["correct"]) == (32 if lookup else 128)
            assert x["correct"] == [int(p == y) for p, y in zip(x["pred"], r["gold"])]
            return [100 * np.mean(x["correct"]), np.mean(x["nll"]), np.mean(x["kl"])]

        arms = {
            k: np.array([[one(r, k) for r in group] for group in selected]) for k in sorted(names)
        }
        rand = [v for k, v in arms.items() if k.startswith("random_")]
        arms["random_mean"] = np.mean(rand, axis=0)
        for k, v in arms.items():
            acc, nll, kl = v.mean((0, 1))
            summary.append(
                dict(
                    domain=domain,
                    method=k,
                    draws=len(draws),
                    units=v.shape[1],
                    accuracy_pct=acc,
                    nll=nll,
                    kl=kl,
                    ppl=None if lookup else np.exp(nll),
                )
            )
        paired.extend(compare(arms, domain))
        if lookup:
            for group, dr in zip(selected, draws):
                for quartile in range(4):
                    vals = []
                    for row in group:
                        z = row["results"]
                        mask = np.array(row["position"]) // 4096 == quartile
                        vals.extend(
                            (np.array(z["a0"]["correct"]) - np.array(z["parent"]["correct"]))[mask]
                        )
                    positions.append(
                        dict(
                            draw=dr.name,
                            domain=domain,
                            quarter=quartile + 1,
                            n=len(vals),
                            net=sum(vals),
                            gain_pp=100 * np.mean(vals) if vals else None,
                        )
                    )
    save(root / "summary.csv", summary)
    save(root / "paired.csv", paired)
    if positions:
        save(root / "positions.csv", positions)
    for row in paired:
        if (
            row["method"] == "a0"
            and row["reference"] == "diag"
            and row["metric"] in ("accuracy_pp", "ppl_pct")
        ):
            print(row)
    print("Draw order:", [d.name for d in draws])
    if len(draws) == 1:
        print("Fixed-map intervals only. One-unit intervals are omitted.")
    return summary, paired


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage_folder", type=Path)
    analyze(p.parse_args().stage_folder)
