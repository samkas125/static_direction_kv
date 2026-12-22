"""Direction-selection ablations, one calibration draw at a time. See README.md in this folder."""

import argparse
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path

import torch as t

from static_direction_kv.calibration import calibrate
from static_direction_kv.checks import check_packed
from static_direction_kv.codec import Codec
from static_direction_kv.evaluation import get_keys, metrics, table_cost
from static_direction_kv.panels import ARCH, catalog, digest, prepare
from static_direction_kv.paths import QWEN
from static_direction_kv.qwen import Qwen
from static_direction_kv.runs import atomic, freeze, hash_file, sha, source_hashes
from static_direction_kv.selection import map_hash
from static_direction_kv.variants import CUT, collect_stats, make_layer, static3

STUDY = Path(__file__).resolve().parent
ROOT = STUDY.parents[1]


def build(model, fit, cases, draw, nrandom, uniform, drift=None):
    modes = ["mra"] + (["uniform512"] if uniform else [])
    stats, _ = calibrate(model, fit.to(model.device), modes)
    records, rms = collect_stats(model, stats, cases, draw)
    banks = defaultdict(list)
    axes = defaultdict(list)
    slot_plan = ARCH["slots"]
    for mode in modes:
        for layer, (w, params) in enumerate(stats[mode]):
            bits = slot_plan[layer]
            if draw == 0 and mode == "mra":
                fresh = Codec.build(w, params, len(bits[0]), sum(bits[0]), model.theta)
                if fresh.alloc.tolist() != bits:
                    msg = f"archived bit allocation changed at layer {layer}"
                    if drift is None:
                        raise AssertionError(msg)
                    heads = [
                        g for g, (a, b) in enumerate(zip(fresh.alloc.tolist(), bits)) if a != b
                    ]
                    drift.append(dict(check="allocation", layer=layer, heads=heads))
            cs, ids = make_layer(
                w, params, bits, records[mode][layer], layer, draw, nrandom, mode, model.theta
            )
            for tag, c in cs.items():
                banks[tag].append(c)
                axes[tag].append(ids[tag])
    costs = {}
    for tag, bank in banks.items():
        assert len(bank) == model.layers
        frame = "uniform512" if tag.startswith("uniform512") else "mra"
        ops = sum(table_cost(c.w, c.alloc.shape[1], CUT)[1] for c in bank)
        changes = sum(int((t.tensor(a) >= len(a[0])).sum()) for a in axes[tag])
        s = map_hash(axes[tag], slot_plan, frame)
        if draw == 0 and tag in ("parent", "a0", "no_guard"):
            old = {"parent": "mra", "a0": "final_A", "no_guard": "B12"}[tag]
            if s != ARCH["archive_ids"][old] and drift is not None:
                drift.append(dict(check="map", arm=tag, archived=ARCH["archive_ids"][old], now=s))
            elif s != ARCH["archive_ids"][old]:
                raise RuntimeError(
                    f"{tag} selector differs from the archived map: {s}. Check the pinned inputs, GPU and torch environment."
                )
        h = hashlib.sha256()
        for c in bank:
            for v in (c.w, c.enc, c.dec, c.scale, c.mu, c.alloc):
                h.update(v.cpu().contiguous().numpy().tobytes())
        costs[tag] = dict(
            axes_and_slots=s,
            codec_sha=h.hexdigest(),
            incoming=changes,
            avg_bits=384,
            score_macs=ops / len(bank) / (CUT - 8),
            old_key_bytes=219303936,
        )
    return (
        banks,
        rms,
        dict(
            axes=axes,
            costs=costs,
            slots=slot_plan,
            rms_sha=sha(t.stack(rms).cpu().numpy().tobytes()),
        ),
    )


def score(model, case, banks, rms, verify=False, cut=CUT):
    p, x, y, pos = case
    x, y = x.to(model.device), y.to(model.device)
    prefix = model.prefill(p[None].to(model.device))[0]
    dense, _ = model.decode(x, prefix, None)
    out = {"dense": metrics(dense, y, dense)}
    checks = []
    for name, bank in banks.items():
        if verify:
            for layer in sorted(set([0, len(bank) // 2, len(bank) - 1])):
                k = prefix[layer][0]
                start = min(4025, cut - 129)
                checks.append(
                    dict(
                        arm=name,
                        layer=layer,
                        **check_packed(bank[layer], k[:, :3], k[:, start : start + 129], start),
                    )
                )
        keys = get_keys(prefix, cut, "projected", bank)
        z, _ = model.decode(x, prefix, keys)
        out[name] = metrics(z, y, dense)
        del keys, z
    for name in ("static3", "channel4"):
        keys = (
            [static3(k, v, cut) for (k, _), v in zip(prefix, rms, strict=True)]
            if name == "static3"
            else get_keys(prefix, cut, name)
        )
        z, _ = model.decode(x, prefix, keys)
        out[name] = metrics(z, y, dense)
        del keys, z
    for r in out.values():
        assert len(y) == len(r["pred"])
    return dict(
        gold=y.tolist(), position=None if pos is None else pos.tolist(), results=out
    ), checks


def args():
    a = argparse.ArgumentParser()
    a.add_argument("stage", choices=["smoke", "pilot", "confirm"])
    a.add_argument("--draw", type=int, choices=range(5), default=0)
    a.add_argument("--catalogs", type=int)
    a.add_argument("--docs", type=int)
    a.add_argument("--random-maps", type=int, default=10)
    a.add_argument(
        "--forms",
        nargs="+",
        choices=["fixed", "jitter", "wording", "both"],
        default=["fixed", "both"],
    )
    a.add_argument("--uniform", action="store_true")
    a.add_argument("--vary-fit", action="store_true")
    a.add_argument("--root", type=Path, default=Path("runs"))
    a.add_argument("--lock-only", action="store_true")
    a.add_argument(
        "--allow-replay-drift",
        action="store_true",
        help="Record draw-0 mismatches with the archived maps in checks.json instead of stopping",
    )
    o = a.parse_args()
    i = ["smoke", "pilot", "confirm"].index(o.stage)
    if o.catalogs is None:
        o.catalogs = [1, 16, 128][i]
    if o.docs is None:
        o.docs = [0, 4, 8][i]
    if not (
        1 <= o.catalogs < 10000 and 0 <= o.docs <= ([0, 4, 128][i]) and 1 <= o.random_maps <= 100
    ):
        a.error("Invalid size. Smoke uses 0 language units, pilot up to 4, confirm up to 128.")
    if o.stage == "smoke" and (o.draw or o.catalogs != 1):
        a.error("Smoke uses draw zero and one fresh catalog per form.")
    if len(set(o.forms)) != len(o.forms):
        a.error("Duplicate forms.")
    return o


@t.inference_mode()
def main():
    if not __debug__:
        raise RuntimeError("Run without python -O")
    o = args()
    if not t.cuda.is_available():
        raise RuntimeError("Use the CUDA host for model evaluation. Run pytest for CPU checks.")
    if Path.cwd() != ROOT:
        raise RuntimeError("Run from the repository root")
    t.manual_seed(4201)
    t.set_num_threads(4)
    t.backends.cuda.matmul.allow_tf32 = False
    stage = o.root / o.stage
    stage.mkdir(parents=True, exist_ok=True)
    source = source_hashes(STUDY)
    cfg = {k: v for k, v in vars(o).items() if k not in ("root", "draw", "lock_only")}
    cfg.update(
        source=source,
        torch=str(t.__version__),
        cuda=str(t.version.cuda),
        gpu=t.cuda.get_device_name(),
        input_files={
            p.name: hash_file(p)
            for p in sorted(QWEN.glob("*"))
            if p.is_file() and p.suffix in (".safetensors", ".json")
        },
        seed_start={"smoke": 360000, "pilot": 370000, "confirm": 390000}[o.stage],
        contrasts=["a0 vs diag", "a0 vs parent", "natural_a0 vs natural_diag", "a0 vs refit"],
    )
    if o.stage == "confirm":
        if "both" not in o.forms:
            raise ValueError("Confirmation requires the predeclared both panel.")
        if not (o.root / "smoke/draw0/complete.json").exists():
            raise ValueError("Run smoke first under this root.")
        if not (o.root / "pilot/draw0/complete.json").exists():
            raise ValueError("Run pilot first under this root.")
        cfg.update(
            primary="a0 minus diag, accuracy_pp, both",
            analysis="paired crossed percentile 95%, seed 4201, 10000 draws",
            planned_draws=5,
        )
    if not cfg["input_files"]:
        raise RuntimeError("Run scripts/fetch_inputs.py --language or link inputs/")
    if o.stage == "confirm" and not o.lock_only and not (stage / "design.json").exists():
        raise RuntimeError("Freeze the design first with identical options plus --lock-only")
    freeze(stage / "design.json", cfg)
    if o.lock_only:
        print("Locked", stage / "design.json")
        return
    out = stage / f"draw{o.draw}"
    out.mkdir(exist_ok=True)
    begin = time.monotonic()
    model = Qwen(QWEN, "bf16", "cuda")
    assert (model.layers, model.groups, model.width, model.conf["hidden_size"]) == (
        36,
        8,
        128,
        2560,
    )
    fit, cal, dev, manifest = prepare(model, o.draw, o.stage, o.docs, o.vary_fit)
    freeze(out / "manifest.json", manifest)
    drift = [] if o.allow_replay_drift else None
    banks, rms, plan = build(model, fit, cal, o.draw, o.random_maps, o.uniform, drift)
    freeze(out / "maps.json", plan)
    units = [
        (form, str(seed), catalog(model.tokenizer, seed, form))
        for seed in range(cfg["seed_start"], cfg["seed_start"] + o.catalogs)
        for form in o.forms
    ] + dev
    assert len(units) == len(o.forms) * o.catalogs + 2 * o.docs
    freeze(
        stage / "panel.json",
        [
            dict(
                domain=d, unit=u, hash=digest([x.tolist() if x is not None else None for x in case])
            )
            for d, u, case in units
        ],
    )
    replay, checks = score(model, catalog(model.tokenizer, 242003, "fixed"), banks, rms, True)
    if o.draw == 0:
        for old, new in [("dense", "dense"), ("mra", "parent"), ("final_A", "a0")]:
            got, ref = replay["results"][new]["pred"], ARCH["pred"][old]
            if got != ref and drift is not None:
                same = sum(a == b for a, b in zip(got, ref, strict=True))
                drift.append(dict(check="predictions", arm=new, matching=same, total=len(ref)))
            else:
                assert got == ref, f"Prediction replay failed for {new}"
    if drift:
        print("Replay drift recorded in checks.json:", json.dumps(drift), flush=True)
    atomic(
        out / "checks.json",
        json.dumps(
            dict(archived_replay=o.draw == 0, replay_drift=drift, checks=checks), allow_nan=False
        ),
    )
    print("Packed checks passed.", len(checks), "Scoring", len(units), "units.", flush=True)
    raw = out / "units"
    raw.mkdir(exist_ok=True)
    evaluated = 0
    for j, (domain, unit, case) in enumerate(units):
        path = raw / f"{j:06}.json"
        if path.exists():
            r = json.loads(path.read_text())
            assert (r["domain"], r["unit"]) == (domain, unit) and r["gold"] == case[2].tolist()
            continue
        row, _ = score(model, case, banks, rms)
        atomic(path, json.dumps(dict(domain=domain, unit=unit, **row), allow_nan=False))
        evaluated += 1
        print(j + 1, domain, flush=True)
    # Retain timing records even on a resumed launch.
    atomic(
        out / f"launch_{time.time_ns()}.json",
        json.dumps(
            dict(
                new_units=evaluated,
                this_launch_s=time.monotonic() - begin,
                peak_bytes=t.cuda.max_memory_allocated(),
            )
        ),
    )
    atomic(
        out / "complete.json",
        json.dumps(
            dict(
                count=len(units),
                new_units=evaluated,
                this_launch_s=time.monotonic() - begin,
                peak_bytes=t.cuda.max_memory_allocated(),
            )
        ),
    )
    print("Completed", out)


if __name__ == "__main__":
    main()
