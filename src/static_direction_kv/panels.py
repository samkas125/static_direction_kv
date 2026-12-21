"""Fixed and jittered test catalogs and disjoint 16K natural text."""

import hashlib
import json
import random
import tarfile

import torch as t

from static_direction_kv.corpora import (
    CODE_UNITS,
    COLORS,
    calibration_cases,
    catalogs,
    wiki_articles,
    wiki_text,
)
from static_direction_kv.paths import CPYTHON, RESOURCES

CTX = 16384
ARCH = json.loads((RESOURCES / "archive.json").read_text())


def digest(obj):
    return hashlib.sha256(json.dumps(obj, separators=(",", ":")).encode()).hexdigest()


def catalog(tok, seed, form):
    if form == "fixed":
        p, x, y, _, pos = catalogs(tok, seed, CTX)
        return p, x, y, pos
    if form not in ("jitter", "wording", "both"):
        raise ValueError(form)
    enc = lambda s: tok.encode(s).ids
    colors = [enc(" " + c) for c in COLORS]
    assert all(len(c) == 1 for c in colors)
    rng = random.Random(seed)
    n = 1256
    keys = rng.sample(range(10000, 100000), n)
    vals = [rng.randrange(16) for _ in range(n)]
    labs = list(range(16)) * 2
    rng.shuffle(labs)
    jr = random.Random(seed + 7170101)
    if form in ("jitter", "both"):
        targets = [jr.randrange(i * n // 32, (i + 1) * n // 32) for i in range(32)]
    else:
        targets = [int((i + 0.5) * n / 32) for i in range(32)]
    for i, v in zip(targets, labs):
        vals[i] = v
    prefix = enc(
        "Read this catalog of numbered records and their colors. Each record has one color.\n"
    )
    loc = []
    for i, k in enumerate(keys):
        loc.append(len(prefix))
        prefix += enc(f"The color for record {k} is {COLORS[vals[i]]}.\n")
    template = "\nLooking back at the catalog, the color for record {} is"
    if form in ("wording", "both"):
        template = "\nAccording to the list, record {} has the color"
    qs = [enc(template.format(keys[i])) for i in targets]
    assert len(set(map(len, qs))) == 1
    room = CTX - len(prefix) - len(qs[0])
    if not 0 <= room < 64:
        raise ValueError(f"Unexpected tokenizer or prompt length, padding {room}")
    prefix += enc("\n")[:1] * room
    return (
        t.tensor(prefix),
        t.tensor(qs),
        t.tensor([colors[v][0] for v in labs]),
        t.tensor([loc[i] for i in targets]),
    )


def natural_stream(tok, domain):
    if domain == "prose":
        old = set(ARCH["old_prose"])
        for i, text in wiki_articles("train"):
            if i < 23000 or str(i) in old or len(text) < CTX * 2:
                continue
            ids = tok.encode(" = " + text).ids
            if len(ids) >= CTX + 1:
                yield str(i), t.tensor(ids[: CTX + 1])
    else:
        assert domain == "code"
        old = set(ARCH["old_code"]) | {"inspect.py", "argparse.py"}
        banned = tuple(s for u in CODE_UNITS for s in u)
        prefix = "cpython-3.13.0/Lib/"
        with tarfile.open(CPYTHON, "r:gz") as z:
            names = []
            pieces = []
            n = 0
            for member in sorted(z.getmembers(), key=lambda x: x.name):
                if (
                    not member.isfile()
                    or not member.name.startswith(prefix)
                    or not member.name.endswith(".py")
                ):
                    continue
                name = member.name[len(prefix) :]
                if (
                    name in old
                    or name.startswith(banned)
                    or any(s.startswith("test") for s in name.split("/"))
                ):
                    continue
                text = z.extractfile(member).read().decode("utf8", errors="replace")
                names.append(name)
                pieces.append(text)
                n += len(text)
                if n < 40000:
                    continue
                ids = tok.encode("\n\n".join(pieces)).ids
                if len(ids) >= CTX + 1:
                    yield "+".join(names), t.tensor(ids[: CTX + 1])
                    names = []
                    pieces = []
                    n = 0


def prepare(model, draw, stage, docs, refit_basis):
    """First 14 units/domain reserved for five calibration draws, then 4 pilot units."""
    assert 0 <= draw < 5
    val = model.tokenizer.encode(wiki_text("validation")).ids
    ref = ARCH["cal"]
    assert digest(val[:2048]) == ref["fit_hash"]
    assert digest(val[4096 : 4096 + CTX]) == ref["validation_span_hash"]
    off = (20480 + (draw - 1) * 2048) if refit_basis and draw else 0
    fit = t.tensor(val[off : off + 2048]).reshape(2, 1024)
    seeds = ref["lookup"] if not draw else list(range(350000 + draw * 10, 350004 + draw * 10))
    cal = list(calibration_cases(model, CTX, seeds, val))
    if draw == 0:
        for s in seeds:
            assert (
                digest([v.tolist() for v in catalogs(model.tokenizer, s, CTX)[:3]])
                == ref["lookup_hashes"][str(s)]
            )
        assert digest(t.cat((cal[5][0], cal[5][1][0])).tolist()) == ref["code_hash"]
    dev = []
    manifest = {
        "fit": digest(fit.tolist()),
        "catalog_seeds": seeds,
        "calibration": {},
        "evaluation": {},
    }

    def inputs(z):
        return z[: CTX - 96], z[None, CTX - 96 : CTX]

    for j, d in enumerate(["prose", "code"]):
        start = 0 if draw == 0 else 2 + (draw - 1) * 3
        size = 2 if not draw else 3
        test = 14 if stage != "confirm" else 18
        pool = natural_stream(model.tokenizer, d)
        count = max(start + size, test + docs if docs else 0)
        try:
            units = [next(pool) for _ in range(count)]
        except StopIteration as e:
            raise RuntimeError(
                f"Insufficient unused {d} for requested panel. Reduce --docs before locking."
            ) from e
        finally:
            pool.close()
        manifest["calibration"][d] = [name for name, _ in units[start : start + size]]
        cal.extend(inputs(z) for _, z in units[start : start + 2])
        if draw:
            cal[4 + j] = inputs(units[start + 2][1])
        for name, z in units[test : test + docs]:
            manifest["evaluation"][d + ":" + name] = digest(z.tolist())
            dev.append((d, name, (z[:-129], z[None, -129:-1], z[-128:], None)))
    assert len(cal) == 10
    manifest["units"] = [digest([p.tolist(), x.tolist()]) for p, x in cal]
    assert len(set(manifest["units"])) == 10
    return fit, cal, dev, manifest
