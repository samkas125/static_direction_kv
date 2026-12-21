"""Deterministic input definitions. Nothing from the held-out set fits codecs."""

import random
import re
import tarfile

import pyarrow.parquet as pq
import torch as t

from static_direction_kv.paths import CPYTHON, WIKI

COLORS = "red blue green gold yellow pink orange white brown black gray purple silver violet dark light".split()
CODE_UNITS = (
    ("argparse.py", "optparse.py", "getopt.py"),
    ("ast.py", "_ast_unparse.py", "tokenize.py", "inspect.py"),
    ("dataclasses.py", "enum.py", "functools.py"),
    ("pathlib/", "glob.py", "shutil.py"),
    ("http/", "urllib/"),
    ("asyncio/",),
    ("email/",),
    ("unittest/", "doctest.py"),
)


def wiki_text(split):
    return "\n\n".join(
        text
        for path in sorted(WIKI.glob(f"{split}-*.parquet"))
        for text in pq.read_table(path)["text"].to_pylist()
    )


def wiki_articles(split):
    return enumerate(re.split(r"(?m)^ = (?=[^=])", wiki_text(split)))


def catalogs(tok, seed, context, legacy=False):
    enc = lambda text: tok.encode(text).ids
    rng = random.Random(seed)
    choices = [enc(" " + c) for c in COLORS]
    assert all(len(c) == 1 for c in choices)
    count = 256 if legacy else (312 if context == 4096 else 1256)
    keys = rng.sample(range(10000, 100000), count)
    targets = list(range(1, 256, 8)) if legacy else [int((i + 0.5) * count / 32) for i in range(32)]
    vals = [rng.randrange(len(COLORS)) for _ in keys]
    balanced = list(range(len(COLORS))) * 2
    rng.shuffle(balanced)
    for i, v in zip(targets, balanced):
        vals[i] = v

    def key(i):
        return f"The color for record {keys[i]} is"

    prefix = enc(
        "Read this catalog of numbered records and their colors. Each record has one color.\n"
    )
    loc = []
    for i in range(len(keys)):
        loc.append(len(prefix))
        prefix += enc(key(i) + " " + COLORS[vals[i]] + ".\n")
    questions = t.tensor([enc("\nLooking back at the catalog, " + key(i).lower()) for i in targets])
    if not legacy:
        # Make the prefix plus each question exactly the advertised context.
        remaining = context - len(prefix) - questions.shape[1]
        assert 0 <= remaining < 32, (len(prefix), context, remaining)
        prefix += [enc("\n")[0]] * remaining
    return (
        t.tensor(prefix),
        questions,
        t.tensor([choices[vals[i]][0] for i in targets]),
        t.tensor(choices).flatten(),
        t.tensor([loc[i] for i in targets]),
    )


def fresh_prose(tok, ctxs, count):
    pool = ((idx, text) for idx, text in wiki_articles("train") if idx >= 10000)
    for ctx in sorted(ctxs, reverse=True):
        filled = 0
        for idx, text in pool:
            if len(text) < ctx * 3:
                continue
            ids = tok.encode(" = " + text).ids
            if len(ids) >= ctx + 1:
                yield ctx, str(idx), t.tensor(ids[: ctx + 1])
                filled += 1
                if filled == count:
                    break
        if filled != count:
            raise RuntimeError(f"Only {filled} prose articles available at {ctx}")


def fresh_code(tok, count):
    """Disjoint groups of library modules, excluding the original study groups."""
    old = tuple(item for group in CODE_UNITS for item in group)
    with tarfile.open(CPYTHON, "r:gz") as src:
        prefix = "cpython-3.13.0/Lib/"
        pool = []
        for m in src.getmembers():
            if not m.isfile() or not m.name.startswith(prefix) or not m.name.endswith(".py"):
                continue
            name = m.name[len(prefix) :]
            if not name.startswith(old) and not any(
                part.startswith("test") for part in name.split("/")
            ):
                pool.append((name, m))
        parts, names, total, emitted = [], [], 0, 0
        for name, m in sorted(pool, key=lambda pair: pair[0]):
            text = src.extractfile(m).read().decode("utf-8", errors="replace")
            parts.append(text)
            names.append(name)
            total += len(text)
            if total < 40000:
                continue
            ids = tok.encode("\n\n".join(parts)).ids
            if len(ids) < 16385:
                continue
            for ctx in (4096, 16384):
                yield ctx, "+".join(names), t.tensor(ids[: ctx + 1])
            emitted += 1
            if emitted == count:
                return
            parts, names, total = [], [], 0
        raise RuntimeError(f"Only {emitted} code groups available")


def calibration_cases(q, ctx, seeds, validation):
    for seed in seeds:
        p, x, _, _, _ = catalogs(q.tokenizer, seed, ctx)
        yield p, x
    if ctx == 4096:
        return
    # Different validation tokens from the two windows used to fit the original basis.
    prose = validation[4096 : 4096 + ctx]
    assert len(prose) == ctx
    yield t.tensor(prose[:-96]), t.tensor([prose[-96:]])
    import tarfile

    with tarfile.open(CPYTHON, "r:gz") as arc:
        # Both modules are excluded from fresh_code's evaluation pool.
        code = "\n\n".join(
            arc.extractfile("cpython-3.13.0/Lib/" + n).read().decode("utf-8")
            for n in ("inspect.py", "argparse.py")
        )
    ids = q.tokenizer.encode(code).ids[:ctx]
    assert len(ids) == ctx
    yield t.tensor(ids[:-96]), t.tensor([ids[-96:]])
