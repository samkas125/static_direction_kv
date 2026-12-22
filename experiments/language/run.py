"""Language-modelling quality on held-out prose and code, 1,024 scored tokens per document.

Each domain has 32 documents: 15,360 prefix tokens and 1,024 scored tokens (16,384 in total).
The first 26 units per domain of panels.natural_stream were used by earlier studies and are
skipped. If CPython has too few further units, the pinned Django and then SymPy sdists (both BSD)
top it up, grouped the same way. Smoke runs (--limit) use the units after the evaluation ones.
"""

import tarfile
from itertools import chain, islice
from urllib.request import urlopen

import torch as t
from tokenizers import Tokenizer

from static_direction_kv import engine
from static_direction_kv.panels import digest, natural_stream
from static_direction_kv.paths import INPUTS
from static_direction_kv.runs import hash_file

CTX, SCORED, DOCS, SKIP = 16384, 1024, 32, 26
PREFIX = CTX - SCORED
DOMAINS = ("prose", "code")
OURS = ("parent", "a0", "diag", "top")
PYPI = "https://files.pythonhosted.org/packages/"
# (name, version, sha256, url below PYPI, package folder inside the archive)
SDISTS = (
    (
        "django",
        "5.1.4",
        "de450c09e91879fa5a307f696e57c851955c910a438a35e6b4c895e86bedc82a",
        "d3/e8/536555596dbb79f6e77418aeb40bdc1758c26725aba31919ba449e6d5e6a/Django-5.1.4.tar.gz",
        "Django-5.1.4/django/",
    ),
    (
        "sympy",
        "1.13.3",
        "b27fd2c6530e0ab39e275fc9b683895367e51d5da91baa8d3d64db2565fec4d9",
        "11/8a/5a7fd6284fa8caac23a26c9ddf9c30485a48169344b4bd3b0f02fef1890f/sympy-1.13.3.tar.gz",
        "sympy-1.13.3/sympy/",
    ),
)


def fetch(url, sha):
    """Download a pinned sdist into inputs/ once and verify it on every use."""
    target = INPUTS / url.rsplit("/", 1)[1]
    if not target.exists():
        INPUTS.mkdir(exist_ok=True)
        part = target.with_name(target.name + ".part")
        with urlopen(PYPI + url, timeout=90) as stream:
            part.write_bytes(stream.read())
        part.replace(target)
    if hash_file(target) != sha:
        raise ValueError(f"{target} does not match its pinned SHA-256")
    return target


def package_units(tok, path, folder):
    """(names, ids) groups of non-test modules, grouped like natural_stream's code domain."""
    with tarfile.open(path, "r:gz") as z:
        names, pieces, n = [], [], 0
        for member in sorted(z.getmembers(), key=lambda x: x.name):
            if not (member.isfile() and member.name.startswith(folder)):
                continue
            name = member.name[len(folder) :]
            if not name.endswith(".py") or any(s.startswith("test") for s in name.split("/")):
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
                names, pieces, n = [], [], 0


def cpython_units(tok):
    return islice(natural_stream(tok, "code"), SKIP, None)


def code_units(tok):
    """(source, unit id, ids): unused CPython groups, then the sdists (fetched only if reached)."""
    for name, ids in cpython_units(tok):
        yield "cpython", name, ids
    for source, _, sha, url, folder in SDISTS:
        for name, ids in package_units(tok, fetch(url, sha), folder):
            yield source, f"{source}:{name}", ids


def stream(tok, domain):
    if domain == "code":
        return code_units(tok)
    return (("wikitext", u, ids) for u, ids in islice(natural_stream(tok, "prose"), SKIP, None))


def case(ids):
    """(prefix, inputs [1, 1024], targets, None) from CTX + 1 token ids."""
    return ids[:PREFIX].clone(), ids[None, PREFIX:CTX].clone(), ids[PREFIX + 1 : CTX + 1], None


def documents(tok, limit=None):
    """[(domain, unit, case)] alternating domains, and the units used per source."""
    start = 0 if limit is None else DOCS
    count = DOCS if limit is None else min(DOCS, -(-limit // 2))
    per_domain, sources = [], {}
    for domain in DOMAINS:
        found = list(islice(stream(tok, domain), start, start + count))
        if len(found) != count:
            raise RuntimeError(f"Only {len(found)} of {count} {domain} documents are available")
        for source, _, _ in found:
            sources[source] = sources.get(source, 0) + 1
        per_domain.append([(domain, unit, case(ids)) for _, unit, ids in found])
    return list(chain(*zip(*per_domain)))[:limit], sources


def available(tok):
    """Unused units per source. Downloads the sdists, needs only the tokenizer."""
    print(f"Needed per domain: {DOCS}. Units after the first {SKIP} of each stream:")
    print("prose wikitext", sum(1 for _ in stream(tok, "prose")), flush=True)
    print("code cpython", sum(1 for _ in cpython_units(tok)), flush=True)
    for source, version, sha, url, folder in SDISTS:
        count = sum(1 for _ in package_units(tok, fetch(url, sha), folder))
        print(f"code {source}=={version} {count}", flush=True)


def slim(row):
    """Keep per-token nll, kl (6 significant digits) and agreement."""
    for name, r in row["results"].items():
        row["results"][name] = {
            "nll": [float(f"{v:.6g}") for v in r["nll"]],
            "kl": [float(f"{v:.6g}") for v in r["kl"]],
            "agree": r["agree"],
        }
    return row


@t.inference_mode()
def main(argv=None):
    a = engine.script_parser(__doc__)
    a.add_argument("--list", action="store_true", help="Print available document counts and exit")
    a.add_argument("--external", help="Baseline name; default: the one experiments/baselines chose")
    o = a.parse_args(argv)
    if o.list:
        return available(Tokenizer.from_file(str(o.model / "tokenizer.json")))
    from static_direction_kv import baselines

    external = o.external or baselines.load_selected(o.root)
    model = engine.script_setup(o)
    units, sources = documents(model.tokenizer, o.limit)
    cut = engine.cut_for(PREFIX)
    cache = o.root / "cache"
    methods = engine.standard_methods(model, draw=0, names=OURS, ctx=CTX, cache=cache)
    methods[external] = baselines.make(external, model, ctx=CTX, cache=cache)
    config = engine.script_config(
        o,
        ctx=CTX,
        cut=cut,
        scored=SCORED,
        draw=0,
        external=external,
        methods={n: m.bits for n, m in methods.items()},
        sources=sources,
        sdists={s[0]: dict(version=s[1], sha256=s[2]) for s in SDISTS if s[0] in sources},
        documents={f"{d}:{u}": digest([v.tolist() for v in c[:3]]) for d, u, c in units},
    )
    run = engine.Run(o.root, engine.experiment_name(o, "language"), "main", config)
    run.units(units, lambda c: slim(engine.evaluate(model, c, methods, cut)))
    run.complete()


if __name__ == "__main__":
    main()
