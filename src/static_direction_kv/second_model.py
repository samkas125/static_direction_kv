"""The same protocol on a second model family (Llama-3.1-8B, else Mistral-7B-v0.3).

Assumptions, fixed before any result (no archived protocol exists for these models):
- Text is tokenized without special tokens and BOS is put once at the start of every prompt. A
  natural-text window of n tokens is BOS plus n - 1 text tokens.
- Catalog pieces are encoded separately as for Qwen. SentencePiece tokenizers prepend a word
  marker to every call, so there a piece is encoded after a newline anchor that is then removed.
- A colour must be one token after a space; missing ones are replaced in REPLACEMENTS order.
- Records per catalog are as many as fit the context; "\n" tokens pad to the exact length.
- Slot plan: width 80 and 384 bits in every layer, per-head bits from Codec.build.
- Only the six original calibration units enter the selectors (as engine.py does). Draw 1 takes
  its prose and code spans from natural_stream unit 4 of each domain, as panels.prepare does.
"""

import random
import tarfile
from collections import Counter
from types import SimpleNamespace

import torch as t

from static_direction_kv import engine
from static_direction_kv.corpora import COLORS, wiki_text
from static_direction_kv.panels import natural_stream
from static_direction_kv.paths import CPYTHON, INPUTS

MODEL_DIR = INPUTS / "second_model"
CTX = 16384
BITS = 384
PLAN = (80, BITS)
SELECTED = ("parent", "a0", "diag", "top")
SKIP = 26  # units per domain used by earlier studies, as experiments/language skips
DRAW_SEEDS = {0: (229001, 229002, 229003, 229004), 1: (350010, 350011, 350012, 350013)}
REPLACEMENTS = (
    "cyan magenta beige navy teal lime maroon olive tan coral amber ivory crimson indigo "
    "scarlet turquoise lavender bronze copper ruby emerald peach rose sand"
).split()


class Plain:
    """tokenizers.Tokenizer whose encode never adds special tokens."""

    def __init__(self, tok):
        self.tok = tok

    def encode(self, text, **_):
        return self.tok.encode(text, add_special_tokens=False)

    def ids(self, text):
        return self.encode(text).ids

    def decode(self, ids):
        return self.tok.decode(ids, skip_special_tokens=False)


class Pieces(Plain):
    """Encodes a piece as it would be tokenized in the middle of a text."""

    def __init__(self, tok):
        super().__init__(tok)
        self.marked = tok.encode("a", add_special_tokens=False).tokens[0].startswith("\u2581")

    def mid(self, text):
        if not self.marked:
            return self.ids(text)
        for anchor in ("\n", "."):
            head, full = self.ids(anchor), self.ids(anchor + text)
            if full[: len(head)] == head:
                return full[len(head) :]
        raise ValueError(f"Cannot encode {text!r} inside a text")


def colours(tok):
    """16 labels that are one token after a space, and their ids."""
    pieces = Pieces(tok)
    chosen = {}
    for name in (*COLORS, *REPLACEMENTS):
        ids = pieces.mid(" " + name)
        if len(ids) == 1 and pieces.decode(ids).strip() == name:
            chosen[name] = ids[0]
        if len(chosen) == 16:
            return list(chosen), list(chosen.values())
    raise ValueError(f"Only {len(chosen)} single-token colour labels")


def catalog(tok, bos, seed, form="both", ctx=CTX):
    """panels.catalog for any tokenizer. (prefix, questions [32, s], gold, positions)."""
    if form not in ("fixed", "both"):
        raise ValueError(form)
    pieces = Pieces(tok)
    names, ids = colours(tok)
    intro = "Read this catalog of numbered records and their colors. Each record has one color.\n"
    template = {
        "fixed": "\nLooking back at the catalog, the color for record {} is",
        "both": "\nAccording to the list, record {} has the color",
    }[form]
    newline = pieces.mid("\n")
    assert len(newline) == 1

    def line(key, colour):
        return f"The color for record {key} is {names[colour]}.\n"

    size = len(pieces.mid(line(54321, 0)))
    n = (ctx - 1 - len(pieces.ids(intro)) - len(pieces.mid(template.format(54321)))) // size
    for _ in range(200):
        rng = random.Random(seed)
        keys = rng.sample(range(10000, 100000), n)
        vals = [rng.randrange(16) for _ in range(n)]
        labs = list(range(16)) * 2
        rng.shuffle(labs)
        jr = random.Random(seed + 7170101)
        if form == "both":
            targets = [jr.randrange(i * n // 32, (i + 1) * n // 32) for i in range(32)]
        else:
            targets = [int((i + 0.5) * n / 32) for i in range(32)]
        for i, v in zip(targets, labs):
            vals[i] = v
        # Questions must have equal length: redraw target ids off the modal tokenization.
        width = lambda k: len(pieces.mid(template.format(k)))
        modal = Counter(map(width, keys)).most_common(1)[0][0]
        used = set(keys)
        for i in targets:
            while width(keys[i]) != modal:
                new = rng.randrange(10000, 100000)
                if new not in used:
                    used.add(new)
                    keys[i] = new
        prefix = [bos, *pieces.ids(intro)]
        loc, text = [], [intro]
        for k, v in zip(keys, vals):
            loc.append(len(prefix))
            text.append(line(k, v))
            prefix += pieces.mid(text[-1])
        questions = [template.format(keys[i]) for i in targets]
        qs = [pieces.mid(q) for q in questions]
        room = ctx - len(prefix) - modal
        if 0 <= room < 64:
            break
        n += -1 if room < 0 else 1
    else:
        raise ValueError(f"No record count fills context {ctx}")
    assert all(len(q) == modal for q in qs)
    prefix += newline * room
    expected = "".join(text) + "\n" * room
    for q, s in zip(qs, questions):
        if pieces.decode(prefix[1:] + q) != expected + s:
            raise ValueError("Concatenated ids do not decode to the intended catalog")
    return (
        t.tensor(prefix),
        t.tensor(qs),
        t.tensor([ids[v] for v in labs]),
        t.tensor([loc[i] for i in targets]),
    )


def bos_id(model):
    bos = model.conf["bos_token_id"]
    assert isinstance(bos, int)
    return bos


def window(bos, ids, ctx):
    """BOS plus the first ctx - 1 ids."""
    assert len(ids) >= ctx - 1
    return [bos, *ids[: ctx - 1]]


def calibration(model, draw, ctx=CTX):
    """fit ids [2, 1024] and the six (prefix, question) pairs: four lookup, prose, code."""
    bos, tok = bos_id(model), Plain(model.tokenizer)
    val = tok.ids(wiki_text("validation"))
    fit_ids = t.tensor([window(bos, val[i * 1023 :], 1024) for i in range(2)])
    cases = [catalog(model.tokenizer, bos, s, "fixed", ctx)[:2] for s in DRAW_SEEDS[draw]]
    if draw == 0:
        with tarfile.open(CPYTHON, "r:gz") as arc:
            code = "\n\n".join(
                arc.extractfile("cpython-3.13.0/Lib/" + n).read().decode("utf-8")
                for n in ("inspect.py", "argparse.py")
            )
        spans = [val[4096:], tok.ids(code)]
    else:
        spans = []
        for domain in ("prose", "code"):
            stream = natural_stream(tok, domain)
            spans.append([next(stream) for _ in range(5)][-1][1].tolist())
            stream.close()
    for span in spans:
        z = window(bos, span, ctx)
        cases.append((t.tensor(z[:-96]), t.tensor([z[-96:]])))
    return fit_ids, cases


def documents(model, domain, count=8, scored=1024, ctx=CTX):
    """(domain, name, (p, x, y, None)) from the stream units after the first SKIP."""
    bos = bos_id(model)
    stream = natural_stream(Plain(model.tokenizer), domain)
    out = []
    for i, (name, ids) in enumerate(stream):
        if i >= SKIP:
            z = t.tensor(window(bos, ids.tolist(), ctx + 1))
            start = ctx - scored
            out.append((domain, name, (z[:start], z[None, start:ctx], z[start + 1 :], None)))
        if len(out) == count:
            stream.close()
            return out
    raise RuntimeError(f"Only {len(out)} unused {domain} documents")


def second_model_methods(model, draw=0, cache=None, inputs=None):
    """{name: CodecMethod} for parent, a0, diag, top at 16K and 384 bits."""
    fit_ids, cases = calibration(model, draw) if inputs is None else inputs
    basis = engine.prepare_basis(
        model, draw=draw, ctx=CTX, fit_ids=fit_ids, cache=cache, cases=cases
    )["mra"]
    plan = [PLAN] * model.layers
    return engine.maps_from_basis(model, basis, SELECTED, BITS, plan)[0]


def compare(model, hidden, ref_hidden, chunk=512):
    """Per-position top-1 agreement and KL(reference || ours), both through the model's head."""
    agree, kl = [], []
    for a, b in zip(hidden.split(chunk), ref_hidden.split(chunk)):
        ours, ref = (
            t.nn.functional.linear(z.to(model.device, model.dtype), model.head).float()
            for z in (a, b)
        )
        lp, lr = ours.log_softmax(-1), ref.log_softmax(-1)
        agree.append(ours.argmax(-1) == ref.argmax(-1))
        kl.append((lr.exp() * (lr - lp)).sum(-1))
    return SimpleNamespace(agreement=float(t.cat(agree).float().mean()), kl=float(t.cat(kl).mean()))


def validate(model, prompts, references, tail=96):
    """Compare prefill and cached-decode paths with reference post-norm hidden states."""
    rows = []
    for ids, ref in zip(prompts, references, strict=True):
        ids = ids.to(model.device)
        x = model.prefill(ids[None])[1][0]
        full = compare(model, model.norm(x, "norm.weight"), ref)
        prefix = model.prefill(ids[None, :-tail])[0]
        logits = model.decode(ids[None, -tail:], prefix, None)[0]
        target = t.nn.functional.linear(ref[-tail:].to(model.device, model.dtype), model.head)
        lp, lr = logits.log_softmax(-1), target.float().log_softmax(-1)
        cached = dict(
            agreement=float((logits.argmax(-1) == target.argmax(-1)).float().mean()),
            kl=float((lr.exp() * (lr - lp)).sum(-1).mean()),
        )
        rows.append(dict(length=len(ids), prefill=vars(full), decode=cached))
        del prefix
    passed = all(
        r[path]["agreement"] >= 0.99 and r[path]["kl"] < 1e-3
        for r in rows
        for path in ("prefill", "decode")
    )
    return dict(passed=passed, prompts=rows)
