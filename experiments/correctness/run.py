"""A1 numerical checks on the real model. One unit per check, nonzero exit if any fails."""

import gc
import json
import math
import sys
from functools import cached_property
from pathlib import Path

import torch as t
from torch.nn import functional as F

from static_direction_kv import engine
from static_direction_kv.checks import check_packed
from static_direction_kv.codec import Codec, frames, rotate
from static_direction_kv.corpora import wiki_text
from static_direction_kv.generate import generate

CTX = 16384
SEED = 490000
WINDOW, WINDOW_START, TAIL = 2048, 32768, 256
BOUNDARIES = (64, 512, 4096, 8192)
NEW_TOKENS = 64
OLD_KEY_BYTES = 219303936
MIN_AGREE, MAX_KL = 0.99, 1e-3
FULL_RANK_TOL, FRAME_TOL, TIE_MARGIN = 1e-3, 5e-4, 0.25


def relative(x, ref):
    return float((x - ref).norm() / ref.norm().clamp_min(1e-8))


def first_divergence(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def sequence_result(ours, ref, margins):
    """Exact match, or a top-2 logit margin below the BF16 tie bound where they first differ."""
    at = first_divergence(ours, ref)
    margin = None if at is None or at >= len(margins) else margins[at]
    passed = at is None or (margin is not None and margin < TIE_MARGIN)
    return passed, dict(first_divergence=at, margin=margin, ours=ours, reference=ref)


def top2_margin(logits):
    a, b = logits.float().topk(2).values.tolist()
    return a - b


def compare_logits(chunks):
    """chunks yields (reference, ours) logits [positions, vocab]."""
    worst, kl, agree, count = 0.0, 0.0, 0, 0
    for ref, ours in chunks:
        ref, ours = ref.float(), ours.float()
        worst = max(worst, float((ref - ours).abs().max()))
        lp, lq = ref.log_softmax(-1), ours.log_softmax(-1)
        kl += float((lp.exp() * (lp - lq)).sum())
        agree += int((ref.argmax(-1) == ours.argmax(-1)).sum())
        count += len(ref)
    return dict(positions=count, max_abs_diff=worst, mean_kl=kl / count, top1=agree / count)


def load_hf(model):
    from transformers import AutoModelForCausalLM, GenerationConfig

    hf = AutoModelForCausalLM.from_pretrained(
        model.path, torch_dtype=model.dtype, attn_implementation="sdpa", local_files_only=True
    )
    # Drop sampling, penalties and EOS from the folder's generation config: plain greedy.
    hf.generation_config = GenerationConfig(pad_token_id=0)
    return hf.to(model.device).eval()


def free(model):
    gc.collect()
    if model.device.type == "cuda":
        t.cuda.empty_cache()


class Checks:
    """Shared inputs, built on first use so that resumed or limited runs stay cheap."""

    def __init__(self, model, cache):
        self.model, self.cache = model, cache
        self.cut = engine.cut_for(CTX)

    @cached_property
    def wiki(self):
        ids = self.model.tokenizer.encode(wiki_text("validation")).ids
        return t.tensor(ids[WINDOW_START : WINDOW_START + 2 * WINDOW], device=self.model.device)

    @cached_property
    def catalog(self):
        p, x, _, _ = engine.catalog_at(self.model.tokenizer, SEED, "both", CTX)
        return t.cat((p, x[0])).to(self.model.device)

    @cached_property
    def prefill(self):
        """Prefix and the last 64 post-RoPE queries of the 16K prompt."""
        return engine.prefill_with_queries(self.model, self.catalog[None], 64)

    @cached_property
    def methods(self):
        return engine.standard_methods(
            self.model, draw=0, names=("parent", "a0"), ctx=CTX, cache=self.cache
        )

    def queries(self, layer, count):
        return self.prefill[1][layer][:, :, -count:].flatten(1, 2).float()

    def logit_chunks(self, hf, ids, keep):
        """HF against ours on the last `keep` positions: dense prefill, then decode the tail."""
        ref = hf(ids[None], use_cache=False, logits_to_keep=keep).logits[0]
        head = len(ids) - TAIL
        prefix, x = self.model.prefill(ids[None, :head])
        skip = len(ids) - keep
        for i in range(skip, head, TAIL):
            h = self.model.norm(x[0, i : min(i + TAIL, head)], "norm.weight")
            z = F.linear(h.to(self.model.dtype), self.model.head)
            yield ref[i - skip : i - skip + len(z)], z
        z, _ = self.model.decode(ids[None, head:], prefix, None)
        yield ref[-TAIL:], z

    def dense_logits(self):
        hf = load_hf(self.model)
        cases = {
            "wiki0": (self.wiki[:WINDOW], WINDOW),
            "wiki1": (self.wiki[WINDOW:], WINDOW),
            "catalog16k": (self.catalog, TAIL),
        }
        out = {
            name: compare_logits(self.logit_chunks(hf, ids, keep))
            for name, (ids, keep) in cases.items()
        }
        del hf
        free(self.model)
        passed = all(r["top1"] >= MIN_AGREE and r["mean_kl"] < MAX_KL for r in out.values())
        return passed, out

    def full_rank(self):
        m = self.model
        w = self.methods["a0"].bank[0].w
        fit_ids = engine.default_fit_ids(m)
        params = engine.fit_basis(m, fit_ids, {"mra": w}, horizon=CTX, cache=self.cache)["mra"]
        pos = t.arange(8, self.cut, device=m.device)
        layers = []
        for layer, (mu, e, dec, scale) in enumerate(params):
            k = self.prefill[0][layer][0][:, 8 : self.cut].float()
            alloc = t.full((m.groups, m.width), 6, device=m.device)
            codec = Codec(w, mu, e, dec, scale, alloc, m.theta)
            hat = codec.reconstruct(codec.encode(k, pos), pos)
            q = self.queries(layer, 8)
            layers.append(dict(key=relative(hat, k), score=relative(q @ hat.mT, q @ k.mT)))
        worst = {name: max(r[name] for r in layers) for name in ("key", "score")}
        passed = all(r[name] < FULL_RANK_TOL for r in layers for name in r)
        return passed, dict(max_relative=worst, layers=layers)

    def packed(self, name):
        rows = []
        for layer, codec in enumerate(self.methods[name].bank):
            k = self.prefill[0][layer][0][:, 8 : self.cut].float()
            rows.append(check_packed(codec, self.queries(layer, 8), k, 8))
        worst = max(r["fp32_relative_norm"] for r in rows)
        return True, dict(max_fp32_relative=worst, layers=rows)

    def rotary_frames(self):
        theta = self.model.theta
        worst = dict.fromkeys(("direct", "identity"), 0.0)
        tested = [b for b in BOUNDARIES if b + 32 <= self.cut]
        for layer, codec in enumerate(self.methods["a0"].bank):
            q = self.queries(layer, 4)
            for b in tested:
                k = self.prefill[0][layer][0][:, b - 32 : b + 32].float()
                r = check_packed(codec, q, k, b - 32)  # raises above the FP32/FP64 bounds
                worst["direct"] = max(worst["direct"], r["fp32_relative_norm"])
                a = frames(t.arange(b - 32, b + 32, device=k.device), codec.w)
                qa = rotate(q[:, :, None], -a, theta)
                same = (qa * rotate(k, -a, theta)[:, None]).sum(-1)
                worst["identity"] = max(worst["identity"], relative(same, q @ k.mT))
        passed = bool(tested) and worst["identity"] < FRAME_TOL and worst["direct"] < FRAME_TOL
        return passed, dict(boundaries=tested, max_relative=worst)

    def bit_storage(self):
        pos = t.arange(8, self.cut, device=self.model.device)
        total, exact = 0, True
        for layer, codec in enumerate(self.methods["a0"].bank):
            k = self.prefill[0][layer][0][:, 8 : self.cut].float()
            packed = codec.pack(k, pos)
            total += packed.numel() * packed.element_size()
            exact &= t.equal(codec.unpack(packed), codec.quantize(codec.encode(k, pos)))
        details = dict(bytes=total, expected=OLD_KEY_BYTES, round_trip_exact=exact)
        return total == OLD_KEY_BYTES and exact, details

    def decoding(self):
        m = self.model
        prompts = {"wiki256": self.wiki[:256], "wiki2048": self.wiki[WINDOW:]}
        prompts["catalog16k"] = self.catalog
        hf = load_hf(m)
        reference = {}
        for name, ids in prompts.items():
            out = hf.generate(
                ids[None],
                attention_mask=t.ones_like(ids[None]),
                do_sample=False,
                max_new_tokens=NEW_TOKENS,
                return_dict_in_generate=True,
                output_scores=True,
            )
            margins = [top2_margin(s[0]) for s in out.scores]
            reference[name] = (out.sequences[0, len(ids) :].tolist(), margins)
        del hf, out
        free(m)
        results, passed = {}, True
        for name, ids in prompts.items():
            ours = generate(m, ids, {}, 0, NEW_TOKENS)["dense"]["ids"]
            ok, results["dense_" + name] = sequence_result(ours, *reference[name])
            passed &= ok
        ok, results["a0_catalog16k"] = self.a0_decoding()
        return passed and ok, results

    def a0_decoding(self):
        m, ids, a0 = self.model, self.catalog, {"a0": self.methods["a0"]}
        ours = generate(m, ids, a0, self.cut, NEW_TOKENS)["a0"]["ids"]
        prefix = m.prefill(ids[None, :-1])[0]
        keys = engine.compress(m, prefix, a0, self.cut)["a0"]
        seq, margins = [int(ids[-1])], []
        for _ in range(NEW_TOKENS):
            logits = m.decode(t.tensor([seq], device=m.device), prefix, keys)[0][-1]
            margins.append(top2_margin(logits))
            seq.append(int(logits.argmax()))
        return sequence_result(ours, seq[1:], margins)

    def items(self):
        checks = {
            "dense_logits": self.dense_logits,
            "full_rank": self.full_rank,
            "packed_parent": lambda: self.packed("parent"),
            "packed_a0": lambda: self.packed("a0"),
            "rotary_frames": self.rotary_frames,
            "bit_storage": self.bit_storage,
            "decoding": self.decoding,
        }
        return [("checks", name, fn) for name, fn in checks.items()]


def finite(x):
    """JSON has no NaN or infinity."""
    if isinstance(x, dict):
        return {k: finite(v) for k, v in x.items()}
    if isinstance(x, list):
        return [finite(v) for v in x]
    return str(x) if isinstance(x, float) and not math.isfinite(x) else x


def run_check(fn):
    try:
        passed, details = fn()
    except (AssertionError, ArithmeticError) as e:
        passed, details = False, dict(error=repr(e))
    print("passed" if passed else "FAILED", flush=True)
    return dict(passed=bool(passed), details=finite(details))


@t.inference_mode()
def main(argv=None):
    o = engine.script_parser(__doc__).parse_args(argv)
    model = engine.script_setup(o)
    config = engine.script_config(
        o,
        ctx=CTX,
        catalog_seed=SEED,
        window_start=WINDOW_START,
        min_top1=MIN_AGREE,
        max_mean_kl=MAX_KL,
        full_rank_tol=FULL_RANK_TOL,
        frame_tol=FRAME_TOL,
        tie_margin=TIE_MARGIN,
    )
    name = engine.experiment_name(o, "correctness")
    run = engine.Run(o.root, name, "main", config, study=Path(__file__).resolve().parent)
    items = Checks(model, o.root / "cache").items()[: o.limit]
    run.units(items, run_check)
    run.complete()
    rows = [json.loads(p.read_text()) for p in sorted(run.raw.glob("*.json"))]
    failed = [r["unit"] for r in rows if not r["passed"]]
    if failed:
        sys.exit("Failed checks: " + ", ".join(failed))


if __name__ == "__main__":
    main()
