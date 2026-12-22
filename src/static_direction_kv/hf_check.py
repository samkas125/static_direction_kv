"""Forward-pass check against Hugging Face, with its FP32 logits as the reference.

A BF16 run differs from another BF16 run by rounding alone, so BF16 agreement says little about
correctness. The criteria are therefore:
- exact: our FP32 logits against FP32 Hugging Face, top-1 agreement >= 0.99 and mean KL < 1e-3;
- rounded: our BF16 logits are no further from that reference (mean KL) than 1.5 times Hugging
  Face's own BF16 logits.
Prompts longer than EXACT_MAX tokens get only the second test, to fit an 8B model in 40 GB.
"""

import gc

import torch as t
from torch.nn import functional as F

from static_direction_kv.qwen import Qwen

KEEP, TAIL, EXACT_MAX = 2048, 96, 4096
MIN_AGREE, MAX_KL, ROUNDING = 0.99, 1e-3, 1.5


def _free():
    gc.collect()
    if t.cuda.is_available():
        t.cuda.empty_cache()


def our_logits(path, precision, prompts, device):
    """{name: logits of the last KEEP positions}; the last TAIL go through the cached decoder."""
    model = Qwen(path, precision, device)
    out = {}
    for name, ids in prompts.items():
        ids = ids.to(model.device)
        prefix, x = model.prefill(ids[None, :-TAIL])
        hidden = model.norm(x[0, -(min(KEEP, len(ids)) - TAIL) :], "norm.weight").to(model.dtype)
        parts = [F.linear(h, model.head).float().cpu() for h in hidden.split(256)]
        parts.append(model.decode(ids[None, -TAIL:], prefix, None)[0].float().cpu())
        out[name] = t.cat(parts)
        del prefix, x, hidden
        _free()
    del model
    _free()
    return out


def hf_logits(path, dtype, prompts, device):
    from transformers import AutoModelForCausalLM

    hf = AutoModelForCausalLM.from_pretrained(
        path, torch_dtype=dtype, attn_implementation="sdpa", local_files_only=True
    )
    hf = hf.to(device).eval()
    out = {
        name: hf(ids[None].to(device), use_cache=False, logits_to_keep=min(KEEP, len(ids)))
        .logits[0]
        .float()
        .cpu()
        for name, ids in prompts.items()
    }
    del hf
    _free()
    return out


def compare(ours, ref):
    agree, kl = [], []
    for a, b in zip(ours.split(256), ref.split(256), strict=True):
        lp, lr = a.log_softmax(-1), b.log_softmax(-1)
        agree.append((a.argmax(-1) == b.argmax(-1)).float())
        kl.append((lr.exp() * (lr - lp)).sum(-1))
    worst = float((ours - ref).abs().max())
    return dict(
        positions=len(ref),
        top1=float(t.cat(agree).mean()),
        mean_kl=float(t.cat(kl).mean()),
        max_abs_diff=worst,
    )


def judge(rows):
    """rows: {prompt: {"exact": ours FP32 or None, "ours_bf16": ..., "hf_bf16": ...}}."""
    exact = [r["exact"] for r in rows.values() if r["exact"]]
    same = all(r["top1"] >= MIN_AGREE and r["mean_kl"] < MAX_KL for r in exact)
    near = all(
        r["ours_bf16"]["mean_kl"] <= ROUNDING * r["hf_bf16"]["mean_kl"] + 1e-6
        for r in rows.values()
    )
    return bool(exact) and same and near


@t.inference_mode()
def forward_check(path, prompts, device):
    """prompts {name: 1-D ids}. Returns (passed, rows). Loads and frees its own models."""
    ref = hf_logits(path, t.float32, prompts, device)
    short = {n: ids for n, ids in prompts.items() if len(ids) <= EXACT_MAX}
    exact = our_logits(path, "fp32", short, device)
    ours, hf = (
        our_logits(path, "bf16", prompts, device),
        hf_logits(path, t.bfloat16, prompts, device),
    )
    rows = {
        n: dict(
            exact=compare(exact[n], ref[n]) if n in exact else None,
            ours_bf16=compare(ours[n], ref[n]),
            hf_bf16=compare(hf[n], ref[n]),
        )
        for n in prompts
    }
    return judge(rows), rows
