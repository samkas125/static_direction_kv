"""Reference costs, reconstruction and output metrics from the archived 4B study."""

import torch as t

PROTECTED = 8
GLOBAL = 16384


def table_cost(w, rank, cut):
    """Nominal MACs per query head. Direct reference pads to complete smallest pages."""
    page = int(w.min())
    start = PROTECTED // page * page
    end = (cut + page - 1) // page * page
    counts = (cut - 1) // w - start // w + 1
    proj = int(2 * counts.sum())
    nominal = (cut - PROTECTED) * rank + (rank + 1) * proj
    padded = (end - start) * rank + (rank + 1) * proj
    # The global reference can execute a single dot product with no page padding.
    return nominal, nominal if len(w.unique()) == 1 and page == GLOBAL else padded


def reconstruct(pk, codec, cut, mode):
    if mode == "dense":
        return pk
    if mode.startswith("channel"):
        n = cut
        x = pk[:, :n].reshape(pk.shape[0], -1, 64, pk.shape[-1])
        mn = x.amin(2, keepdim=True)
        step = (x.amax(2, keepdim=True) - mn).clamp_min(1e-7) / (2 ** int(mode[-1]) - 1)
        recon = (((x - mn) / step).round() * step.half().float() + mn.half().float()).flatten(1, 2)
        return t.cat((pk[:, :PROTECTED], recon[:, PROTECTED:], pk[:, cut:]), 1)
    pos = t.arange(PROTECTED, cut, device=pk.device)
    h = codec.encode(pk[:, PROTECTED:cut], pos)
    if mode != "rankonly":
        h = codec.quantize(h)
    return t.cat((pk[:, :PROTECTED], codec.reconstruct(h, pos), pk[:, cut:]), 1)


def get_keys(prefix, cut, mode, codecs=None):
    if mode == "dense":
        return None
    return [
        reconstruct(k, None if codecs is None else codecs[layer], cut, mode)
        for layer, (k, _) in enumerate(prefix)
    ]


def metrics(logits, gold, dense):
    lp = logits.log_softmax(-1)
    ref = dense.log_softmax(-1)
    return dict(
        nll=(-lp.gather(1, gold[:, None])[:, 0]).tolist(),
        kl=(ref.exp() * (ref - lp)).sum(-1).tolist(),
        pred=logits.argmax(-1).tolist(),
        correct=(logits.argmax(-1) == gold).int().tolist(),
        agree=(logits.argmax(-1) == dense.argmax(-1)).int().tolist(),
    )
