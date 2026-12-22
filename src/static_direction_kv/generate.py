"""Greedy decoding of several compressed key caches side by side on one shared dense prefill.

Row 0 is always "dense". All rows step together through model.layer; positions are absolute and
tokens generated after the prefill keep dense keys. The prompt's values are stored once per layer.
Each row's new values are copied behind them just before its attention call, so attention is one
SDPA call per row and layer (batch = KV groups, the group's heads as the query sequence) and no
head is ever repeated. That copy replaces a single [rows*groups] call, which would need one copy
of the prompt values per row. Finished rows are padded with token 0 and skip attention.

Memory (bf16, 36 layers, 8 KV heads, width 128, 32768 positions): one key or value cache is
2.25 GiB, so 6 rows (dense included) hold 13.5 GiB of keys plus 2.25 GiB of shared values, and
7 rows 18 GiB. The float32 dense prefill peaks at 6.75 GiB and is freed layer by layer as the
caches are built. Weights, stored queries and 2 GiB of working memory come on top of the caches;
generate() raises MemoryError before the prefill if the total cannot fit on the GPU.
"""

from collections.abc import Mapping

import torch as t
from torch.nn import functional as F

from static_direction_kv.engine import QUERY_TOKENS, prefill_with_queries

HEADROOM = 2 * 1024**3


def footprint(model, n, max_new, rows, queries=0):
    """Peak bytes of the caches for an n-token prefix: the larger of prefill and decoding."""
    size = 4 if model.dtype == t.float32 else 2
    unit = model.layers * model.groups * model.width
    stored_queries = unit * (model.heads // model.groups) * min(queries, n) * 4
    prefill = unit * n * (4 + size)
    decode = unit * size * ((n + max_new) * (rows + 1) + rows * max_new)
    return max(prefill, decode) + stored_queries


def _check_memory(model, n, max_new, rows, queries):
    if t.device(model.device).type != "cuda":
        return
    need = footprint(model, n, max_new, rows, queries) + HEADROOM
    cached = t.cuda.memory_reserved(model.device) - t.cuda.memory_allocated(model.device)
    free = t.cuda.mem_get_info(model.device)[0] + cached
    if need > free:
        raise MemoryError(
            f"generate() needs about {need / 1024**3:.1f} GiB for {rows} rows at {n + max_new} "
            f"positions, {free / 1024**3:.1f} GiB free. Use fewer methods or a shorter context."
        )


def _build_caches(model, prefix, queries, methods, max_new):
    """Per layer: keys [rows, G, n+max_new, d], shared values [G, n+max_new, d], new values."""
    rows, g, d = len(methods) + 1, model.groups, model.width
    n = prefix[0][0].shape[-2]
    kw = dict(dtype=model.dtype, device=model.device)
    caches = []
    for layer in range(model.layers):
        pk, pv = prefix[layer]
        prefix[layer] = None
        keys = t.empty((rows, g, n + max_new, d), **kw)
        keys[0, :, :n] = pk
        for row, method in enumerate(methods.values(), 1):
            if method.needs_queries:
                m = getattr(method, "query_tokens", QUERY_TOKENS)
                out = method.keys(layer, pk, methods.cut, q=queries[layer][:, :, -m:])
            else:
                out = method.keys(layer, pk, methods.cut)
            keys[row, :, :n] = out
            del out
        values = t.empty((g, n + max_new, d), **kw)
        values[:, :n] = pv
        caches.append((keys, values, t.empty((rows, g, max_new, d), **kw)))
        if queries is not None:
            queries[layer] = None
        del pk, pv
    return caches


class _Methods(dict):
    """Ordered {name: KeyMethod} without "dense", with the end of the compressed region."""

    def __init__(self, methods, cut):
        if not isinstance(methods, Mapping):
            methods = {m.name: m for m in methods}
        super().__init__((k, v) for k, v in methods.items() if k != "dense")
        self.cut = cut


class _Row:
    def __init__(self):
        self.ids, self.text, self.done = [], None, False

    def push(self, token, tokenizer, stop_ids, stop_strings):
        if token in stop_ids:
            self.done = True
            return
        self.ids.append(token)
        if not stop_strings:
            return
        text = tokenizer.decode(self.ids)
        hits = [i for i in (text.find(s) for s in stop_strings) if i >= 0]
        if hits:
            end = min(hits)
            self.text, self.done = text[:end], True
            while self.ids and len(tokenizer.decode(self.ids)) > end:
                self.ids.pop()


@t.inference_mode()
def generate(model, ids, methods, cut, max_new, stop_ids=(), stop_strings=()):
    """Greedy continuations of the 1-D prompt `ids`: {name: {"ids": [...], "text": str}}.

    methods: {name: KeyMethod} (or a list); "dense" is always added. Keys at positions 8..cut-1
    of the prefill of ids[:-1] are compressed. ids[-1] is the first token read through the cache.
    Returned ids and text exclude the stop token and everything from a stop string onwards.
    """
    methods = _Methods(methods, cut)
    names = ["dense", *methods]
    ids = t.as_tensor(ids, dtype=t.long, device=model.device)
    n = len(ids) - 1
    if ids.ndim != 1 or n < 1 or max_new < 1:
        raise ValueError("Need a 1-D prompt of at least two tokens and max_new >= 1")
    if methods and not 8 <= cut <= n:
        raise ValueError(f"cut={cut} must lie in 8..{n}, the prefilled length")
    need = [
        getattr(m, "query_tokens", QUERY_TOKENS) for m in methods.values() if m.needs_queries
    ]  # fmt: skip
    _check_memory(model, n, max_new, len(names), max(need, default=0))
    if need:
        prefix, queries = prefill_with_queries(model, ids[None, :-1], max(need))
    else:
        prefix, queries = model.prefill(ids[None, :-1])[0], None
    caches = _build_caches(model, prefix, queries, methods, max_new)

    rows = [_Row() for _ in names]
    g, d = model.groups, model.width
    step = 0

    def attend(layer, q, k, v):
        """q [rows, heads, 1, d]; every stored key is visible to the newest token."""
        keys, values, new_values = caches[layer]
        end = n + step + 1
        out = q.new_zeros(q.shape, dtype=model.dtype)
        keys[:, :, end - 1] = k[:, :, 0]
        new_values[:, :, step] = v[:, :, 0]
        for row, state in enumerate(rows):
            if state.done:
                continue
            values[:, n:end] = new_values[row, :, : step + 1]
            heads = q[row].to(model.dtype).reshape(g, 1, model.heads // g, d)
            y = F.scaled_dot_product_attention(
                heads, keys[row, :, None, :end], values[:, None, :end]
            )
            out[row] = y.reshape(model.heads, 1, d)
        return out

    tokens = ids[-1].repeat(len(names))
    for step in range(max_new):
        x = model.embed[tokens][:, None].float()
        position = t.tensor([n + step], device=model.device)
        for layer in range(model.layers):
            x = model.layer(layer, x, position, attend)
        last = model.norm(x[:, -1], "norm.weight").to(model.dtype)
        best = F.linear(last, model.head).float().argmax(-1).tolist()
        for state, token in zip(rows, best):
            if not state.done:
                state.push(token, model.tokenizer, stop_ids, stop_strings)
        if all(state.done for state in rows):
            break
        tokens = t.tensor([0 if s.done else s.ids[-1] for s in rows], device=model.device)

    return {
        name: dict(
            ids=state.ids,
            text=model.tokenizer.decode(state.ids) if state.text is None else state.text,
        )
        for name, state in zip(names, rows)
    }
