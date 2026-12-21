"""Held-out attention diagnostics. Called only after the direction sets are frozen."""

import math

import torch as t

from static_direction_kv.codec import Codec


def queries(q, g):
    # One query per independent lookup question, or up to 32 spaced language positions.
    take = q[:, :, -1:] if q.shape[0] > 1 else q[:, :, :: max(1, q.shape[2] // 32)]
    return take.transpose(0, 1).reshape(g, -1, q.size(-1)).contiguous()


def teacher(q, pk, cut):
    x = queries(q, len(pk))
    vals, idx = ((x @ pk[:, 8:cut].mT) / math.sqrt(x.size(-1))).topk(5)
    return x, vals, idx


def fidelity(witness, pk, cut):
    x, vals, idx = witness
    scores = (x @ pk[:, 8:cut].mT) / math.sqrt(x.size(-1))
    winners = scores.argmax(-1)
    new = scores.gather(-1, idx)
    delta = (new[:, :, :1] - new[:, :, 1:]) - (vals[:, :, :1] - vals[:, :, 1:])
    return t.stack([(winners == idx[:, :, 0]).float().mean(), delta.square().mean()])


def check_packed(c, q, k, start):
    p = t.arange(start, start + k.size(1), device=k.device)
    coded = c.pack(k, p)
    h = c.unpack(coded)
    if not t.equal(c.quantize(c.encode(k, p)), h):
        raise ArithmeticError("Packed coefficient mismatch")
    assert (c.alloc.sum(1) == 8 * coded.shape[-1]).all()
    direct = c.scores(q, h, start=start)
    ref = q @ c.reconstruct(h, p).mT / math.sqrt(q.size(-1))
    # FP32 cancellation on near-zero scores can produce poor elementwise relative error.
    rel = float((direct - ref).norm() / ref.norm().clamp_min(1e-8))
    if not rel < 5e-4:
        raise ArithmeticError(f"FP32 relative score error {rel}")
    double = Codec(
        c.w, c.mu.double(), c.enc.double(), c.dec.double(), c.scale.double(), c.alloc, c.base
    )
    direct64 = double.scores(q.double(), h.double(), start=start)
    ref64 = q.double() @ double.reconstruct(h.double(), p).mT / math.sqrt(q.size(-1))
    t.testing.assert_close(direct64, ref64, rtol=1e-9, atol=1e-9)
    return dict(
        start=start,
        count=len(p),
        key_bytes=coded.shape[-1],
        fp32_relative_norm=rel,
        fp32_max_abs=float((direct - ref).abs().max()),
        fp64_max_abs=float((direct64 - ref64).abs().max()),
    )
