"""Multirate rotary reference codec. Post-RoPE, split-half convention, row vectors."""

import math
from dataclasses import dataclass
from functools import lru_cache

import torch as t


def inv_freq(base, half, device=None, dtype=t.float32):
    """Rotary inverse frequencies. `base`: float theta, or the [half] frequencies themselves."""
    if t.is_tensor(base):
        assert base.shape == (half,)
        return base.to(device=device, dtype=dtype)
    return base ** (-t.arange(half, device=device, dtype=dtype) / half)


def schedule(mode, d=128, base=1e6, horizon=4096):
    if mode.startswith("uniform"):
        return t.full((d // 2,), int(mode[7:]), dtype=t.long)
    if mode == "global":
        return t.full((d // 2,), horizon, dtype=t.long)
    freq = inv_freq(base, d // 2, "cpu")
    raw = 64 * 2 ** (1 / freq / 64).log2().floor().clamp_min(0)
    w = t.where(64 * freq > 2 * math.pi, horizon, raw.clamp_max(horizon)).long()
    if mode == "shuffled":
        return w[t.randperm(d // 2, generator=t.Generator().manual_seed(2026))]
    if mode != "multirate":
        raise ValueError(mode)
    return w


def frames(p, w):
    return p[:, None] // w * w


def rotate(x, offsets, base=1e6):
    h = x.size(-1) // 2
    a = offsets.to(x.dtype) * inv_freq(base, h, x.device, x.dtype)
    u, v = x.chunk(2, -1)
    c, s = a.cos(), a.sin()
    return t.cat([u * c - v * s, u * s + v * c], -1)


@lru_cache(None)
def codebook(bits):
    z = t.linspace(-2.0, 2.0, 2**bits).double()
    for _ in range(320):
        edges = t.cat((t.tensor([-12.0]), (z[1:] + z[:-1]) / 2, t.tensor([12.0])))
        pdf = (-edges.square() / 2).exp() / math.sqrt(2 * math.pi)
        mass = t.special.ndtr(edges).diff()
        z = -pdf.diff() / mass
    return z.float(), float(1 - (z.square() * mass).sum())


def fit(q, k, w, horizon=4096, base=1e6):
    """q: [batch, groups, heads/group, length, d], k: [batch, groups, length, d]."""
    _, groups, n, d = k.shape
    pos = t.arange(n, device=k.device)
    loc = pos * 7919 % horizon
    anchor = frames(loc, w)
    future = loc + (((pos * 3571) % 1024) / 1024 * (horizon - loc)).long()
    k = rotate(rotate(k, -pos[:, None], base), loc[:, None] - anchor, base)
    q = rotate(rotate(q, -pos[:, None], base), future[:, None] - anchor, base)
    x = k[:, :, 8:].transpose(0, 1).reshape(groups, -1, d).double()
    y = q.transpose(0, 1).reshape(groups, -1, d).double()
    mu = x.mean(1, keepdim=True)
    x = x - mu
    c = y.mT @ y / y.shape[1]
    ridge = c.diagonal(dim1=1, dim2=2).mean(-1)[:, None, None] * 1e-4
    l = t.linalg.cholesky(c + t.eye(d, device=c.device) * ridge)
    u = t.linalg.eigh(l.mT @ (x.mT @ x) @ l).eigenvectors.flip(-1)
    e = l @ u
    scale = (
        ((k[:, :, 8:] - mu.float()) @ e.float())
        .square()
        .mean((0, 2), keepdim=True)
        .clamp_min(1e-12)
        .sqrt()[0]
    )
    return mu.float(), e.float(), t.linalg.inv(e).float(), scale


@dataclass
class Codec:
    w: t.Tensor
    mu: t.Tensor
    enc: t.Tensor
    dec: t.Tensor
    scale: t.Tensor
    alloc: t.Tensor
    base: float | t.Tensor = 1e6  # theta, or [d/2] inverse frequencies

    @classmethod
    def build(cls, w, stats, rank, budget, base=1e6):
        mu, e, d, s = stats
        if not 0 < rank <= e.shape[-1] or budget > 6 * rank or budget % 8 or budget <= 0:
            raise ValueError("Need a byte-aligned rate, at most 6 bits per retained channel")
        gains = -t.tensor([codebook(i)[1] for i in range(7)], device=s.device).diff()
        assert bool((gains.diff() < 0).all())
        s = s[..., :rank]
        scores = s.transpose(1, 2).square() * gains
        ids = scores.flatten(1).topk(budget).indices
        bits = t.zeros(len(s), rank, dtype=t.long, device=s.device)
        bits.scatter_add_(1, ids // 6, t.ones_like(ids))
        return cls(w, mu, e[..., :rank], d[:, :rank], s, bits, base)

    def encode(self, x, positions):
        return (rotate(x, -frames(positions, self.w), self.base) - self.mu) @ self.enc

    def quantize(self, h, return_codes=False):
        x = h / self.scale
        out = t.zeros_like(x)
        codes = t.zeros_like(x, dtype=t.uint8) if return_codes else None
        for b in range(1, 7):
            z = codebook(b)[0].to(h.device)
            edges = (z[:-1] + z[1:]) * 0.5
            for g in range(len(h)):
                cols = (self.alloc[g] == b).nonzero().flatten()
                if not len(cols):
                    continue
                which = t.bucketize(x[g].index_select(-1, cols), edges)
                out[g].index_copy_(1, cols, z[which])
                if return_codes:
                    codes[g].index_copy_(1, cols, which.byte())
        return (out * self.scale, codes) if return_codes else out * self.scale

    def reconstruct(self, h, positions):
        return rotate(h @ self.dec + self.mu, frames(positions, self.w), self.base)

    def pack(self, x, positions):
        """[groups, length, d] -> [groups, length, bytes]. No per-record header."""
        _, codes = self.quantize(self.encode(x, positions), True)
        packed = []
        for g, values in enumerate(codes):
            planes = [(values[:, self.alloc[g] > b] >> b) & 1 for b in range(6)]
            bits = t.cat(planes, -1).reshape(len(values), -1, 8)
            packed.append((bits << t.arange(8, device=x.device)).sum(-1).byte())
        return t.stack(packed)

    def unpack(self, packed):
        """Decode only latent coefficients. Allocation and scales are fixed per group."""
        planes = ((packed[..., None] >> t.arange(8, device=packed.device)) & 1).flatten(-2)
        out = t.zeros(len(packed), packed.size(1), self.alloc.size(1), device=packed.device)
        for g, stream in enumerate(planes):
            offset = 0
            codes = t.zeros_like(out[g], dtype=t.long)
            for b in range(6):
                mask = self.alloc[g] > b
                count = int(mask.sum())
                codes[:, mask] |= stream[:, offset : offset + count] << b
                offset += count
            if offset != stream.shape[-1]:
                raise ValueError("Wrong bitstream size")
            for b in range(1, 7):
                mask = self.alloc[g] == b
                out[g, :, mask] = codebook(b)[0].to(packed.device)[codes[:, mask]]
        return out * self.scale

    def scores(self, q, h, start=0):
        """q [groups, queries, d]. Sum rotated partials, then score without native K."""
        n = h.shape[1]
        d = q.shape[-1]
        page = int(self.w.min())
        end = start + n
        if self.w.unique().numel() == 1 and start // page == (end - 1) // page:
            anchor = start // page * page
            local = (
                rotate(q, t.full((1, d // 2), -anchor, device=q.device), self.base) if anchor else q
            )
            return ((local @ self.dec.mT) @ h.mT + local @ self.mu.mT) / math.sqrt(d)
        p0 = start // page * page
        pages = (end - p0 + page - 1) // page
        if (self.w % page).any():
            raise ValueError("Intervals must align with the smallest page")
        matrix = t.cat([self.dec, self.mu], 1)
        freqs = inv_freq(self.base, d // 2, q.device, q.dtype) if t.is_tensor(self.base) else None
        result = 0
        for width in self.w.unique().tolist():
            pairs = (self.w == width).nonzero().flatten()
            idx = t.cat([pairs, pairs + d // 2])
            a0 = p0 // width * width
            shifts = -t.arange(a0, end, width, device=q.device, dtype=q.dtype)
            if freqs is None:
                f = self.base ** (-pairs.to(q.dtype) / (d // 2))
            else:
                f = freqs[pairs]
            angles = shifts[:, None, None] * f
            c, s = angles.cos(), angles.sin()
            u = q[:, None, :, pairs]
            v = q[:, None, :, pairs + d // 2]
            part = t.cat([u * c - v * s, u * s + v * c], -1) @ matrix[:, None, :, idx].mT
            j = (p0 - a0) // page
            result = result + part.repeat_interleave(width // page, dim=1)[:, j : j + pages]
        hp = t.nn.functional.pad(h, (0, 0, start - p0, p0 + pages * page - end))
        hp = hp.reshape(len(h), pages, page, -1)
        raw = result[..., :-1] @ hp.mT + result[..., -1:]
        return raw.transpose(1, 2).flatten(2)[:, :, start - p0 : end - p0] / math.sqrt(d)
