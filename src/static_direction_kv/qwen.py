"""Frozen Qwen2/Qwen3/Llama/Mistral forward pass for shared-prefix compression experiments.

Llama and Mistral share the Qwen2 layer structure without any bias. `theta` is the float rotary
base, except under llama3 rope scaling, where it is the [width/2] tensor of inverse frequencies.
"""

import json
import math
from pathlib import Path

import torch as t
from safetensors import safe_open
from tokenizers import Tokenizer
from torch.nn import functional as F

from static_direction_kv.codec import rotate


def rope(conf, width):
    """Float theta, or llama3-scaled inverse frequencies computed as transformers does."""
    params = conf.get("rope_scaling") or conf.get("rope_parameters") or {}
    kind = params.get("rope_type", params.get("type", "default"))
    theta = conf.get("rope_theta", params.get("rope_theta"))
    if theta is None or params.get("partial_rotary_factor", 1.0) != 1.0:
        raise ValueError("Unsupported or missing rope parameters")
    if kind == "default":
        return theta
    if kind != "llama3" or conf["model_type"] != "llama":
        raise ValueError(f"Unsupported rope type {kind} for {conf['model_type']}")
    factor, low, high, old = (
        params[k]
        for k in (
            "factor",
            "low_freq_factor",
            "high_freq_factor",
            "original_max_position_embeddings",
        )
    )
    inv = 1.0 / (theta ** (t.arange(0, width, 2, dtype=t.int64).float() / width))
    wavelen = 2 * math.pi / inv
    low_wavelen, high_wavelen = old / low, old / high
    scaled = t.where(wavelen > low_wavelen, inv / factor, inv)
    smooth = (old / wavelen - low) / (high - low)
    smoothed = (1 - smooth) * scaled / factor + smooth * scaled
    medium = ~(wavelen < high_wavelen) * ~(wavelen > low_wavelen)
    return t.where(medium, smoothed, scaled)


def check_config(c):
    kind = c["model_type"]
    if kind not in ("qwen2", "qwen3", "llama", "mistral"):
        raise ValueError(f"Unsupported model_type {kind}")
    if c.get("use_sliding_window") or (kind == "mistral" and c.get("sliding_window")):
        raise ValueError("Sliding-window attention is not supported")
    if c.get("hidden_act", "silu") != "silu":
        raise ValueError("Only the SiLU MLP is supported")
    if kind in ("llama", "mistral") and (c.get("attention_bias") or c.get("mlp_bias")):
        raise ValueError("Biased Llama/Mistral layers are not supported")


class Qwen:
    def __init__(self, path, precision, device="cuda"):
        self.path = Path(path)
        self.conf = c = json.loads((self.path / "config.json").read_text())
        check_config(c)
        self.layers = c["num_hidden_layers"]
        self.heads = c["num_attention_heads"]
        self.groups = c["num_key_value_heads"]
        self.width = c.get("head_dim") or c["hidden_size"] // self.heads
        self.theta = rope(c, self.width)
        self.eps = c["rms_norm_eps"]
        self.dtype = t.float32 if precision == "fp32" else t.bfloat16
        self.device = t.device(device)
        self.tokenizer = Tokenizer.from_file(str(self.path / "tokenizer.json"))
        self.w = {}
        index = self.path / "model.safetensors.index.json"
        shards = (
            sorted(set(json.loads(index.read_text())["weight_map"].values()))
            if index.exists()
            else ["model.safetensors"]
        )
        for filename in shards:
            shard = self.path / filename
            with safe_open(shard, framework="pt") as source:
                for key in source.keys():
                    self.w[key.removeprefix("model.")] = source.get_tensor(key).to(
                        self.device, self.dtype
                    )
        self.embed = self.w["embed_tokens.weight"]
        self.head = self.w.get("lm_head.weight", self.embed)
        assert "lm_head.weight" in self.w or c.get("tie_word_embeddings")
        if c["model_type"] in ("llama", "mistral"):
            assert not any(k.endswith(".bias") for k in self.w)

    def norm(self, x, weight):
        return x * t.rsqrt(x.square().mean(-1, keepdim=True) + self.eps) * self.w[weight]

    def layer(self, index, x, positions, attend):
        b, s, _ = x.shape
        p = f"layers.{index}."

        def linear(z, name):
            key = p + name
            return F.linear(z.to(self.dtype), self.w[key + ".weight"], self.w.get(key + ".bias"))

        a = self.norm(x, p + "input_layernorm.weight")
        q, k, v = (
            linear(a, f"self_attn.{name}_proj").reshape(b, s, h, self.width).transpose(1, 2)
            for name, h in zip("qkv", (self.heads, self.groups, self.groups))
        )
        if self.conf["model_type"] == "qwen3":
            q = self.norm(q.float(), p + "self_attn.q_norm.weight")
            k = self.norm(k.float(), p + "self_attn.k_norm.weight")
        q = rotate(q.float(), positions[:, None], self.theta).contiguous()
        k = rotate(k.float(), positions[:, None], self.theta).contiguous()
        y = attend(index, q, k, v.contiguous()).transpose(1, 2).reshape(b, s, -1)
        x = x + linear(y, "self_attn.o_proj").float()
        a = self.norm(x, p + "post_attention_layernorm.weight")
        return (
            x
            + linear(
                F.silu(linear(a, "mlp.gate_proj")) * linear(a, "mlp.up_proj"), "mlp.down_proj"
            ).float()
        )

    def prefill(self, ids, record=None):
        """Dense causal prefix. Store one pair of K/V tensors per layer."""
        pos = t.arange(ids.shape[-1], device=self.device)
        cache = []

        def causal(layer, q, k, v):
            if record is not None:
                record(
                    layer,
                    q.reshape(q.shape[0], self.groups, self.heads // self.groups, *q.shape[2:]),
                    k,
                )
            else:
                cache.append((k[0], v[0]))
            return F.scaled_dot_product_attention(
                q.to(self.dtype).contiguous(),
                k.to(self.dtype).repeat_interleave(self.heads // self.groups, 1),
                v.repeat_interleave(self.heads // self.groups, 1),
                is_causal=True,
            )

        x = self.embed[ids].float()
        for layer in range(self.layers):
            x = self.layer(layer, x, pos, causal)
        return cache, x

    def decode(self, ids, prefix, keys, restore=None, states=None, capture=False, observer=None):
        """Every batch row is an isolated question or teacher-forced continuation."""
        b, s = ids.shape
        n = prefix[0][0].shape[-2]
        pos = t.arange(n, n + s, device=self.device)
        total = b * s
        row = t.arange(total, device=self.device)
        # Alignment lets the memory-efficient CUDA backend handle arbitrary prefix lengths.
        local_slots = ((n + total + 7) // 8) * 8 - n
        cols = t.arange(local_slots, device=self.device)
        allowed = (row[:, None] // s == cols // s) & (row[:, None] >= cols) & (cols < total)
        mask = F.pad(allowed, (n, 0), value=True)

        def decode_attention(layer, q, k, v):
            pk, pv = prefix[layer]
            pk = pk if keys is None or layer == restore else keys[layer]
            if observer is not None:
                observer(layer, q, pk)
            if self.dtype == t.float32:
                # Preserve the archival FP32 operation order on retrieval.
                qh = q.reshape(b, self.groups, self.heads // self.groups, s, self.width)
                qrows = qh.transpose(0, 1).reshape(self.groups, -1, self.width)
                pre = (
                    (qrows @ pk.mT)
                    .reshape(self.groups, b, self.heads // self.groups, s, n)
                    .transpose(0, 1)
                )
                here = qh @ k.unsqueeze(2).mT
                future = t.ones(s, s, device=self.device, dtype=t.bool).triu(1)
                logits = t.cat((pre, here.masked_fill(future, -t.inf)), -1) / self.width**0.5
                probs = logits.softmax(-1)
                po = probs[..., :n].transpose(0, 1).reshape(self.groups, -1, n)
                past = (
                    (po @ pv)
                    .reshape(self.groups, b, self.heads // self.groups, s, self.width)
                    .transpose(0, 1)
                )
                return (past + probs[..., n:] @ v.unsqueeze(2)).reshape_as(q)
            q = (
                q.transpose(0, 1)
                .reshape(1, self.heads, total, self.width)
                .to(self.dtype)
                .contiguous()
            )

            def join(old, new):
                current = new.transpose(0, 1).reshape(self.groups, total, self.width).to(self.dtype)
                return t.cat(
                    (old.to(self.dtype), F.pad(current, (0, 0, 0, local_slots - total))), dim=1
                )[None].repeat_interleave(self.heads // self.groups, dim=1)

            out = F.scaled_dot_product_attention(q, join(pk, k), join(pv, v), attn_mask=mask)
            return out.reshape(self.heads, b, s, self.width).transpose(0, 1)

        start = restore if states is not None else 0
        x = states[start] if states is not None else self.embed[ids].float()
        captured = []
        for layer in range(start, self.layers):
            if capture:
                captured.append(x)
            x = self.layer(layer, x, pos, decode_attention)
        x = x[:, -1] if b > 1 else x[0]
        logits = F.linear(self.norm(x, "norm.weight").to(self.dtype), self.head).float()
        return logits, captured
