import math
import unittest

import numpy as np
import torch as t

from experiments.ablations.run import score
from static_direction_kv.calibration import collect
from static_direction_kv.codec import fit
from static_direction_kv.schedules import intervals
from static_direction_kv.variants import collect_stats, make_layer, pool

t.set_num_threads(2)


class Tiny:
    """Synthetic activations exercise the production observer, codec and reader."""

    device = "cpu"
    heads = 2
    groups = 1
    theta = 1e6

    def prefill(self, ids):
        g = t.Generator().manual_seed(int(ids[0, 0]))
        return [(t.randn(1, 256, 128, generator=g), t.randn(1, 256, 8, generator=g))], None

    def decode(self, ids, prefix, keys, observer=None):
        x = t.randn(
            len(ids), 2, ids.size(1), 128, generator=t.Generator().manual_seed(int(ids[0, 0]))
        )
        if observer:
            observer(0, x, prefix[0][0])
        q = x[:, :, -1].mean(1) if len(ids) > 1 else x[0].mean(0)
        k = prefix[0][0] if keys is None else keys[0]
        return (q @ k[0].T / math.sqrt(128)).softmax(-1) @ prefix[0][1][0], None


class PipelineTests(unittest.TestCase):
    def setUp(self):
        t.manual_seed(7)

    def test_pipeline(self):
        model = Tiny()
        w = intervals("mra", model.theta)
        params = fit(t.randn(2, 1, 2, 256, 128), t.randn(2, 1, 256, 128), w, 16384)
        cases = [(t.full((256,), i), t.full((32, 4) if i < 4 else (1, 96), i)) for i in range(10)]
        stats = {"mra": [(w, params)]}
        rows, rms = collect_stats(model, stats, cases, 0, 192)
        orig, _ = collect(
            model, stats, ["mra"], cases[:6], 192, {"competitors": 4, "random_keys": 4}, True
        )
        self.assertTrue(t.equal(orig["mra"][0][1], pool(rows["mra"][0], False)[0][0]))
        bits = [[5] * 64 + [4] * 16]
        banks, ids = make_layer(w, params, bits, rows["mra"][0], 0, 0, 3, "mra", 1e6)
        for c in banks.values():
            self.assertEqual(c.alloc.tolist(), bits)
        for key in ("random_00", "random_01", "random_02"):
            self.assertEqual([v >= 80 for v in ids["a0"][0]], [v >= 80 for v in ids[key][0]])
        for x in (t.ones((32, 5), dtype=t.long), t.ones((1, 128), dtype=t.long)):
            n = 32 if len(x) == 32 else 128
            case = (cases[0][0], x, t.arange(n) % 8, None)
            r, checks = score(model, case, {k: [v] for k, v in banks.items()}, rms, n == 32, 192)
            self.assertEqual(len(r["results"]), len(banks) + 3)
            if n == 32:
                self.assertEqual(len(checks), len(banks))
            for v in r["results"].values():
                self.assertTrue(np.isfinite(v["nll"]).all())

    def test_small_qwen(self):
        """Exercise shared-prefix BF16 Qwen forward, mask, calibration and ablation path."""
        from static_direction_kv.calibration import calibrate
        from static_direction_kv.qwen import Qwen

        model = Qwen.__new__(Qwen)
        model.device = "cpu"
        model.dtype = t.bfloat16
        model.eps = 1e-6
        model.conf = {"model_type": "qwen3"}
        model.theta = 1e6
        model.layers = 1
        model.width = 128
        model.groups = 1
        model.heads = 2

        def weight(a, b):
            return (t.randn(a, b) / math.sqrt(b)).bfloat16()

        model.embed = weight(64, 64)
        model.head = weight(64, 64)
        model.w = {"norm.weight": t.ones(64)}
        for name in (
            "input_layernorm",
            "post_attention_layernorm",
            "self_attn.q_norm",
            "self_attn.k_norm",
        ):
            model.w["layers.0." + name + ".weight"] = t.ones(128 if "attn" in name else 64)
        for name, a, b in [
            ("self_attn.q_proj", 256, 64),
            ("self_attn.k_proj", 128, 64),
            ("self_attn.v_proj", 128, 64),
            ("self_attn.o_proj", 64, 256),
            ("mlp.gate_proj", 128, 64),
            ("mlp.up_proj", 128, 64),
            ("mlp.down_proj", 64, 128),
        ]:
            model.w["layers.0." + name + ".weight"] = weight(a, b)
        fit_ids = t.randint(0, 64, (2, 256))
        stats, _ = calibrate(model, fit_ids, ["mra", "uniform512"])
        cases = [
            (t.randint(0, 64, (256,)), t.randint(0, 64, ((32, 5) if i < 4 else (1, 96))))
            for i in range(10)
        ]
        old = model.prefill(cases[0][0][None])[0]
        first = model.decode(cases[0][1], old, None)[0][0]
        other = cases[0][1].clone()
        other[1:] = 0
        self.assertTrue(t.equal(first, model.decode(other, old, None)[0][0]))
        rows, rms = collect_stats(model, stats, cases, 0, 192)
        banks = {}
        for mode in stats:
            w, params = stats[mode][0]
            cs, _ = make_layer(w, params, [[5] * 64 + [4] * 16], rows[mode][0], 0, 0, 1, mode, 1e6)
            banks.update({k: [v] for k, v in cs.items()})
        self.assertIn("uniform512_a0", banks)
        r, ch = score(model, (*cases[0], t.arange(32), None), banks, rms, True, 192)
        self.assertEqual(len(ch), len(banks))
        self.assertEqual(len(r["results"]["a0"]["nll"]), 32)
        self.assertTrue(all(np.isfinite(v["kl"]).all() for v in r["results"].values()))
