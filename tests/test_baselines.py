import json
import math

import pytest
import torch as t

from static_direction_kv import baselines as b
from static_direction_kv.qwen import Qwen

CUT = 192


def tiny():
    model = Qwen.__new__(Qwen)
    model.device, model.dtype, model.eps = t.device("cpu"), t.bfloat16, 1e-6
    model.conf, model.theta, model.layers = {"model_type": "qwen3"}, 1e6, 1
    model.width, model.groups, model.heads = 128, 2, 4

    def weight(a, c):
        return (t.randn(a, c) / math.sqrt(c)).bfloat16()

    model.embed = model.head = weight(64, 64)
    model.w = {"norm.weight": t.ones(64)}
    for name in (
        "input_layernorm",
        "post_attention_layernorm",
        "self_attn.q_norm",
        "self_attn.k_norm",
    ):
        model.w[f"layers.0.{name}.weight"] = t.ones(128 if "attn" in name else 64)
    for name, a, c in [
        ("self_attn.q_proj", 512, 64),
        ("self_attn.k_proj", 256, 64),
        ("self_attn.v_proj", 256, 64),
        ("self_attn.o_proj", 64, 512),
        ("mlp.gate_proj", 128, 64),
        ("mlp.up_proj", 128, 64),
        ("mlp.down_proj", 64, 128),
    ]:
        model.w[f"layers.0.{name}.weight"] = weight(a, c)
    return model


def test_all_methods_keep_dense_regions_and_report_bits():
    t.set_num_threads(1)
    t.manual_seed(3)
    model = tiny()
    cases = [
        (t.randint(0, 64, (256,)), t.randint(0, 64, (4, 5) if i < 4 else (1, 16))) for i in range(6)
    ]
    slots = [[[6] * 16 + [5] * 32 + [3] * 16] * 2]
    methods = b.make_all(model, cases=cases, cut=CUT, slots=slots)
    pk = t.randn(2, 256, 128)
    q = t.randn(2, 2, 40, 128)
    for name, method in methods.items():
        out = method.keys(0, pk, CUT, q=q)
        assert out.shape == pk.shape and t.isfinite(out).all(), name
        assert t.equal(out[:, :8], pk[:, :8]) and t.equal(out[:, CUT:], pk[:, CUT:]), name
        assert not t.equal(out, pk), name
    n = CUT - 8
    assert methods["kivi2"].bits == pytest.approx(256 + 6 * 128 * 32 / n)
    assert methods["kq_svd"].bits == 384
    assert methods["kq_svd_q"].bits == sum(slots[0][0])
    assert methods["grace_24"].bits == pytest.approx(384 + 128 / n)
    assert methods["think_q"].bits == pytest.approx(sum(slots[0][0]) + 128 / n)
    for name, keep in [("grace_24", 24), ("grace_51", 51), ("think_24", 24), ("grace_q", 64)]:
        out = methods[name].keys(0, pk, CUT, q=q)[:, 8:CUT]
        assert ((out != 0).any(1).sum(-1) == keep).all(), name


def test_kivi_levels_and_short_group():
    pk = t.randn(1, 104, 128)
    out = b.Kivi(2, 104).keys(0, pk, 104)
    for start, stop in [(8, 40), (72, 104), (40, 72)]:
        assert max(len(out[0, start:stop, j].unique()) for j in range(128)) <= 4
    short = b.Kivi(2, 80).keys(0, pk[:, :80], 80)[:, 72:80]
    step = (pk[:, 72:80].amax(1) - pk[:, 72:80].amin(1)) / 3
    assert ((short - pk[:, 72:80]).abs() <= step[:, None] * 0.51 + 1e-6).all()


def test_quant_baseline_rule():
    assert b.quant_baseline(256).name == "kivi2"
    assert b.quant_baseline(384).name == "kivi2"
    assert b.quant_baseline(512).name == "kivi3"
    assert 384 < b.quant_baseline(384).bits < 385


def test_kq_svd_is_optimal_rank_r():
    t.manual_seed(1)
    k = t.randn(300, 6, dtype=t.float64) * t.arange(1, 7)
    q = t.randn(200, 6, dtype=t.float64) @ t.randn(6, 6, dtype=t.float64)
    enc, dec = b.kq_svd_basis((q.T @ q)[None], (k.T @ k)[None])
    approx = k @ enc[0, :, :2] @ dec[0, :2]
    s = t.linalg.svdvals(k @ q.T)
    t.testing.assert_close((k @ q.T - approx @ q.T).norm(), s[2:].norm())


def test_grace_matches_reference_greedy():
    t.manual_seed(5)
    q, k = t.randn(2, 20, 12, dtype=t.float64), t.randn(2, 30, 12, dtype=t.float64)
    k[:, :, 3] *= 20
    gq, gk = q.mT @ q, k.mT @ k
    keep = b.grace_mask(gq, gk, 5)
    for h in range(2):
        protected = b.protected_channels(gk, 5)[h]
        assert protected[3]
        cand = [j for j in range(12) if not protected[j]]
        pruned = []
        for _ in range(7):
            # Smallest score = node weight plus twice the edges to what is already pruned.
            def score(j):
                w = gq[h] * gk[h]
                return float(w[j, j] + 2 * sum(w[j, i] for i in pruned))

            best = min(cand, key=score)
            cand.remove(best)
            pruned.append(best)
        assert sorted(pruned) == (~keep[h]).nonzero().flatten().tolist()


def test_selection_rule_and_load(tmp_path):
    accuracy = dict(kivi2=0.5, kivi4=0.9, kq_svd=0.7, think_q=0.7, channel4=1.0)
    bits = dict(kivi2=384.1, kivi4=640.1, kq_svd=384.0, think_q=384.01, channel4=576.0)
    assert b.select_external(accuracy, bits) == "kq_svd"
    path = tmp_path / "baselines" / "main"
    path.mkdir(parents=True)
    (path / "selected.json").write_text(json.dumps({"name": "kq_svd"}))
    assert b.load_selected(tmp_path) == "kq_svd"
