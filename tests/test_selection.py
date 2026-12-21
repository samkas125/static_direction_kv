import unittest

import torch as t

from static_direction_kv.panels import ARCH
from static_direction_kv.schedules import intervals
from static_direction_kv.selection import map_hash, trajectory
from static_direction_kv.variants import (
    diagonal,
    moments,
    pool,
    refit,
    selectors,
    static3,
)

t.set_num_threads(2)


class SelectionTests(unittest.TestCase):
    def setUp(self):
        t.manual_seed(7)

    def test_archive(self):
        slots = ARCH["slots"]
        self.assertEqual(sum(sum(row) for layer in slots for row in layer), 288 * 384)
        ids = [[list(range(len(x))) for x in layer] for layer in slots]
        self.assertEqual(map_hash(ids, slots, "mra"), ARCH["archive_ids"]["mra"])

    def test_refit(self):
        x = t.randn(2, 96, 128)
        k = t.randn(2, 96, 4, 128)
        pos = t.randint(0, 15000, (2, 96, 4))
        mom = moments(x, k, pos, intervals("global", 1e6), 1e6)
        mu, e, d, s = refit(mom)
        z = k.flatten(1, 2)
        t.testing.assert_close(mu, z.mean(1, keepdim=True))
        t.testing.assert_close(mom[0], x.double().mT @ x.double() / 96)
        h = (z - mu) @ e
        t.testing.assert_close(h @ d + mu, z, atol=2e-5, rtol=2e-5)
        t.testing.assert_close(h.square().mean(1, keepdim=True).sqrt(), s, atol=2e-5, rtol=2e-4)
        self.assertTrue(bool((s.diff(dim=-1) <= 1e-5).all()))

    def test_natural(self):
        units = [(t.tensor(float(i)), (t.tensor(float(i)),) * 3) for i in range(10)]
        self.assertEqual(float(pool(units, False)[0][0]), 15.0)
        self.assertEqual(float(pool(units, True)[0][0]), 39.0)
        for nat in [True, False]:
            self.assertEqual([float(a) for a in pool(units, nat)[0][1:]], [4.0, 5.0])

    def test_selectors(self):
        z = t.randn(3, 240, 128)
        g = z.mT @ z
        bits = t.full((3, 80), 4)
        m = selectors((g, g, g), bits)
        self.assertTrue(t.equal(m["diag"], trajectory((diagonal(g), g, g), bits, 0.0)[0][:, -1]))
        self.assertTrue(
            t.equal(
                m["top"].sort(1).values, g.diagonal(dim1=1, dim2=2).topk(80).indices.sort(1).values
            )
        )
        for name in ["diag", "no_guard"]:
            self.assertTrue(
                t.equal((m["a0_match_" + name] >= 80).sum(1), (m[name + "_match"] >= 80).sum(1))
            )

    def test_static3(self):
        k = t.randn(1, 512, 128)
        z = static3(k, t.ones(1, 1, 128), 448)
        self.assertEqual(z[:, 8:448].unique().numel(), 8)
        self.assertTrue(t.equal(z[:, :8], k[:, :8]) and t.equal(z[:, 448:], k[:, 448:]))
