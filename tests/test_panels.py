import types
import unittest

import torch as t

from static_direction_kv.panels import catalog

t.set_num_threads(2)


class FakeTok:
    def encode(self, text):
        # Preserve the archived token lengths without real vocabulary access.
        if text.startswith("Read "):
            n = 16
        elif text.startswith("The color"):
            n = 13
        elif text.startswith("\nLooking"):
            n = 14
        elif text.startswith("\nAccording"):
            n = 13
        else:
            n = 1
        return types.SimpleNamespace(ids=[sum(map(ord, text))] * n)


class PanelsTests(unittest.TestCase):
    def setUp(self):
        t.manual_seed(7)

    def test_catalog(self):
        a, b, c, d = [catalog(FakeTok(), 91, x) for x in ("fixed", "jitter", "wording", "both")]
        for p, x, y, pos in (a, b, c, d):
            self.assertEqual(len(p) + x.shape[1], 16384)
            self.assertTrue(t.equal(y, a[2]))
            self.assertEqual(len(set(pos.tolist())), 32)
        self.assertTrue(t.equal(a[3], c[3]) and t.equal(b[3], d[3]))
        self.assertFalse(t.equal(a[3], b[3]))
        self.assertTrue(t.equal(a[0], c[0][: len(a[0])]))
