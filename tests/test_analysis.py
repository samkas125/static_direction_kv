import unittest

import numpy as np
import torch as t

t.set_num_threads(2)


class AnalysisTests(unittest.TestCase):
    def setUp(self):
        t.manual_seed(7)

    def test_crossed(self):
        from experiments.ablations.analyze import interval, resample

        z = np.array([[1.0, -1.0, 4.0], [4.0, 0.0, -2.0]])
        a, b = resample(2, 3, reps=1072)
        ref = [z[np.ix_(i, k)].mean() for i, k in zip(a, b)]
        np.testing.assert_allclose(
            interval(z, (a, b)), [z.mean(), *np.percentile(ref, [2.5, 97.5])]
        )
        self.assertEqual(interval(z[:, :1], resample(2, 1))[1:], (None, None))

    def test_analysis(self):
        import json
        import tempfile
        from pathlib import Path

        from experiments.ablations.analyze import analyze

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            panel = [dict(domain=d, unit=str(i)) for d in ["fixed", "prose"] for i in range(2)]
            (root / "panel.json").write_text(json.dumps(panel))
            for a in [0, 1]:
                dr = root / f"draw{a}"
                (dr / "units").mkdir(parents=True)
                (dr / "complete.json").write_text('{"count":4}')
                for j, u in enumerate(panel):
                    n = 32 if j < 2 else 128
                    pos = [i * 512 for i in range(n)] if j < 2 else None
                    r = dict(**u, position=pos, gold=[1] * n, results={})
                    for tag in ["dense", "parent", "a0", "diag", "random_00"]:
                        hit = int(tag in ("dense", "a0"))
                        r["results"][tag] = dict(
                            pred=[hit] * n, correct=[hit] * n, nll=[1.0 - hit] * n, kl=[0.0] * n
                        )
                    (dr / "units" / f"{j:06}.json").write_text(json.dumps(r))
            _, p = analyze(root)
            self.assertEqual(p[0]["lo95"], 100)
            self.assertTrue((root / "positions.csv").exists())
