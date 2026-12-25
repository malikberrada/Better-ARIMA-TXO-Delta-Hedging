import hashlib
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from better_arima import hedge_rule as rule
from better_arima.data import DATA, load
from better_arima.hedge_stats import block_sums, hac, holm
from better_arima.statistics import bootstrap_draws


class HedgeTests(unittest.TestCase):
    def test_design_lock(self):
        root = Path(__file__).resolve().parents[1]
        for line in (root / "docs/gel.sha256").read_text().splitlines():
            digest, name = line.split(maxsplit=1)
            self.assertEqual(
                hashlib.sha256((root / name).read_bytes()).hexdigest(), digest
            )
        self.assertEqual(
            hashlib.sha256(Path(rule.__file__).read_bytes()).hexdigest(),
            hashlib.sha256(
                (root / "src/better_arima/hedge_rule.py").read_bytes()
            ).hexdigest(),
        )

    def test_archive(self):
        o, t = load(DATA / "historical")
        self.assertEqual(len(o), 405267)
        self.assertEqual(t.date.nunique(), 3965)
        self.assertTrue(o.date.between(20020101, 20171231).all())
        self.assertEqual(o.query("series==201502").expiry.unique().tolist(), [20150224])

    def test_clustered_bootstrap(self):
        for n, L in [(10, 10), (52, 5), (63, 20), (111, 1)]:
            a = np.random.default_rng(3).normal(size=(n, 4))
            actual = block_sums(a, 1255, L, 132)
            expected = a[bootstrap_draws(n, 1255, L, 132)].sum(axis=1)
            np.testing.assert_allclose(actual, expected, atol=1e-12)

    def test_inference(self):
        x = np.random.default_rng(84).normal(size=105) + 0.1
        z, p = hac(x, 9)
        std = np.linalg.norm(np.convolve(x - x.mean(), np.ones(10))) / np.sqrt(10)
        self.assertAlmostEqual(z, x.sum() / std)
        self.assertAlmostEqual(p, norm.sf(z))
        np.testing.assert_allclose(holm([0.025, 0.014, 0.05]), [0.05, 0.042, 0.05])
        np.testing.assert_allclose(holm([0.017, 0.012]), [0.024, 0.024])
        self.assertEqual(hac(np.zeros(60)), (0.0, 1.0))

    def test_information_set(self):
        n = 72
        r = np.random.default_rng(1).normal(0, 0.01, n)
        dates = np.arange(n)
        z = np.zeros((n, 5))
        z[:, 0] = np.log(0.2)
        frame = pd.DataFrame(
            {
                "idx": dates[:-1],
                "next": dates[1:],
                "vega": 12.0,
                "F": 100.0,
                "F1": 101.0,
                "t": 0.12,
                "mid1": 8.4,
                "cash": 8.0,
                "delta": 0.42,
                "liquid": True,
            }
        )
        a = rule.feedback(frame, dates, r, z)
        frame.loc[40:, "mid1"] = 1.0
        b = rule.feedback(frame, dates, r, z)
        np.testing.assert_array_equal(a[:41], b[:41])
        self.assertNotEqual(a[41, 0], b[41, 0])
        z[41:] += 1.0
        r[41:] = -0.045
        frame.loc[40:, "liquid"] = False
        c = rule.feedback(frame, dates, r, z)
        np.testing.assert_array_equal(a[:41], c[:41])
        self.assertTrue(
            set(rule.INPUTS).isdisjoint(
                {
                    "F1",
                    "mid1",
                    "gap",
                    "next",
                    "cash",
                    "liquid",
                    "t1",
                    "observed",
                    "volume1",
                }
            )
        )

    def test_calendar_and_clip(self):
        np.testing.assert_array_equal(
            rule.planning_gap([20261218, 20261219, 20261221]), [3, 2, 1]
        )
        b = pd.DataFrame(
            {
                "vega": [20.0, 22.0],
                "F": 100.0,
                "delta": [0.4, -0.3],
                "iv": 0.2,
                "t": 0.06,
                "idx": 0,
            }
        )
        h = rule.compute(b, np.zeros((1, 3)), np.array([-20.0, 20.0]))
        np.testing.assert_allclose(h["adaptive"], [0.28, -0.18])
        np.testing.assert_allclose(
            h["no_quad"],
            h["no_history"]
            - np.clip(np.array([-20.0, 20.0]), -0.12, 0.12)
            - 0.02 * rule.sensitivity(b.vega, b.F, b.t),
        )


if __name__ == "__main__":
    unittest.main()
