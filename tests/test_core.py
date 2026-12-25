import os
import unittest

import better_arima as ba
import numpy as np
import pandas as pd
from better_arima.data import load
from better_arima.dynamics import components, forecast, nodes, parameters
from better_arima.experiment import predict
from better_arima.progress import Progress
from better_arima.statistics import bootstrap_draws
from better_arima.surface import _design, _res
from better_arima.verify import verify
from scipy.special import ndtr


class Model(unittest.TestCase):
    p = np.array([0.05, 0.06, 0.04, -0.45, 0.83])

    def test_parity(self):
        c = ba.price(100, 97, 0.2, 1, self.p)
        p = ba.price(100, 97, 0.2, -1, self.p)
        self.assertAlmostEqual(c["price"] - p["price"], 3 * np.exp(-0.002), 11)
        self.assertAlmostEqual(c["delta"] - p["delta"], np.exp(-0.002), 11)

    def test_smile_derivatives(self):
        def v(x):
            return ba.price(x, 101, 0.1, 1, self.p)

        a, b, c = v(99.97), v(100), v(100.03)
        self.assertAlmostEqual((c["price"] - a["price"]) / 0.06, b["delta"], 5)
        self.assertAlmostEqual((c["delta"] - a["delta"]) / 0.06, b["gamma"], 5)

    def test_black(self):
        f = 101.0
        k = 100.0
        s = 0.24
        t = 0.23
        a = np.log(f / k) / s / np.sqrt(t) + 0.5 * s * np.sqrt(t)
        q = ba.price(f, k, t, 1, [s * s] * 3 + [0, 1.0e-10], 0.0)
        self.assertAlmostEqual(
            q["price"], f * ndtr(a) - k * ndtr(a - s * np.sqrt(t)), 9
        )

    def test_surface_grid(self):
        K = np.linspace(50, 160, 301)
        T = np.linspace(0.005, 0.6, 32)
        y = ba.price(100, K[None, :], T[:, None], 1, self.p, 0)["price"]
        self.assertGreater(np.diff(y, axis=0).min(), -2e-10)
        self.assertGreater(np.diff(y, 2, axis=1).min(), -2e-10)
        self.assertLess(np.diff(y, axis=1).max(), 2e-10)

    def test_reject(self):
        with self.assertRaises(ValueError):
            ba.price(100, 90, 1, 1, [0.1, 0.1, 0.1, 0.9, 1.9])
        with ba.Engine("cpu") as e, self.assertRaises(ValueError):
            e.evaluate(3, np.zeros((25, 7)) + 1, np.zeros((1, 1, 7)))

    def test_fit_jacobian(self):
        t = np.linspace(0.02, 0.26, 75)
        k = np.linspace(-0.12, 0.15, 75)
        z = np.array([0.18, 0.22, 0.28, -0.48, 0.65])
        A = _design(t)
        _y, j = _res(z, A, t, k)
        for i, dx in enumerate(1e-6 * np.eye(5)):
            v = (_res(z + dx, A, t, k)[0] - _res(z - dx, A, t, k)[0]) / 2e-6
            np.testing.assert_allclose(j[:, i], v, atol=2e-8)

    def test_measure(self):
        rng = np.random.default_rng(12)
        r = rng.normal(0, 0.01, 600)
        p = np.array(next(parameters(r)))
        with ba.Engine("cpu") as e:
            s = e.evaluate(5, p[None, :], r)[0, 1:].reshape(-1, 4)
            ll = e.evaluate(4, p[None, :], r)[0, 0]
        self.assertAlmostEqual(s[-1, -1], ll, 10)
        self.assertTrue(((s[:, 2] >= 0) & (s[:, 2] <= 1)).all())
        w, m, v = components(r, p, s)
        q, b, v = ba.martingale(w, m, v)
        np.testing.assert_allclose(
            (q * np.exp(b + v / 2)).sum(axis=1), 1, atol=2.0e-14, rtol=0
        )
        z, u = nodes((w, m, v), 9)
        np.testing.assert_allclose(
            (u * np.exp(z)).sum(axis=1),
            (w * np.exp(m + v / 2)).sum(axis=1),
            atol=2.0e-14,
            rtol=0,
        )

    def test_constraints(self):
        for grid in ("shared", "local"):
            labels = np.repeat([0, 1, 2], 8)
            x = np.tile(np.linspace(0.8, 1.2, 8), 3) + labels * 0.003
            y, b, e = ba.project_calls(
                labels, x, 0.05 + np.sin(x * 31 + labels) * 0.1, grid
            )
            self.assertGreater(b, 0.001)
            self.assertLess(e, 1.0e-8)
            for j in range(3):
                i = labels == j
                v = np.diff(np.r_[1, y[i], 0]) / np.diff(np.r_[0, x[i], 2.5])
                self.assertGreater(v.min(), -1.000001)
                self.assertLess(v.max(), 0.000001)
                self.assertGreater(np.diff(v).min(), -1.0e-6)

    def test_no_lookahead(self):
        rng = np.random.default_rng(9)
        z = rng.normal(0, 0.21, (600, 5))
        r = rng.normal(0, 0.014, 600)
        aux = rng.normal(size=(600, 5))
        st = rng.random(600)
        m, b = forecast(z, r, st, aux, 140, Progress(quiet=True))
        z[402:] += 5
        r[402:] -= 0.2
        aux[402:] += 100
        st[402:] = 0
        m1, b1 = forecast(z, r, st, aux, 140, Progress(quiet=True))
        np.testing.assert_array_equal(b[:402], b1[:402])
        np.testing.assert_array_equal(m[:402], m1[:402])

    def test_no_target_in_delta(self):
        panel = pd.DataFrame(
            {
                "F": [100.0],
                "K": [100.0],
                "t1": [0.2],
                "cp": [1],
                "cash": [3.0],
                "idx": [0],
                "F1": [101.0],
            }
        )
        z = np.array([[-1.5, -1.6, -1.7, -0.5, 0.6]])
        coeff = np.full((1, 3, 5), 0.005)
        shocks = (np.array([[-0.03, 0.03]]), np.array([[0.5, 0.5]]))
        with ba.Engine("cpu") as eng:

            def evaluate(move):
                return predict(
                    panel, z, coeff, z, np.array([0.0, move]), shocks, eng, 0.01
                )

            p, d, c, _ = evaluate(0.01)
            panel["F1"] = 120.0
            pp, dd, cc, _ = evaluate(0.2)
            np.testing.assert_array_equal(d, dd)
            np.testing.assert_array_equal(p, pp)
            self.assertNotAlmostEqual(c[0], cc[0], 4)

    def test_bootstrap(self):
        a = bootstrap_draws(79, 400, 10, 19)
        self.assertEqual(a.shape, (400, 79))
        self.assertTrue(np.all(np.diff(a[:, :10], axis=1) % 79 == 1))

    def test_native(self):
        result = verify("cpu", quiet=True)
        self.assertEqual(result["status"], "PASS")

    def test_archive(self):
        x, tx = load()
        self.assertEqual(len(x), 487280)
        self.assertEqual(tx.date.nunique(), 2167)
        self.assertTrue((x.query("series==202602").expiry == 20260223).all())
        self.assertTrue((x.query("series==202301").expiry == 20230130).all())
        self.assertNotIn(20261124, set(x.date))
        self.assertIn(20261124, set(tx.date))

    def test_book_api(self):
        root = os.environ.get("BA_TEST_RUN")
        if root is None:
            self.skipTest("Set BA_TEST_RUN to a completed run")
        book = pd.DataFrame(
            {
                "F": [40200.0, 40200.0],
                "K": [40000.0, 40500.0],
                "days": [16, 16],
                "cp": [-1, 1],
                "mid": [843.0, 560.0],
            }
        )
        r = [
            ba.forecast_book(root, 20261130, book, gap=1, shock=u, device="cpu")
            for u in (-0.01, 0.02)
        ]
        for k in ["pre_opt", "hedge_hybrid", "hedge_opt"]:
            np.testing.assert_array_equal(r[0][k], r[1][k])
        self.assertGreater(np.linalg.norm(r[0].cond_opt - r[1].cond_opt), 1.0)


if __name__ == "__main__":
    unittest.main()
