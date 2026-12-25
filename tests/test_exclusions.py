import unittest
import numpy as np
from better_arima.hedge_stats import leave_one_out


class Exclusions(unittest.TestCase):
    def evaluate(self, dates, n, loss):
        return leave_one_out(
            np.asarray(dates),
            np.asarray(n),
            np.asarray(loss, float),
            0,
            ["adaptive", "black", "hw"],
        )

    def test_single_year(self):
        a = self.evaluate([20261201, 20261202], [1, 1], [[1, 4, 9], [2, 8, 18]])
        self.assertEqual(len(a), 4)
        self.assertTrue((a.unit == "day").all())
        np.testing.assert_allclose(a[a.reference == "black"].gain_pct, 50)

    def test_empty_year_support(self):
        a = self.evaluate([20251230, 20261201], [1, 0], [[1, 4, 9], [0, 0, 0]])
        self.assertEqual(set(a.omitted), {20261201, 2026})

    def test_one_date(self):
        a = self.evaluate([20261201], [3], [[1, 2, 3]])
        self.assertTrue(a.empty)
        self.assertIn("omitted", a.columns)

    def test_zero_benchmark(self):
        a = self.evaluate([20250102, 20260102], [1, 1], [[0, 0, 4], [1, 10, 5]])
        self.assertEqual(len(a[(a.omitted == 2026) & (a.reference == "black")]), 0)
        self.assertEqual(
            a[(a.omitted == 2026) & (a.reference == "hw")].gain_pct.item(), 100.0
        )

    def test_extreme_sums(self):
        a = self.evaluate([20250102, 20260102], [1, 1], [[1, 4, 4], [1e23, 1e23, 1e23]])
        self.assertEqual(
            a[(a.omitted == 2026) & (a.reference == "black")].gain_pct.item(), 50.0
        )


if __name__ == "__main__":
    unittest.main()
