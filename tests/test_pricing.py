"""From saved factors to a native price, and from exported prices to a paired audit."""

import importlib.util
import io
import json
import math
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

import better_arima as ba
from better_arima.__main__ import main
from better_arima.statistics import bootstrap_draws

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "audit_pricing", ROOT / "audit_pricing.py"
)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class Pricing(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        (self.folder / "summary.json").write_text(
            '{"config":{"rate":0.01}}', encoding="utf-8"
        )
        (self.folder / "factors.csv").write_text(
            "date,v0,v1,v2,rho,eta\n20240102,0.04,0.05,0.06,-0.4,0.5\n20240103,0.16,0.17,0.18,-0.1,0.45\n",
            encoding="utf-8",
        )

    def test_native_price_and_put_call_parity(self):
        call = ba.price_on_date(self.folder, "2024-01-02", 100, 97, 30, "call")
        put = ba.price_on_date(self.folder, 20240102, 100, 97, 30, "put")
        disc = math.exp(-0.01 * 30 / 365)
        self.assertAlmostEqual(call["price"] - put["price"], 3 * disc, places=10)
        self.assertAlmostEqual(call["delta"] - put["delta"], disc, places=10)
        self.assertAlmostEqual(call["iv"], put["iv"], places=12)
        for name in ("gamma", "theta", "vega_black", "rho_rate"):
            self.assertTrue(math.isfinite(call[name]))

    def test_cli_price_matches_selected_day(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            main(
                [
                    "price",
                    "--run",
                    str(self.folder),
                    "--date",
                    "20240102",
                    "--type",
                    "call",
                    "--forward",
                    "100",
                    "--strike",
                    "100",
                    "--days",
                    "10",
                ]
            )
        data = json.loads(buf.getvalue())
        self.assertAlmostEqual(data["iv"], 0.20)
        self.assertEqual(data["units"], "index points")

    def test_pricing_grid_defaults_and_override(self):
        for cmd, flags, grid in [
            ("run", [], "local"),
            ("pricing", [], "shared"),
            ("pricing", ["--grid", "local"], "local"),
        ]:
            # Stop at the experiment boundary before any numerical work.
            with (
                self.subTest(cmd=cmd, grid=grid),
                patch(
                    "better_arima.__main__.run", side_effect=RuntimeError("stop")
                ) as run,
            ):
                with self.assertRaisesRegex(RuntimeError, "stop"):
                    main([cmd, "--out", str(self.folder / "result"), *flags])
                self.assertEqual(run.call_args.kwargs["grid_type"], grid)

    def test_bad_contract_or_missing_day(self):
        for args in [
            (20240102, 100, 90, 0, "put"),
            (20240102, 100, 90, 7, "sell"),
            (20240102, np.inf, 90, 7, "put"),
            (20240104, 100, 90, 7, "put"),
        ]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                ba.price_on_date(self.folder, *args)

    def test_independent_resampling(self):
        for n, length in [(15, 3), (29, 10), (7, 1)]:
            draws = bootstrap_draws(n, 100, length, 20261223)
            wanted = [np.bincount(row, minlength=n) for row in draws]
            np.testing.assert_array_equal(
                audit.draw_counts(n, 100, length, 20261223), wanted
            )

    def test_reject_corrupted_diagnostic(self):
        raw = (audit.REFERENCE / "recent/diagnostics.json").read_text(encoding="utf-8")
        for group, field in (("qp_opt_pre", "after_max"), ("hybrid", "violations")):
            diag = json.loads(raw)["diagnostics"]
            diag[group][field] = 1
            with self.assertRaises(ValueError):
                audit.check_diagnostics(diag)

    def test_reference_cannot_ignore_a_changed_price_metric(self):
        baseline = audit.read(audit.REFERENCE / "recent/metrics.csv")
        other = baseline.copy()
        other.loc[0, "rmse"] += 0.01
        with self.assertRaises(AssertionError):
            audit.check_table(other, baseline, ["sample", "task", "model"])

    @unittest.skipUnless(
        os.environ.get("BA_TEST_RUN"), "Requires the full pricing study"
    )
    def test_txo_surface_quote(self):
        result = ba.price_on_date(
            os.environ["BA_TEST_RUN"], 20261130, 41284, 41100, 16, "put"
        )
        self.assertAlmostEqual(result["price"], 1449.20275, places=4)
        self.assertAlmostEqual(result["iv"], 0.44778455, places=6)


if __name__ == "__main__":
    unittest.main()
