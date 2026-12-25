"""The replication gate must fail on any economically meaningful disagreement."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("reproduce", ROOT / "reproduce.py")
rep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rep)


class Replication(unittest.TestCase):
    def test_frozen_design(self):
        rep.check_inputs()

    def test_float_tolerance(self):
        rep.compare([8.25516], [8.255160001])
        for bad in [8.2552, float("inf"), float("nan")]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                rep.compare([8.25516], [bad])

    def test_schema_and_counts(self):
        for expected, got in [
            (True, 1),
            (58869, 58868),
            (None, 0.0),
            (["black", "hw"], ["hw", "black"]),
            ({"n": 1}, {"n": 1, "extra": True}),
            (["a"], []),
        ]:
            with self.subTest(got=got), self.assertRaises(ValueError):
                rep.compare(expected, got)

    def test_reference_support(self):
        ref = rep.read_json(rep.REF / "expected.json")
        self.assertEqual(set(ref), set(rep.PANELS))
        self.assertIs(ref["historical"]["joint_criteria"], True)
        self.assertIs(ref["recent"]["joint_criteria"], False)
        self.assertIsNone(ref["december"]["joint_criteria"])
        for row in ref["december"]["primary"]:
            self.assertIsNone(row["p_holm"])
            self.assertIsNone(row["low_pct"])

    def test_table_types_and_truncation(self):
        with tempfile.TemporaryDirectory() as t:
            file = Path(t) / "table.csv"
            file.write_bytes(b"sample,pairs,rmse,p_holm\r\n2024,42,0.2,\r\n")
            row = rep.read_table(file)[1]
            rep.compare(["2024", 42, 0.2, ""], row)
            file.write_bytes(b"sample,rmse\nliquid\n")
            with self.assertRaises(ValueError):
                rep.read_table(file)


if __name__ == "__main__":
    unittest.main()
