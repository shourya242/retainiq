import tempfile
import unittest
from pathlib import Path
import pandas as pd
from src.data import ROOT
from src.cli import score_file


class CLITests(unittest.TestCase):
    def test_real_csv_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = ROOT / "data" / "Customer Churn.csv"
            out = Path(tmp) / "scores.csv"
            drift = Path(tmp) / "drift.csv"
            n, flagged = score_file(source, out, drift)
            rows = pd.read_csv(out)
            self.assertEqual(n, 3150)
            self.assertEqual(len(rows), n)
            self.assertEqual(rows.record_number.tolist(), list(range(1, n + 1)))
            self.assertTrue(rows.risk_score.between(0, 1).all())
            self.assertEqual(flagged, int(rows.retention_review.sum()))
            self.assertNotIn("churn", rows)
            self.assertEqual(len(pd.read_csv(drift)), 9)
            with self.assertRaises(ValueError):
                score_file(source, out, drift)

    def test_bad_input_creates_no_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "bad.csv").write_text("not,a,valid,schema\n1,2,3,4\n")
            with self.assertRaises(ValueError):
                score_file(path / "bad.csv", path / "out.csv")
            self.assertFalse((path / "out.csv").exists())
