import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from reproduce_predictions import (ROOT, FROZEN_SHA256, compare_predictions,
                                   read_rows, sha256)


class ReproductionTests(unittest.TestCase):
    def setUp(self):
        self.heldout = {"1": {"queue": "A", "intent": "a"}, "2": {"queue": "B", "intent": "b"}}
        self.old = {
            "1": {"true_queue": "A", "intent": "a", "pred_queue": "A", "confidence": "0.8", "abstain": "False"},
            "2": {"true_queue": "B", "intent": "b", "pred_queue": "B", "confidence": "0.6", "abstain": "True"},
        }
        self.new = {key: row.copy() for key, row in reversed(list(self.old.items()))}

    def test_differences(self):
        self.new["1"].update(pred_queue="B", confidence="0.75", abstain="True")
        self.new["2"]["confidence"] = "0.600000"
        self.assertEqual(compare_predictions(self.heldout, self.old, self.new), {
            "rows": 2, "mismatched_rows_by_field": {"pred_queue": 1, "confidence": 1, "abstain": 1},
            "max_absolute_confidence_delta": "0.05",
        })

    def test_missing_id(self):
        del self.new["1"]
        with self.assertRaisesRegex(ValueError, "row IDs"):
            compare_predictions(self.heldout, self.old, self.new)

    def test_gold_mismatch(self):
        self.new["1"]["true_queue"] = "B"
        with self.assertRaisesRegex(ValueError, "Gold queue"):
            compare_predictions(self.heldout, self.old, self.new)

    def test_duplicate_id(self):
        with TemporaryDirectory() as tmp:
            file = Path(tmp) / "rows.csv"
            file.write_text("row_id,queue\n1,A\n1,B\n")
            with self.assertRaisesRegex(ValueError, "duplicate row ID"):
                read_rows(file)

    def test_frozen_hashes(self):
        for name, expected in FROZEN_SHA256.items():
            self.assertEqual(sha256(ROOT / name), expected, name)


if __name__ == "__main__":
    unittest.main()
