import contextlib
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from decision_eval import parse_usage
from verify_claims import ROOT, ece, quantile, verify


class VerifyClaimsTest(unittest.TestCase):
    def test_frozen_evidence(self):
        with contextlib.redirect_stdout(io.StringIO()) as output:
            verify()
        self.assertIn('PASS: checked-in submitted text measurements', output.getvalue())
        self.assertIn('Fresh CPU retraining receipt: 3080 rows', output.getvalue())

    def test_rejects_duplicate_decision_row(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = ('data/train.csv', 'data/calib.csv', 'data/heldout.csv',
                     'models/decision_model.json', 'results/train_info.json',
                     'results/predictions_gemma.csv', 'results/abstained_ids.csv',
                     'results/coverage_curve.csv', 'results/api/gemini_decision_1.jsonl')
            for name in files:
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / name, root / name)
            path = root / 'results/api/gemini_decision_1.jsonl'
            events = [json.loads(line) for line in path.read_text().splitlines()]
            events[4]['row_id'] = events[2]['row_id']
            path.write_text('\n'.join(map(json.dumps, events)) + '\n')
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, 'Decision serial order'):
                verify(root)

    def test_ece_and_quantile(self):
        self.assertAlmostEqual(ece([.1, .9, 1.0], [False, True, True]), .2/3)
        self.assertEqual(quantile([0, 10], .95), 9.5)

    def test_output_tokens_rejected_at_ingestion(self):
        with self.assertRaises(ValueError):
            parse_usage({'usage': {'total_input_tokens': 10, 'total_output_tokens': 1, 'total_tokens': 11}})


if __name__ == '__main__':
    unittest.main()
