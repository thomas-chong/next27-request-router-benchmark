"""Offline fixtures for opt-in review policy and public evidence export."""
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import bench_run as bench
import overnight_evidence as evidence


class ReviewEvidenceTests(unittest.TestCase):
    def test_review_origins(self):
        for origin in ('https://next27-rr-cpu-123.us-central1.run.app',
                       'https://next27-rr-l4-abcd-uc.a.run.app/'):
            self.assertEqual(bench.run_host(origin, True), origin[8:].rstrip('/'))
            with self.assertRaises(bench.BenchmarkError):
                bench.run_host(origin)
        for origin in ('https://next27-bench-cpu-123.us-central1.run.app',
                       'https://next27-rr-cpu-123.us-east1.run.app',
                       'https://next27-rr-cpu-123.us-central1.run.app.evil.test',
                       'https://evil.test'):
            with self.assertRaises(bench.BenchmarkError):
                bench.run_host(origin, True)

    def reply(self, index=1, abstain=False):
        return {**bench.PINS, 'instance': 'a' * 32, 'revision': 'next27-rr-cpu-00001-abc',
                'threads': 4, 'torch_version': '2.14.1+cpu', 'cuda_version': None,
                'device': 'cpu', 'accelerator': None, 'startup_ms': 50, 'request_index': index,
                'queue': 'card_issuing', 'confidence': .8, 'abstain': abstain, 'latency_ms': 3.5,
                'status': 'human_review_required' if abstain else 'routed',
                'final_queue': None if abstain else 'card_issuing'}

    def test_policy_validation(self):
        for abstain in (False, True):
            reply = self.reply(abstain=abstain)
            _, decision = bench.validate_reply(reply, 'cpu', {'card_issuing'}, 1, None, True)
            self.assertEqual(decision['final_queue'], reply['final_queue'])
            for bad in (dict(reply, status='wrong'), dict(reply, final_queue='wrong'),
                        {k: v for k, v in reply.items() if k != 'final_queue'}):
                with self.assertRaisesRegex(bench.BenchmarkError, 'review policy'):
                    bench.validate_reply(bad, 'cpu', {'card_issuing'}, 1, None, True)

    def test_complete_pinned_replay_and_export(self):
        rows, queues = bench.load_workload()
        trace = io.StringIO()
        summary = {'complete': True, 'matched_rows': 1000, 'warmups': 1,
                   'expected_device': 'cpu', 'heldout_sha256': bench.HELDOUT_SHA,
                   'baseline_sha256': bench.BASELINE_SHA, **bench.PINS}
        with patch.object(bench, 'post', side_effect=[self.reply(i, i % 2 == 0) for i in range(1, 1002)]):
            bench.replay(None, 'fixture', 'cpu', rows, queues, 1, trace, summary, True)
        records = [json.loads(line) for line in trace.getvalue().splitlines()]
        self.assertEqual([r['phase'] for r in records], ['warmup'] + ['warm'] * 1000)
        self.assertNotIn('cold_first_request', summary)
        self.assertEqual(summary['warm_completed'], 1000)
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)
            summary.update(host='secret-host', credential='secret-token')
            records[0].update(text='private-text', credential='secret-token')
            (source / 'summary.json').write_text(json.dumps(summary))
            (source / 'requests.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in records))
            public_summary, public_rows = evidence.sanitize(source)
            output = json.dumps([public_summary, public_rows])
            for private in ('secret-host', 'secret-token', 'private-text', 'a' * 32, 'next27-rr-cpu-00001-abc'):
                self.assertNotIn(private, output)
            self.assertEqual(public_rows[0]['instance'], 'instance-1')
            self.assertEqual(public_rows[0]['revision'], 'revision-1')
            self.assertEqual(public_summary['accuracy'], summary['accuracy'])
            (source / 'requests.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in records[:-1]))
            with self.assertRaisesRegex(bench.BenchmarkError, 'Incomplete'):
                evidence.sanitize(source)
        with self.assertRaisesRegex(bench.BenchmarkError, '1,000'):
            bench.replay(None, 'fixture', 'cpu', rows[:-1], queues, 1, io.StringIO(), {}, True)


if __name__ == '__main__':
    unittest.main()
