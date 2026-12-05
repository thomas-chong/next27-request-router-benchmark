"""Offline contract checks for the operator's five-case replay."""
import io
import json
import sys
import tempfile
from contextlib import redirect_stderr
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import bench_run as bench
import overnight_cases as cases
import overnight_evidence as export


class OvernightCases(unittest.TestCase):
    def setUp(self):
        self.rows, self.queues = cases.load_cases()
        self.host = "next27-rr-test-123456.us-central1.run.app"
        self.prior = ("a" * 32, "next27-rr-test-00001-abc")
        self.token = "fake.fixture.signature"

    def reply(self, index, sample, instance="b", **extra):
        _, _, _, queue, abstain, confidence = sample
        return {**bench.PINS, "instance": instance * 32, "revision": self.prior[1],
                "threads": 4, "torch_version": "2.14.1+cpu", "cuda_version": None,
                "device": "cpu", "accelerator": None, "startup_ms": 50,
                "request_index": index, "queue": queue, "confidence": confidence, "abstain": abstain,
                "latency_ms": 3.5, "status": "human_review_required" if abstain else "routed",
                "final_queue": None if abstain else queue, **extra}

    def test_pinned_order_and_baseline(self):
        self.assertEqual([r[0] for r in self.rows], [557, 2198, 1204, 1646, 2014])
        self.assertEqual([r[4] for r in self.rows], [False, False, True, False, False])
        self.assertEqual(self.rows[2][2:4], ("identity_verification", "top_ups"))
        with patch.object(cases, "DEMO_SHA", "wrong"), self.assertRaises(bench.BenchmarkError):
            cases.load_cases()

    def test_replay_and_redaction(self):
        replies = [self.reply(i, sample, ignored=self.token) for i, sample in enumerate(self.rows, 1)]
        with patch.object(bench, "post", side_effect=replies) as post:
            results = cases.replay(MagicMock(), self.token, "cpu", self.prior, self.rows, self.queues)
        self.assertEqual([c.args[2] for c in post.call_args_list], [r[1] for r in self.rows])
        self.assertEqual([r["request_index"] for r in results], list(range(1, 6)))
        self.assertEqual(results[2]["status"], "human_review_required")
        self.assertIsNone(results[2]["final_queue"])
        self.assertEqual(results[0]["final_queue"], "card_faults")
        self.assertTrue(all(r["instance"] == "instance-2" and r["startup_ms"] == 50
                            and r["e2e_ms"] >= 0 and r["measured_at_unix_s"] > 0 for r in results))
        public = json.dumps(results)
        for value in (self.token, self.prior[1], "b" * 32, self.host, self.rows[0][1], '"row_id"'):
            self.assertNotIn(value, public)

    def test_reply_fail_closed_without_retry(self):
        first = self.reply(1, self.rows[0])
        for bad in (dict(first, instance=self.prior[0]), dict(first, request_index=2),
                    dict(first, revision="next27-rr-test-00002-abc"),
                    dict(first, status="human_review_required"), dict(first, final_queue=None)):
            with self.subTest(bad=bad), patch.object(bench, "post", return_value=bad) as post:
                with self.assertRaises(bench.BenchmarkError):
                    cases.replay(MagicMock(), self.token, "cpu", self.prior, self.rows, self.queues)
                post.assert_called_once()
        for bad in (self.reply(2, self.rows[1], instance="c"), self.reply(3, self.rows[1]),
                    self.reply(2, self.rows[1], abstain=True, status="human_review_required")):
            with patch.object(bench, "post", side_effect=[first, bad]) as post:
                with self.assertRaises(bench.BenchmarkError):
                    cases.replay(MagicMock(), self.token, "cpu", self.prior, self.rows, self.queues)
                self.assertEqual(post.call_count, 2)

    def test_cli_rejects_private_values_without_echoing(self):
        marker = 'private.fixture.never.echo'
        for entry in (cases.main, bench.main, export.main):
            for extra in ([marker], ['--wall-seconds', marker]):
                error = io.StringIO()
                with patch.object(sys, 'argv', ['run'] + extra), redirect_stderr(error), self.assertRaises(SystemExit) as exc:
                    entry()
                self.assertEqual(exc.exception.code, 2)
                self.assertNotIn(marker, error.getvalue())

    def test_case_requires_pinned_expected_handoff(self):
        wrong = self.reply(1, self.rows[0], abstain=True, status='human_review_required', final_queue=None)
        with patch.object(bench, 'post', return_value=wrong), self.assertRaises(bench.BenchmarkError):
            cases.replay(MagicMock(), self.token, 'cpu', self.prior, self.rows, self.queues)

    def test_prior_requires_complete_same_origin_and_ordered_trace(self):
        workload, _ = bench.load_workload()
        warmups = 1
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            summary = {**bench.PINS, "complete": True, "require_review_policy": True, "host": self.host,
                       "expected_device": "cpu", "matched_rows": bench.N, "warm_completed": bench.N,
                       "heldout_sha256": bench.HELDOUT_SHA, "baseline_sha256": bench.BASELINE_SHA,
                       "warmups": warmups}
            trace = []
            for i, row in enumerate(workload[:warmups] + workload, 1):
                row_id, _, gold, queue, abstain, confidence = row
                trace.append(dict(self.reply(i, row, instance="a"), row_id=row_id, gold_queue=gold,
                                  phase="warmup" if i <= warmups else "warm", e2e_ms=5,
                                  baseline_queue=queue, baseline_abstain=abstain, baseline_confidence=confidence))
            bench.summarize_warm(trace[warmups:], summary)
            def save():
                (path / "summary.json").write_text(json.dumps(summary))
                (path / "requests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in trace))
            def validate(host=self.host):
                now = time.time()
                with patch.object(cases.time, "time", return_value=now + 1000):
                    return cases.prior_run(path, host, now + 1, now + 901)
            save()
            self.assertEqual(validate(), ("cpu", self.prior))
            with patch.object(cases.time, 'time', return_value=time.time() + 1000), self.assertRaises(bench.BenchmarkError):
                cases.prior_run(path, self.host, time.time() - 1000, time.time() - 999)
            summary['expected_device'] = 'l4'
            save()
            with self.assertRaises(bench.BenchmarkError):
                validate()
            summary['expected_device'] = 'cpu'
            save()
            with self.assertRaises(bench.BenchmarkError):
                validate("next27-rr-other-123456.us-central1.run.app")
            with self.assertRaises(bench.BenchmarkError):
                cases.prior_run(path, self.host, 1, 2)
            summary["complete"] = False
            save()
            with self.assertRaises(bench.BenchmarkError):
                validate()
            summary["complete"] = True
            trace[-1]["request_index"] = 1
            save()
            with self.assertRaises(bench.BenchmarkError):
                validate()


if __name__ == "__main__":
    unittest.main()
