"""Offline fixtures for the rehearsal protocol; no network or model imports."""
import io
import json
import signal
import unittest
from unittest.mock import MagicMock, patch

import bench_run as bench


class RehearsalFixtures(unittest.TestCase):
    def setUp(self):
        self.connection = MagicMock()
        self.token = "fake.fixture.signature"
        self.queues = {"a", "b"}
        self.response = {**bench.PINS, "instance": "a" * 32, "revision": "next27-bench-test-00001-abc",
                         "threads": 4, "torch_version": "2.14.1+cpu", "cuda_version": None,
                         "device": "cpu", "accelerator": None, "startup_ms": 50,
                         "request_index": 1, "queue": "a", "confidence": .8, "abstain": False,
                         "latency_ms": 3.5}

    def test_origin_is_allowlisted(self):
        for origin in ("https://next27-bench-cpu-123456.us-central1.run.app",
                       "https://next27-bench-l4-abcd1234-uc.a.run.app/"):
            self.assertEqual(bench.run_host(origin), origin.removeprefix("https://").rstrip("/"))
        for origin in ("http://next27-bench-l4-abcd1234-uc.a.run.app",
                       "https://next27-bench-l4-abcd1234-uw.a.run.app",
                       "https://next27-bench-cpu-123456.europe-west1.run.app",
                       "https://next27-bench-l4-abcd1234-uc.a.run.app.evil.test",
                       "https://next27-bench-l4-abcd1234-uc.a.run.app@evil.test",
                       "https://other-app-abcd1234-uc.a.run.app",
                       "https://next27-bench-l4-abcd1234-uc.a.run.app:443",
                       "https://next27-bench-l4-abcd1234-uc.a.run.app/decide",
                       "https://next27-bench-l4-abcd1234-uc.a.run.app?x=1"):
            with self.subTest(origin=origin), self.assertRaises(bench.BenchmarkError):
                bench.run_host(origin)

    def test_exact_real_workload_and_baseline(self):
        rows, queues = bench.load_workload()
        self.assertEqual(len(rows), 1000)
        self.assertEqual(len(queues), 10)
        self.assertEqual(len({row[0] for row in rows}), 1000)
        self.assertEqual(rows[0][:4], (0, "How do I locate my card?", "card_issuing", "fraud_security"))

    def test_auth_in_header_only_and_redirect_fails_closed(self):
        response = self.connection.getresponse.return_value.__enter__.return_value
        response.status = 307
        response.getheader.return_value = "https://evil.test/"
        with self.assertRaisesRegex(bench.BenchmarkError, "redirects are forbidden"):
            bench.post(self.connection, self.token, "pinned question")
        self.connection.request.assert_called_once()
        (method, path), kwargs = self.connection.request.call_args
        self.assertEqual((method, path), ("POST", "/decide"))
        self.assertEqual(json.loads(kwargs["body"]), {"text": "pinned question"})
        self.assertEqual(kwargs["headers"]["Authorization"], "Bearer " + self.token)
        response.read.assert_not_called()

    def test_wrong_device_model_and_instance_are_rejected(self):
        def validate(reply, device="cpu", instance=None):
            return bench.validate_reply(reply, device, self.queues, 1, instance)

        validate(self.response)
        l4 = dict(self.response, device="cuda", accelerator="NVIDIA L4", torch_version="2.14.1+cu126",
                  cuda_version="12.6")
        validate(l4, "l4")
        for invalid, device, error in (
            (self.response, "l4", "Wrong device"),
            (dict(l4, accelerator="NVIDIA GB10"), "l4", "Wrong device"),
            (dict(self.response, head_sha256="unrecognized"), "cpu", "Unexpected model"),
            (dict(self.response, request_index=2), "cpu", "untouched instance"),
            (dict(self.response, confidence=float('nan')), "cpu", "Invalid decision"),
        ):
            with self.subTest(error=error), self.assertRaisesRegex(bench.BenchmarkError, error):
                validate(invalid, device)
        with self.assertRaisesRegex(bench.BenchmarkError, "changed mid-run"):
            validate(self.response, instance=("b" * 32, self.response["revision"]))

    def test_replay_counts_cold_and_warmup_separately_and_sanitizes(self):
        rows = [(3, "first", "a", "a", False, .8), (8, "second", "b", "b", True, .7)]
        replies = [dict(self.response, request_index=i, ignored=self.token) for i in range(1, 5)]
        replies[-1].update(abstain=True, latency_ms=7.5)
        summary, trace = {}, io.StringIO()
        with patch.object(bench, "post", side_effect=replies):
            bench.replay(self.connection, self.token, "cpu", rows, self.queues, 1, trace, summary)
        records = [json.loads(line) for line in trace.getvalue().splitlines()]
        self.assertEqual([record["phase"] for record in records], ["cold", "warmup", "warm", "warm"])
        self.assertEqual([record["row_id"] for record in records], [3, 3, 3, 8])
        self.assertEqual(summary["cold_first_request"]["request_index"], 1)
        self.assertEqual(summary["warm_completed"], 2)
        self.assertEqual(summary["warm_compute_ms"], {"p50": 5.5, "p95": 7.5})
        self.assertEqual((summary["accuracy"], summary["coverage"], summary["retained_accuracy"]), (.5, .5, 1))
        self.assertEqual(summary["baseline_queue_mismatches"], 1)
        self.assertNotIn(self.token, trace.getvalue())

    def test_wall_alarm_retains_failed_request_timing(self):
        trace, summary = io.StringIO(), {}
        rows = [(3, "first", "a", "a", False, .8)]
        previous = signal.signal(signal.SIGALRM, bench.expired)
        try:
            with patch.object(bench, "post", side_effect=lambda *_: signal.raise_signal(signal.SIGALRM)):
                with self.assertRaisesRegex(bench.BenchmarkError, "Wall-clock"):
                    bench.replay(self.connection, self.token, "cpu", rows, self.queues, 1, trace, summary)
        finally:
            signal.signal(signal.SIGALRM, previous)
        entry = json.loads(trace.getvalue())
        self.assertEqual(entry["phase"], "cold")
        self.assertGreaterEqual(entry["e2e_ms"], 0)
        self.assertEqual(summary["warm_completed"], 0)


if __name__ == "__main__":
    unittest.main()
