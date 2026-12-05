"""Offline presenter checks; no real model or network calls."""
import importlib.util
import io
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]


class PresenterTest(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.spec_from_file_location("presenter", ROOT / "ui/server.py")
        assert spec is not None and spec.loader is not None
        self.ui = importlib.util.module_from_spec(spec)
        model = Mock(threshold=0.65)
        with patch.dict(sys.modules, {"decision_model": SimpleNamespace(DecisionModel=Mock(load=Mock(return_value=model)))}):
            spec.loader.exec_module(self.ui)
        self.remote = self.ui.RemoteModel("https://next27-rr-cpu-123.us-central1.run.app", "a.b.c")
        setattr(self.ui, "REMOTE", self.remote)
        self.text = next(iter(self.remote.fixtures))
        self.reply = {**self.ui.bench.PINS, "device": "cpu", "accelerator": None,
                      "torch_version": "2.14.1+cpu", "cuda_version": None, "threads": 4,
                      "instance": "a" * 32, "revision": "next27-rr-cpu-00001-abc", "request_index": 10,
                      "queue": "transfers", "confidence": 0.5, "abstain": True,
                      "latency_ms": 180, "startup_ms": 40000, "status": "human_review_required",
                      "final_queue": None}

    def request(self, text):
        body = json.dumps({"text": text}).encode()
        request = SimpleNamespace(path="/api/decide", headers={"Content-Length": str(len(body))},
                                  rfile=io.BytesIO(body), _send=Mock())
        self.ui.H.do_POST(request)
        return request._send.call_args.args

    def test_only_pinned_fixtures_sent(self):
        self.assertEqual(len(self.remote.fixtures), 5)
        with patch.object(self.ui.http.client, "HTTPSConnection") as connect:
            self.assertEqual(self.request("not a public fixture")[0], 400)
            connect.assert_not_called()
        self.assertEqual(self.ui.meta()["mode"], "remote")

    def test_validated_reply_never_returns_private_metadata(self):
        with patch.object(self.ui.http.client, "HTTPSConnection") as connect, \
                patch.object(self.ui.bench, "post", return_value=self.reply) as post:
            code, result = self.request(self.text)
            self.assertEqual(code, 200)
            self.assertEqual(result["status"], "human_review_required")
            self.assertIsNone(result["final_queue"])
            self.assertEqual(set(result["decision"]), {"queue", "confidence", "abstain"})
            post.assert_called_once_with(connect.return_value, "a.b.c", self.text)
            connect.return_value.close.assert_called_once()

    def test_invalid_reply_fails_closed_without_retry(self):
        self.reply["final_queue"] = "transfers"
        with patch.object(self.ui.http.client, "HTTPSConnection"), \
                patch.object(self.ui.bench, "post", return_value=self.reply) as post:
            self.assertEqual(self.request(self.text), (502, {"error": "Remote CPU router unavailable or invalid response"}))
            post.assert_called_once()

    def test_rejects_unapproved_origins(self):
        for origin in ("http://next27-rr-cpu-123.us-central1.run.app", "https://example.com",
                       "https://next27-rr-cpu-123.us-central1.run.app/decide"):
            with self.subTest(origin=origin), self.assertRaises(self.ui.bench.BenchmarkError):
                self.ui.RemoteModel(origin, "a.b.c")


if __name__ == "__main__":
    unittest.main()
