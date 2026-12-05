"""Offline tests of the CPU serving contract, without loading the encoder."""
import io
import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import rehearsal_server


class RehearsalServerTests(unittest.TestCase):
    def setUp(self):
        self.model = Mock()
        self.model.encoder.device = SimpleNamespace(type="cpu")
        loader = Mock(return_value=self.model)
        torch = SimpleNamespace(device=lambda _: self.model.encoder.device,
                                version=SimpleNamespace(cuda=None), __version__="2.14.1+cpu")
        with patch.dict("sys.modules", {"torch": torch, "decision_model": SimpleNamespace(
                DecisionModel=SimpleNamespace(load=loader))}), \
                patch.dict("os.environ", {"TORCH_THREADS": "4", "PORT": "8080"}), \
                patch("rehearsal_server.Path.read_text", return_value='{"model": "pinned"}'), \
                patch("rehearsal_server.HTTPServer") as server:
            rehearsal_server.main("cpu")
            self.handler_class = server.call_args.args[1]
        loader.assert_called_once_with(threads=4, device=str(self.model.encoder.device), model="/encoder")

    def post(self, body):
        handler = self.handler_class.__new__(self.handler_class)
        handler.path = "/decide"
        handler.headers = {"Content-Length": str(len(body))}
        handler.rfile = io.BytesIO(body)
        handler.send_json = Mock()
        handler.do_POST()
        return handler.send_json.call_args.args

    def test_route_and_abstention_keep_legacy_trace_fields(self):
        for index, abstain in enumerate((False, True), 1):
            self.model.decide.return_value = {"queue": "a", "confidence": .8, "abstain": abstain}
            status, result = self.post(json.dumps({"text": "example"}).encode())
            self.assertEqual(status, 200)
            self.assertEqual(result["queue"], "a")
            self.assertEqual(result["confidence"], .8)
            self.assertIs(result["abstain"], abstain)
            self.assertEqual(result["final_queue"], None if abstain else "a")
            self.assertEqual(result["status"], "human_review_required" if abstain else "routed")
            self.assertEqual(result["request_index"], index)
            self.assertEqual(result["device"], "cpu")
            self.assertGreaterEqual(result["latency_ms"], 0)
            self.assertGreaterEqual(result["startup_ms"], 0)
            self.assertNotIn("text", result)

    def test_inference_failure_does_not_echo_request(self):
        self.model.decide.side_effect = ValueError("private request")
        self.assertEqual(self.post(b'{"text": "private request"}'),
                         (500, {"error": "inference failed"}))

    def test_rejects_invalid_or_oversized_bodies_without_inference(self):
        for body in (b"", b"not JSON", b"{}", b'{"text": 1}', b'{"text": " "}',
                     json.dumps({"text": "x" * 2001}).encode(), b"x" * 32769):
            with self.subTest(size=len(body)):
                status, result = self.post(body)
                self.assertEqual(status, 400)
                self.assertEqual(set(result), {"error"})
        self.model.decide.assert_not_called()


if __name__ == "__main__":
    unittest.main()
