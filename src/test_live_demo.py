"""Offline policy tests using the public pinned requests and their saved model predictions.

These test the demo policy and presentation, not fresh model inference.
"""
import csv
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import live_demo
from config import RESULTS
from decision_model import BENCHMARK_ENCODER_REVISION, DecisionModel, load_encoder

ROOT = Path(__file__).resolve().parents[1]


class LiveDemoTest(unittest.TestCase):
    def setUp(self):
        self.requests = json.loads((RESULTS / "demo_requests.json").read_text())
        with (RESULTS / "predictions_gemma.csv").open() as f:
            rows = {int(r["row_id"]): r for r in csv.DictReader(f)}
        self.decisions = {}
        for req in self.requests:
            row = rows[req["row_id"]]
            self.decisions[req["text"]] = {"queue": row["pred_queue"],
                                           "confidence": round(float(row["confidence"]), 4),
                                           "abstain": row["abstain"] == "True"}
        self.model = Mock(threshold=0.65)
        self.model.decide.side_effect = lambda text: self.decisions.get(text, {}).copy()

    def load_server(self, path):
        spec = importlib.util.spec_from_file_location("test_demo_server", ROOT / path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        with patch.object(DecisionModel, "load", return_value=self.model):
            spec.loader.exec_module(module)
        return module

    def request(self, handler, path, text):
        body = json.dumps({"text": text}).encode()
        req = SimpleNamespace(path=path, headers={"Content-Length": str(len(body))},
                              rfile=io.BytesIO(body), _send=Mock())
        handler.do_POST(req)
        return req._send.call_args.args

    def test_terminal_routes_only_confident_cases(self):
        with tempfile.TemporaryDirectory() as directory:
            dest = Path(directory)
            for name in ("demo_requests.json", "comparison.md", "metrics.json"):
                (dest / name).write_bytes((RESULTS / name).read_bytes())
            output = io.StringIO()
            with patch.object(live_demo, "RESULTS", dest), patch.object(DecisionModel, "load", return_value=self.model), \
                    patch.object(sys, "argv", ["live_demo.py", "--delay", "0"]), redirect_stdout(output):
                live_demo.main()
            log = json.loads((dest / "recording" / "live_demo_log.json").read_text())
        abstained = [r for r in log if r["status"] == "human_review_required"]
        self.assertEqual([r["row_id"] for r in abstained], [1204])
        self.assertEqual(abstained[0]["gemma"]["queue"], "top_ups")
        self.assertAlmostEqual(abstained[0]["gemma"]["confidence"], 0.5656)
        self.assertIsNone(abstained[0]["final"])
        self.assertEqual(len([r for r in log if r["status"] == "routed"]), 4)
        for row in log:
            self.assertNotIn("gemini", row)
            if row["status"] == "routed":
                self.assertEqual(row["final"], row["gemma"]["queue"])
        self.assertIn("Human review required — unresolved", output.getvalue())
        self.assertIn("Historical Flash-Lite fallback experiment only", output.getvalue())

    def test_http_demo_handlers_leave_abstentions_unresolved(self):
        ui = self.load_server("ui/server.py")
        service = self.load_server("src/server.py")
        for handler, path in ((ui.H, "/api/decide"), (service.Handler, "/decide")):
            for req in self.requests:
                with self.subTest(path=path, row_id=req["row_id"]):
                    code, result = self.request(handler, path, req["text"])
                    d = self.decisions[req["text"]]
                    self.assertEqual(code, 200)
                    self.assertEqual(result["status"], "human_review_required" if d["abstain"] else "routed")
                    self.assertEqual(result["final_queue"], None if d["abstain"] else d["queue"])
            self.assertEqual(self.request(handler, "/api/fallback", "test")[0], 404)
        self.assertNotIn("fallback_model", ui.meta())

    def test_default_encoder_uses_the_pinned_offline_revision(self):
        fake_encoder = Mock()
        with patch.dict(sys.modules, {"torch": SimpleNamespace(set_num_threads=Mock()),
                                      "sentence_transformers": SimpleNamespace(SentenceTransformer=fake_encoder)}):
            load_encoder(threads=2)
            args, kwargs = fake_encoder.call_args
            self.assertEqual(kwargs, {"device": "cpu", "local_files_only": True,
                                      "revision": BENCHMARK_ENCODER_REVISION})
            self.assertEqual(args, ("google/embeddinggemma-300m",))
            fake_encoder.reset_mock()
            load_encoder(model="/opt/encoder")
            fake_encoder.assert_called_once_with("/opt/encoder", device="cpu", local_files_only=True)

    def test_live_handlers_do_not_import_remote_clients(self):
        import ast
        for path in ("src/live_demo.py", "src/server.py", "ui/server.py"):
            with self.subTest(path=path):
                imports = [node.module for node in ast.walk(ast.parse((ROOT / path).read_text()))
                           if isinstance(node, ast.ImportFrom)]
                self.assertTrue(set(imports).isdisjoint({"api_eval", "gemini_client", "decision_eval"}))
        self.assertNotIn("/api/fallback", (ROOT / "ui/index.html").read_text())


if __name__ == "__main__":
    unittest.main()
