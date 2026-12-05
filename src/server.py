"""HTTP service for the Gemma decision model (the container in deploy/ runs this). Stdlib only.

POST /decide {"text": "..."} -> {"queue", "confidence", "abstain", "latency_ms", "status", "final_queue"}
GET  /healthz -> ok
A queue is only a candidate if abstain is true; final_queue is null and human review is required.
No human review integration or external API calls are implemented.
"""
import json
import os
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from decision_model import DecisionModel

MODEL = DecisionModel.load(threads=int(os.environ.get("TORCH_THREADS", "2")))


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self._send(200, {"status": "ok"} if self.path == "/healthz" else {"error": "not found"})

    def do_POST(self):
        if self.path != "/decide":
            return self._send(404, {"error": "not found"})
        try:
            n = int(self.headers.get("Content-Length", 0))
            text = json.loads(self.rfile.read(n))["text"]
            if not isinstance(text, str) or not text.strip() or len(text) > 2000:
                raise ValueError
        except (ValueError, KeyError, json.JSONDecodeError):
            return self._send(400, {"error": "body must be {\"text\": <1-2000 chars>}"})
        t0 = time.perf_counter()
        d = MODEL.decide(text)
        d["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        d["status"] = "human_review_required" if d["abstain"] else "routed"
        d["final_queue"] = None if d["abstain"] else d["queue"]
        self._send(200, d)

    def log_message(self, format, *args):
        pass


if __name__ == "__main__":
    ThreadingHTTPServer(("0.0.0.0", int(os.environ.get("PORT", "8080"))), Handler).serve_forever()
