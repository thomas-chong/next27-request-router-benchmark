"""Local web UI for the T1 routing demo (127.0.0.1 only, CPU only).

  cd demos/complaint-routing-gemma && CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 .venv/bin/python ui/server.py

/api/decide runs the real decision model (EmbeddingGemma-300m + trained head, src/decision_model.py) on CPU.
/api/fallback calls the real Gemini fallback (api_eval.classify, logged in results/spend.jsonl).
The comparison panel reads the precomputed results/comparison.md, metrics.json and coverage_curve.png.
GEMINI_API_KEY is used by the Gemini client only; this server never reads, prints or returns it.
"""
import argparse
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("HF_HUB_OFFLINE", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from api_eval import classify  # noqa: E402
from config import FALLBACK_MODEL, QUEUE_NAMES, QUEUES, RESULTS  # noqa: E402
from decision_model import DecisionModel  # noqa: E402

MODEL = DecisionModel.load(threads=2)
MODEL.decide("warm up")
LOCK = threading.Lock()


def meta():
    rows = [l for l in (RESULTS / "comparison.md").read_text().splitlines() if l.startswith("|")]
    table = [[c.strip() for c in l.strip("|").split("|")] for l in rows if not l.startswith("|---")]
    m = json.loads((RESULTS / "metrics.json").read_text())
    cs = m["systems"]["cascade"]["full"]
    return {"queues": [{"name": q, "desc": QUEUES[q][0].split(":")[0]} for q in QUEUE_NAMES],
            "threshold": MODEL.threshold, "fallback_model": FALLBACK_MODEL,
            "requests": json.loads((RESULTS / "demo_requests.json").read_text()),
            "comparison": table,
            "full": {"n": cs["n"], "coverage": round(cs["coverage_by_gemma"] * 100, 1),
                     "acc_kept": round(cs["accuracy_gemma_kept"], 3), "acc_overall": round(cs["accuracy"], 3)}}


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json"):
        b = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            return self._send(200, (Path(__file__).parent / "index.html").read_bytes(), "text/html; charset=utf-8")
        if self.path == "/api/meta":
            return self._send(200, meta())
        if self.path == "/coverage_curve.png":
            return self._send(200, (RESULTS / "coverage_curve.png").read_bytes(), "image/png")
        self._send(404, {"error": "not found"})

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        text = json.loads(self.rfile.read(n) or b"{}").get("text", "").strip()[:500]
        if not text:
            return self._send(400, {"error": "empty"})
        if self.path == "/api/decide":
            with LOCK:
                t0 = time.perf_counter()
                d = MODEL.decide(text)
                ms = (time.perf_counter() - t0) * 1000
            return self._send(200, {"decision": d, "ms": round(ms)})
        if self.path == "/api/fallback":
            g = classify(FALLBACK_MODEL, text, purpose="ui_demo")
            return self._send(200, {"queue": g["pred_queue"], "confidence": g["confidence"],
                                    "ms": round(g["latency_s"] * 1000), "model": FALLBACK_MODEL})
        self._send(404, {"error": "not found"})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8751)
    a = ap.parse_args()
    print(f"routing UI on http://127.0.0.1:{a.port} (CPU only)", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()
