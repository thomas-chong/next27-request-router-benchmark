"""Presenter UI for support request routing (127.0.0.1 only).

Default: python ui/server.py (local CPU; no external calls).
Optional: --remote HTTPS_ORIGIN reads an already obtained ID token from stdin
and sends only the five pinned public demo fixtures to the private CPU router.
Abstentions remain unresolved; the comparison is always precomputed.
"""
import http.client
import ssl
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
from config import QUEUE_NAMES, QUEUES, RESULTS  # noqa: E402
sys.path.insert(0, str(ROOT / "deploy"))
import bench_run as bench  # noqa: E402
from overnight_cases import load_cases  # noqa: E402

MODEL = None
REMOTE = None
LOCK = threading.Lock()


class RemoteModel:
    threshold = 0.65

    def __init__(self, origin, token):
        self.host = bench.run_host(origin, require_review_policy=True)
        if len(token) > 8192 or not bench.JWT.fullmatch(token):
            raise bench.BenchmarkError("Expected piped ID token")
        self.token = token
        cases, self.queues = load_cases()
        self.fixtures = {case[1] for case in cases}

    def decide(self, text):
        if text not in self.fixtures:
            raise ValueError("Only pinned public fixtures are allowed")
        connection = http.client.HTTPSConnection(self.host, timeout=90, context=ssl.create_default_context())
        try:
            reply = bench.post(connection, self.token, text)
            if not isinstance(reply, dict) or type(reply.get("request_index")) is not int or reply["request_index"] < 1:
                raise bench.BenchmarkError("Invalid response")
            _, validated = bench.validate_reply(reply, "cpu", self.queues, reply["request_index"], None, True)
            return {k: validated[k] for k in ("queue", "confidence", "abstain")}
        finally:
            connection.close()


def init_local():
    global MODEL
    from decision_model import DecisionModel
    MODEL = DecisionModel.load(threads=2)
    MODEL.decide("warm up")


# Existing fixture tests import the module with a mocked local model loader.
# The executable entry point initializes only the selected mode.
if __name__ != "__main__":
    init_local()


def meta():
    model = REMOTE or MODEL
    assert model is not None
    rows = [l for l in (RESULTS / "comparison.md").read_text().splitlines() if l.startswith("|")]
    table = [[c.strip() for c in l.strip("|").split("|")] for l in rows if not l.startswith("|---")]
    m = json.loads((RESULTS / "metrics.json").read_text())
    cs = m["systems"]["cascade"]["full"]
    return {"queues": [{"name": q, "desc": QUEUES[q][0].split(":")[0]} for q in QUEUE_NAMES],
            "threshold": model.threshold,
            "mode": "remote" if REMOTE else "local",
            "requests": json.loads((RESULTS / "demo_requests.json").read_text()),
            "comparison": table,
            "full": {"n": cs["n"], "coverage": round(cs["coverage_by_gemma"] * 100, 1),
                     "abstain_pct": round(cs["abstain_rate"] * 100, 1),
                     "acc_kept": round(cs["accuracy_gemma_kept"] * 100, 1),
                     "historical_flash_lite_acc": round(cs["accuracy"] * 100, 1)}}


class H(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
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
        if self.path != "/api/decide":
            return self._send(404, {"error": "not found"})
        try:
            n = int(self.headers.get("Content-Length") or 0)
            if not 0 < n <= 8192:
                raise ValueError
            body = json.loads(self.rfile.read(n))
            text = body["text"]
            if not isinstance(text, str) or not text.strip() or len(text) > 500:
                raise ValueError
        except (ValueError, KeyError, TypeError):
            return self._send(400, {"error": "body must be {\"text\": <1-500 chars>}"})
        if REMOTE and text not in REMOTE.fixtures:
            return self._send(400, {"error": "Remote mode accepts only pinned public demo fixtures"})
        with LOCK:
            t0 = time.perf_counter()
            if REMOTE:
                try:
                    d = REMOTE.decide(text)
                except Exception:
                    return self._send(502, {"error": "Remote CPU router unavailable or invalid response"})
            else:
                assert MODEL is not None
                d = MODEL.decide(text)
            ms = (time.perf_counter() - t0) * 1000
        return self._send(200, {"decision": d, "ms": round(ms),
                                "status": "human_review_required" if d["abstain"] else "routed",
                                "final_queue": None if d["abstain"] else d["queue"]})


if __name__ == "__main__":
    ap = bench.SafeArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=8751)
    ap.add_argument("--remote", metavar="HTTPS_ORIGIN", help="private CPU Cloud Run; ID token via stdin")
    a = ap.parse_args()
    if a.remote is not None:
        try:
            REMOTE = RemoteModel(a.remote, sys.stdin.readline(8193).strip())
        except Exception:
            raise SystemExit("Remote setup failed: invalid origin, token or pinned fixtures") from None
    else:
        init_local()
    mode = "remote CPU, pinned public fixtures only" if REMOTE else "local CPU, offline"
    print(f"routing UI on http://127.0.0.1:{a.port} ({mode})", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()
