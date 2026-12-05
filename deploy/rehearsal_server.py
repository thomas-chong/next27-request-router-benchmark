"""Serve the pinned demo on CPU or an actual NVIDIA L4; never fall back."""
import json
import os
import re
import sys
import time
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path


def main(target):
    started = time.perf_counter()
    os.environ["CUDA_VISIBLE_DEVICES"] = "" if target == "cpu" else "0"
    import torch
    from decision_model import DecisionModel

    if target == "l4":
        if not torch.cuda.is_available():
            raise SystemExit("L4 required: CUDA unavailable")
        accelerator = torch.cuda.get_device_name(0)
        if not re.fullmatch(r"(?:NVIDIA )?L4", accelerator):
            raise SystemExit(f"L4 required: found {accelerator}")
        device = torch.device("cuda:0")
    elif target == "cpu" and torch.version.cuda is None:
        accelerator, device = None, torch.device("cpu")
    else:
        raise SystemExit("CPU requires a CPU-only PyTorch build; valid targets: cpu, l4")

    threads = int(os.environ.get("TORCH_THREADS", "4"))
    model = DecisionModel.load(threads=threads, device=str(device), model="/encoder")
    if model.encoder.device != device:
        raise SystemExit("Encoder loaded on the wrong device")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    metadata = json.loads(Path("/model-identity.json").read_text())
    metadata.update(device=device.type, accelerator=accelerator, threads=threads,
                    torch_version=torch.__version__, cuda_version=torch.version.cuda,
                    instance=uuid.uuid4().hex, revision=os.environ.get("K_REVISION"),
                    startup_ms=round((time.perf_counter() - started) * 1000, 3))
    request_index = 0

    class Handler(BaseHTTPRequestHandler):
        def send_json(self, status, payload):
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/healthz":
                self.send_json(200, {"status": "ok"})
            else:
                self.send_json(404, {"error": "not found"})

        def do_POST(self):
            nonlocal request_index
            if self.path != "/decide":
                self.send_json(404, {"error": "not found"})
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 32768:
                    raise ValueError
                text = json.loads(self.rfile.read(size))["text"]
                if not isinstance(text, str) or not text.strip() or len(text) > 2000:
                    raise ValueError
            except (ValueError, KeyError, TypeError):
                self.send_json(400, {"error": "body must be {text: <1-2000 chars>}"})
                return
            request_index += 1
            t0 = time.perf_counter()
            try:
                answer = model.decide(text)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
            except Exception:
                self.send_json(500, {"error": "inference failed"})
                return
            answer.update(latency_ms=round((time.perf_counter() - t0) * 1000, 3),
                          request_index=request_index, **metadata,
                          status="human_review_required" if answer["abstain"] else "routed",
                          final_queue=None if answer["abstain"] else answer["queue"])
            self.send_json(200, answer)

        def log_message(self, format, *args):
            pass

    HTTPServer(("0.0.0.0", int(os.environ.get("PORT", "8080"))), Handler).serve_forever()


if __name__ == "__main__":
    main(sys.argv[1])
