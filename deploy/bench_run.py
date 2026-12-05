"""Replay the pinned matched BANKING77 rows against a private Cloud Run rehearsal."""
import argparse
import csv
import hashlib
import http.client
import io
import json
import math
import os
import re
import signal
import ssl
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PINS = json.loads((HERE / "model-identity.json").read_text())
HELDOUT_SHA = "9abf0d2f9f59993986837ea95a35de60c991f83c82180eb6b9007629b811c87c"
BASELINE_SHA = "7c3b4111433c7152a721960932f382afae8f2282797f37f910b8a9f8a1893e4b"
N = 1000
SERVICE = r"next27-bench-[a-z0-9]+(?:-[a-z0-9]+)*"
REVIEW_SERVICE = r"next27-rr-[a-z0-9]+(?:-[a-z0-9]+)*"
URL = re.compile(rf"https://({SERVICE}(?:-[a-z0-9]+-uc\.a|-\d+\.us-central1)\.run\.app)/?")
REVIEW_URL = re.compile(rf"https://({REVIEW_SERVICE}(?:-[a-z0-9]+-uc\.a|-\d+\.us-central1)\.run\.app)/?")
JWT = re.compile(r"[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+")


class BenchmarkError(Exception):
    pass


class SafeArgumentParser(argparse.ArgumentParser):
    def error(self, message):
        # argparse normally echoes invalid/extra argv values; a pasted credential
        # or private origin must never appear in diagnostics.
        self.exit(2, 'Invalid command arguments; use --help.\n')


def run_host(url, require_review_policy=False):
    match = (REVIEW_URL if require_review_policy else URL).fullmatch(url)
    if not match or len(match[1].split('.')[0]) > 63:
        prefix = "next27-rr-*" if require_review_policy else "next27-bench-*"
        raise BenchmarkError(f"URL must be the supplied HTTPS {prefix} us-central1 run.app service origin")
    return match[1]


def read_csv(path, sha):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha:
        raise BenchmarkError(f"Pinned input digest mismatch: {path.name}")
    return csv.DictReader(io.StringIO(raw.decode("utf-8"), newline=""))


def load_workload():
    full = list(read_csv(HERE.parent / "data/heldout.csv", HELDOUT_SHA))
    baseline = {int(row["row_id"]): row for row in
                read_csv(HERE.parent / "results/predictions_gemma.csv", BASELINE_SHA)}
    rows = []
    for row in full:
        if row["in_api_subsample"] != "True":
            continue
        row_id = int(row["row_id"])
        ref = baseline[row_id]
        if ref["true_queue"] != row["queue"] or ref["intent"] != row["intent"]:
            raise BenchmarkError("Baseline labels disagree with pinned held-out data")
        if not row["text"].strip() or len(row["text"]) > 2000:
            raise BenchmarkError("Pinned matched row violates request contract")
        rows.append((row_id, row["text"], row["queue"], ref["pred_queue"],
                     ref["abstain"].lower() == "true", float(ref["confidence"])))
    if len(rows) != N or len({row[0] for row in rows}) != N:
        raise BenchmarkError("Expected exactly 1,000 distinct matched held-out rows")
    return rows, {row["queue"] for row in full}


def post(connection, token, text):
    try:
        connection.request("POST", "/decide", body=json.dumps({"text": text}).encode(), headers={
            "Content-Type": "application/json", "Authorization": "Bearer " + token})
        with connection.getresponse() as response:
            if 300 <= response.status < 400:
                raise BenchmarkError(f"HTTP {response.status}: redirects are forbidden")
            if response.status != 200:
                raise BenchmarkError(f"HTTP {response.status}")
            body = response.read(8193)
    except (OSError, http.client.HTTPException) as exc:
        raise BenchmarkError(f"Transport failure ({type(exc).__name__})") from None
    if len(body) > 8192:
        raise BenchmarkError("Response too large")
    try:
        return json.loads(body)
    except (ValueError, RecursionError):
        raise BenchmarkError("Invalid response JSON") from None


def number(value):
    return type(value) in (int, float) and abs(value) <= 10**9


def validate_reply(reply, expected, queues, index, instance, require_review_policy=False):
    if not isinstance(reply, dict) or any(reply.get(k) != v for k, v in PINS.items()):
        raise BenchmarkError("Unexpected model identity")
    device = reply.get("device")
    accelerator = reply.get("accelerator")
    torch_version = reply.get("torch_version")
    cuda_version = reply.get("cuda_version")
    if expected == "cpu":
        device_ok = (device == "cpu" and accelerator is None and cuda_version is None
                     and torch_version == "2.14.1+cpu")
    else:
        device_ok = (device == "cuda" and accelerator in ("NVIDIA L4", "L4")
                     and cuda_version == "12.6" and torch_version == "2.14.1+cu126")
    if not device_ok:
        raise BenchmarkError(f"Wrong device/runtime: expected {expected}")
    key, revision = reply.get("instance"), reply.get("revision")
    if not isinstance(key, str) or not re.fullmatch(r"[a-f0-9]{32}", key):
        raise BenchmarkError("Missing instance identity")
    if not isinstance(revision, str) or not re.fullmatch(REVIEW_SERVICE if require_review_policy else SERVICE, revision):
        raise BenchmarkError("Missing rehearsal revision identity")
    process = (key, revision)
    if instance and instance != process:
        raise BenchmarkError("Instance or revision changed mid-run")
    actual = reply.get("request_index")
    if type(actual) is not int or actual != index:
        raise BenchmarkError("Expected sequential requests starting at process request 1; use an untouched instance")
    queue = reply.get("queue")
    confidence, abstain = reply.get("confidence"), reply.get("abstain")
    compute, startup, threads = reply.get("latency_ms"), reply.get("startup_ms"), reply.get("threads")
    if (not isinstance(queue, str) or queue not in queues or not number(confidence) or not 0 <= confidence <= 1
            or type(abstain) is not bool or not number(compute) or compute < 0
            or not number(startup) or startup < 0 or type(threads) is not int or not 1 <= threads <= 256):
        raise BenchmarkError("Invalid decision/timing payload")
    decision = {k: reply[k] for k in ("device", "accelerator", "torch_version", "cuda_version", "threads",
                                      "instance", "revision", "startup_ms", "request_index", "queue",
                                      "confidence", "abstain", "latency_ms")}
    if require_review_policy:
        if expected != 'cpu' or threads != 4:
            raise BenchmarkError('Review-policy rehearsal requires CPU and four threads')
        status = "human_review_required" if abstain else "routed"
        final_queue = None if abstain else queue
        if reply.get("status") != status or "final_queue" not in reply or reply["final_queue"] != final_queue:
            raise BenchmarkError("Invalid human review policy")
        decision.update(status=status, final_queue=final_queue)
    return process, decision


def timings(values):
    if not values:
        return None
    ordered = sorted(values)
    return {"p50": statistics.median(ordered), "p95": ordered[math.ceil(.95 * len(ordered)) - 1]}


def replay(connection, token, expected, rows, queues, warmups, trace, summary, require_review_policy=False):
    instance = None
    measured = []
    trials = [("warmup", rows[:warmups]), ("warm", rows)]
    if require_review_policy:
        if expected != 'cpu':
            raise BenchmarkError('Review-policy rehearsal requires CPU')
        if len(rows) != N or len({row[0] for row in rows}) != N or not 1 <= warmups <= 20:
            raise BenchmarkError("Expected 1,000 distinct rows and 1–20 warmups")
        summary["require_review_policy"] = True
    else:
        trials.insert(0, ("cold", rows[:1]))
    index = 0
    for phase, samples in trials:
        for row_id, text, gold, ref_queue, ref_abstain, ref_confidence in samples:
            index += 1
            start = time.perf_counter()
            record = {"phase": phase, "row_id": row_id, "gold_queue": gold}
            try:
                raw = post(connection, token, text)
                elapsed = (time.perf_counter() - start) * 1000
                instance, decision = validate_reply(raw, expected, queues, index, instance, require_review_policy)
                record.update(decision, e2e_ms=elapsed, baseline_queue=ref_queue,
                              baseline_abstain=ref_abstain, baseline_confidence=ref_confidence)
                if phase == "cold":
                    summary["cold_first_request"] = record
                if phase == "warm":
                    measured.append(record)
            except BenchmarkError as exc:
                record.update(e2e_ms=(time.perf_counter() - start) * 1000, error=str(exc))
                raise
            finally:
                trace.write(json.dumps(record) + "\n")
                trace.flush()
                summary["warm_completed"] = len(measured)

    summarize_warm(measured, summary)


def summarize_warm(measured, summary):
    total = len(measured)
    retained = [r for r in measured if not r["abstain"]]
    summary.update(warm_e2e_ms=timings([r["e2e_ms"] for r in measured]),
                   warm_compute_ms=timings([r["latency_ms"] for r in measured]),
                   accuracy=sum(r["queue"] == r["gold_queue"] for r in measured) / total,
                   coverage=len(retained) / total,
                   retained_accuracy=(sum(r["queue"] == r["gold_queue"] for r in retained) / len(retained)
                                      if retained else None),
                   baseline_queue_mismatches=sum(r["queue"] != r["baseline_queue"] for r in measured),
                   baseline_abstain_mismatches=sum(r["abstain"] != r["baseline_abstain"] for r in measured),
                   baseline_max_absolute_confidence_delta=max(abs(float(r["confidence"]) - float(r["baseline_confidence"]))
                                                              for r in measured))


def expired(*_):
    raise BenchmarkError("Wall-clock deadline exceeded")


def main():
    parser = SafeArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True, help="Exact rehearsal service origin from the deployer")
    parser.add_argument("--expect-device", choices=("cpu", "l4"), required=True)
    parser.add_argument("--out-dir", required=True, type=Path, help="New directory for requests.jsonl and summary.json")
    parser.add_argument("--wall-seconds", type=int, default=300)
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--require-review-policy", action="store_true",
                        help="Validate final routing policy on next27-rr-*; warmups only before measured rows")
    args = parser.parse_args()
    if not 1 <= args.wall_seconds <= 3600 or not 1 <= args.warmups <= 20:
        parser.error("wall-seconds must be 1–3600 and warmups 1–20")
    if args.require_review_policy and args.expect_device != 'cpu':
        parser.error('Review-policy rehearsal requires CPU')
    os.umask(0o077)
    try:
        host = run_host(args.url, args.require_review_policy)
        args.out_dir.mkdir()
    except (BenchmarkError, OSError) as exc:
        print(f"Rehearsal not started: {exc}", file=sys.stderr)
        return 1

    start = time.perf_counter()
    summary = {"complete": False, "host": host, "expected_device": args.expect_device, "matched_rows": N,
               "warmups": args.warmups, "wall_limit_s": args.wall_seconds, "heldout_sha256": HELDOUT_SHA,
               "baseline_sha256": BASELINE_SHA, "warm_completed": 0, **PINS}
    signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, args.wall_seconds)
    connection = None
    try:
        rows, queues = load_workload()
        if sys.stdin.isatty():
            raise BenchmarkError("Pipe the ID token on stdin, not at an interactive terminal")
        token = sys.stdin.readline(8193).strip()
        if not JWT.fullmatch(token) or len(token) > 8192:
            raise BenchmarkError("Expected an ID token from stdin")
        connection = http.client.HTTPSConnection(host, timeout=min(args.wall_seconds, 240),
                                                   context=ssl.create_default_context())
        with (args.out_dir / "requests.jsonl").open("x", encoding="utf-8") as trace:
            replay(connection, token, args.expect_device, rows, queues, args.warmups, trace, summary,
                   args.require_review_policy)
        summary["complete"] = True
    except BenchmarkError as exc:
        summary["error"] = str(exc)
    except (KeyError, ValueError, OSError, csv.Error) as exc:
        summary["error"] = f"Local workload/output failure ({type(exc).__name__})"
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        if connection is not None:
            connection.close()
        summary["wall_elapsed_s"] = time.perf_counter() - start
        (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out_dir / 'summary.json'}")
    if not summary["complete"]:
        print(f"Rehearsal incomplete: {summary['error']}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
