"""Operator-only replay of the five pinned public cases after an observed idle interval."""
import csv
import hashlib
import http.client
import json
import os
import signal
import ssl
import sys
import time
from pathlib import Path

import bench_run as bench

DEMO_SHA = "baa6e4647193f08017fcfd6adfbc09133936d8001b25ee1d5614b6fd666cf6d9"


def load_cases():
    root = bench.HERE.parent
    raw = (root / "results/demo_requests.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != DEMO_SHA:
        raise bench.BenchmarkError("Demo fixture digest mismatch")
    heldout = {int(r["row_id"]): r for r in bench.read_csv(root / "data/heldout.csv", bench.HELDOUT_SHA)}
    predictions = {int(r["row_id"]): r for r in bench.read_csv(root / "results/predictions_gemma.csv", bench.BASELINE_SHA)}
    queues = {r["queue"] for r in heldout.values()}
    cases = []
    for fixture in json.loads(raw):
        row_id = fixture["row_id"]
        row, ref = heldout[row_id], predictions[row_id]
        if (type(row_id) is not int or fixture["text"] != row["text"]
                or fixture["true_queue"] != row["queue"] or ref["true_queue"] != row["queue"]
                or ref["intent"] != row["intent"] or ref["pred_queue"] not in queues
                or not row["text"].strip() or len(row["text"]) > 2000):
            raise bench.BenchmarkError("Demo fixture disagrees with pinned data")
        cases.append((row_id, row["text"], row["queue"], ref["pred_queue"],
                      ref["abstain"].lower() == "true", float(ref["confidence"])))
    if len(cases) != 5 or len({r[0] for r in cases}) != 5:
        raise bench.BenchmarkError("Expected five distinct demo cases")
    return cases, queues


def prior_run(source, host, idle_start, idle_end):
    summary_path, trace_path = source / "summary.json", source / "requests.jsonl"
    if not (max(summary_path.stat().st_mtime, trace_path.stat().st_mtime)
            <= idle_start < idle_end <= time.time() and idle_end - idle_start >= 900):
        raise bench.BenchmarkError("Invalid observed idle interval")
    summary = json.loads(summary_path.read_text())
    warmups, expected = summary.get("warmups"), summary.get("expected_device")
    if (summary.get("complete") is not True or summary.get("require_review_policy") is not True
            or summary.get("host") != host or summary.get("matched_rows") != bench.N
            or summary.get("warm_completed") != bench.N or summary.get("heldout_sha256") != bench.HELDOUT_SHA
            or summary.get("baseline_sha256") != bench.BASELINE_SHA
            or any(summary.get(k) != v for k, v in bench.PINS.items())
            or "error" in summary or "cold_first_request" in summary
            or type(warmups) is not int or not 1 <= warmups <= 20 or expected != "cpu"):
        raise bench.BenchmarkError("Expected completed pinned warm run on the same service")
    workload, queues = bench.load_workload()
    process: tuple[str, str] | None = None
    measured = []
    with trace_path.open(encoding="utf-8") as trace:
        for index, sample in enumerate(workload[:warmups] + workload, 1):
            row = json.loads(trace.readline())
            row_id, _, gold, baseline, abstain, confidence = sample
            phase = "warmup" if index <= warmups else "warm"
            if (row.get("phase") != phase or type(row.get("row_id")) is not int or row["row_id"] != row_id
                    or row.get("gold_queue") != gold or row.get("baseline_queue") != baseline
                    or row.get("baseline_abstain") is not abstain or row.get("baseline_confidence") != confidence
                    or "error" in row or not bench.number(row.get("e2e_ms")) or row["e2e_ms"] < 0):
                raise bench.BenchmarkError("Invalid prior trace")
            process, _ = bench.validate_reply({**bench.PINS, **row}, expected, queues, index, process, True)
            if phase == "warm":
                measured.append(row)
        if trace.readline():
            raise bench.BenchmarkError("Unexpected prior trace rows")
    metrics = {}
    bench.summarize_warm(measured, metrics)
    if any(summary.get(k) != v for k, v in metrics.items()):
        raise bench.BenchmarkError("Prior trace and summary disagree")
    # The hostname's generated suffix is not part of the Cloud Run service name.
    label = host.split(".")[0]
    service = label.rsplit("-", 2 if label.endswith("-uc") else 1)[0]
    if process is None or not process[1].startswith(service + "-"):
        raise bench.BenchmarkError("Prior revision does not belong to service")
    return expected, process


def replay(connection, token, expected, prior, cases, queues):
    records, process = [], None
    for index, (_, text, gold, baseline, abstain, confidence) in enumerate(cases, 1):
        timestamp = time.time()
        start = time.perf_counter()
        reply = bench.post(connection, token, text)
        elapsed = (time.perf_counter() - start) * 1000
        process, decision = bench.validate_reply(reply, expected, queues, index, process, True)
        if process[0] == prior[0] or process[1] != prior[1]:
            raise bench.BenchmarkError("Expected a distinct process on the prior revision")
        if decision['queue'] != baseline or decision['abstain'] is not abstain:
            raise bench.BenchmarkError('Pinned stage case did not reproduce the local routing policy')
        # Never copy arbitrary fields or identifiers into public evidence.
        record = {k: decision[k] for k in ("device", "threads", "startup_ms", "request_index", "queue",
                                           "confidence", "abstain", "latency_ms", "status", "final_queue")}
        record.update(instance="instance-2", case_index=index, measured_at_unix_s=timestamp,
                      e2e_ms=elapsed, gold_queue=gold, baseline_queue=baseline,
                      baseline_abstain=abstain, baseline_confidence=confidence)
        records.append(record)
    return records


def main():
    parser = bench.SafeArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True, help="Exact approved HTTPS review-service origin")
    parser.add_argument("--prior", required=True, type=Path, help="Private completed warm benchmark directory")
    parser.add_argument("--mode", required=True, choices=("operator-after-idle",),
                        help="Attest that the idle interval was independently observed")
    parser.add_argument("--idle-start", required=True, type=float, help="Observed idle start, Unix seconds")
    parser.add_argument("--idle-end", required=True, type=float, help="Observed idle end, Unix seconds")
    parser.add_argument("--wall-seconds", type=int, default=300)
    parser.add_argument("--out-dir", required=True, type=Path, help="New directory for redacted evidence")
    args = parser.parse_args()
    if not 1 <= args.wall_seconds <= 3600:
        parser.error("wall-seconds must be 1–3600")
    os.umask(0o077)
    connection = None
    previous = signal.signal(signal.SIGALRM, bench.expired)
    signal.setitimer(signal.ITIMER_REAL, args.wall_seconds)
    try:
        host = bench.run_host(args.url, True)
        expected, prior = prior_run(args.prior, host, args.idle_start, args.idle_end)
        cases, queues = load_cases()
        args.out_dir.mkdir()
        if sys.stdin.isatty():
            raise bench.BenchmarkError("Expected piped ID token")
        token = sys.stdin.readline(8193).strip()
        if len(token) > 8192 or not bench.JWT.fullmatch(token):
            raise bench.BenchmarkError("Expected piped ID token")
        connection = http.client.HTTPSConnection(host, timeout=min(args.wall_seconds, 240),
                                                   context=ssl.create_default_context())
        records = replay(connection, token, expected, prior, cases, queues)
        evidence = {"complete": True, "observation": "new_process_after_idle", "prior_instance": "instance-1",
                    "idle_start_unix_s": args.idle_start, "idle_end_unix_s": args.idle_end,
                    "cases": records}
        (args.out_dir / "cases.json").write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n")
    except (bench.BenchmarkError, AttributeError, TypeError, ValueError, OSError, KeyError, csv.Error):
        print("Case replay failed: invalid input, incomplete prior run, or invalid response", file=sys.stderr)
        return 1
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
        if connection is not None:
            connection.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
