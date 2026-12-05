"""Export only validated warm benchmark evidence from a completed local run (offline)."""
import argparse
import json
from pathlib import Path

import bench_run as bench


def sanitize(source):
    summary = json.loads((source / "summary.json").read_text())
    if (summary.get("complete") is not True or summary.get("require_review_policy") is not True
            or summary.get("matched_rows") != bench.N or summary.get("warm_completed") != bench.N
            or summary.get("heldout_sha256") != bench.HELDOUT_SHA
            or summary.get("baseline_sha256") != bench.BASELINE_SHA
            or any(summary.get(k) != v for k, v in bench.PINS.items())
            or "error" in summary or "cold_first_request" in summary):
        raise bench.BenchmarkError("Expected completed pinned review-policy run")
    warmups = summary.get("warmups")
    expected = summary.get("expected_device")
    if type(warmups) is not int or not 1 <= warmups <= 20 or expected not in ("cpu", "l4"):
        raise bench.BenchmarkError("Invalid benchmark parameters")
    workload, queues = bench.load_workload()
    samples = [("warmup", row) for row in workload[:warmups]] + [("warm", row) for row in workload]
    public_rows = []
    instance = None
    with (source / "requests.jsonl").open(encoding="utf-8") as trace:
        for index, (phase, sample) in enumerate(samples, 1):
            line = trace.readline()
            if not line:
                raise bench.BenchmarkError("Incomplete request trace")
            row = json.loads(line)
            row_id, _, gold, baseline, abstain, confidence = sample
            if (row.get("phase") != phase or type(row.get("row_id")) is not int or row["row_id"] != row_id
                    or row.get("gold_queue") != gold or row.get("baseline_queue") != baseline
                    or row.get("baseline_abstain") is not abstain or row.get("baseline_confidence") != confidence
                    or "error" in row or not bench.number(row.get("e2e_ms")) or row["e2e_ms"] < 0):
                raise bench.BenchmarkError("Trace disagrees with pinned workload or timing contract")
            instance, decision = bench.validate_reply({**bench.PINS, **row}, expected, queues, index, instance, True)
            decision.update(instance="instance-1", revision="revision-1", phase=phase, row_id=row_id,
                            gold_queue=gold, baseline_queue=baseline, baseline_abstain=abstain,
                            baseline_confidence=confidence, e2e_ms=row["e2e_ms"])
            public_rows.append(decision)
        if trace.readline():
            raise bench.BenchmarkError("Unexpected extra request trace rows")
    public_summary = {"complete": True, "require_review_policy": True, "expected_device": expected,
                      "matched_rows": bench.N, "warm_completed": bench.N, "warmups": warmups,
                      "heldout_sha256": bench.HELDOUT_SHA, "baseline_sha256": bench.BASELINE_SHA, **bench.PINS}
    metrics = {}
    bench.summarize_warm(public_rows[warmups:], metrics)
    if any(summary.get(k) != v for k, v in metrics.items()):
        raise bench.BenchmarkError("Summary metrics disagree with request trace")
    public_summary.update(metrics)
    return public_summary, public_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True, help="New directory for sanitized JSON files")
    args = parser.parse_args()
    try:
        summary, rows = sanitize(args.source)
        args.out_dir.mkdir()
        (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        (args.out_dir / "requests.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    except (bench.BenchmarkError, AttributeError, TypeError, ValueError, OSError, KeyError):
        parser.exit(1, "Evidence export failed: incomplete, invalid, or unavailable local run\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
