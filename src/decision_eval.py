"""Gemini Decision 1 on the frozen BANKING77 API subsample. Dry-run by default."""
import argparse
import csv
import hashlib
import http.client
import json
import math
import os
import stat
import time
from decimal import Decimal, InvalidOperation

from config import API_SUBSAMPLE, DATA, QUEUES, RESULTS

MODEL = "gemini-decision-1"
MODEL_DOC = "https://aistudio.google.com/docs/models/gemini-decision-1"
API_DOC = "https://aistudio.google.com/docs/decisions-api"
RATE = Decimal("0.10") / 1_000_000
MAX_INPUT = 262_144  # documented model limit, not the per-request workload estimate
MAX_REQUEST_USD = MAX_INPUT * RATE
RUN_CAP = Decimal("2")
CFP_CAP = Decimal("20")
PACE_SECONDS = 4  # serial, at most 15 starts/min; operator must check active project quotas
HELDOUT_SHA256 = "9abf0d2f9f59993986837ea95a35de60c991f83c82180eb6b9007629b811c87c"
JOURNAL = RESULTS / "api" / "gemini_decision_1.jsonl"
Q = "queue"
CRITERIA = {q: desc for q, (desc, _) in QUEUES.items()}


def payload(text):
    return json.dumps({"model": MODEL, "input": text, "questions": {Q: {
        "type": "choice", "instructions": "Route this digital bank customer request to the single team that owns it.",
        "criteria": CRITERIA,
    }}}, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode("utf-8")


def workload():
    source = DATA / "heldout.csv"
    if hashlib.sha256(source.read_bytes()).hexdigest() != HELDOUT_SHA256:
        raise ValueError("held-out file does not match the frozen benchmark")
    with source.open(encoding="utf-8", newline="") as f:
        rows = [(int(r["row_id"]), payload(r["text"])) for r in csv.DictReader(f) if r["in_api_subsample"] == "True"]
    if len(rows) != API_SUBSAMPLE or len({row_id for row_id, _ in rows}) != API_SUBSAMPLE or len(CRITERIA) != 10:
        raise ValueError("unexpected benchmark dimensions")
    return rows


def protocol_sha256(rows):
    return hashlib.sha256(b"\n".join(str(i).encode() + b":" + p for i, p in rows)).hexdigest()


def estimate(rows):
    # Intentionally pessimistic sizing heuristic, not Gemini tokenization: count even the
    # JSON syntax at one token per UTF-8 byte, plus 512 tokens/request for serving overhead.
    max_bytes = max(len(body) for _, body in rows)
    tokens_per_row = max_bytes + 512
    return {"requests": len(rows), "max_payload_bytes": max_bytes,
            "workload_tokens_per_row_estimate": tokens_per_row,
            "workload_usd_estimate": str(len(rows) * tokens_per_row * RATE),
            "documented_input_limit_tokens_per_request": MAX_INPUT,
            "per_request_reservation_usd": str(MAX_REQUEST_USD),
            "context_limit_all_requests_usd": str(len(rows) * MAX_REQUEST_USD),
            "protocol_sha256": protocol_sha256(rows)}


def logged_cfp_spend():
    total = Decimal(0)
    for path in (RESULTS / "spend.jsonl", RESULTS.parent.parent / "agent-action-policy" / "results" / "spend.jsonl"):
        if not path.exists():  # sibling ledger exists only in the original monorepo
            continue
        with path.open() as f:
            for line in f:
                row = json.loads(line, parse_float=Decimal)
                amount = row["usd"]
                if type(amount) not in (int, Decimal) or not Decimal(amount).is_finite() or amount < 0:
                    raise ValueError("invalid spend ledger amount")
                total += amount
    return total


def parse_usage(reply):
    usage = reply["usage"]
    n, out, total = (usage[k] for k in ("total_input_tokens", "total_output_tokens", "total_tokens"))
    if not all(type(v) is int for v in (n, out, total)) or not (0 < n <= MAX_INPUT and out == 0 and total == n):
        raise ValueError("unexpected token usage")
    return n


def parse_choice(reply):
    answer = reply["answers"][Q]
    p, choice = answer["probabilities"], answer["choice"]
    if (answer["type"] != "choice" or not isinstance(p, dict) or set(p) != set(CRITERIA)
            or not isinstance(choice, str) or choice not in p
            or not all(type(x) in (int, float) and 0 <= x <= 1 for x in p.values())
            or p[choice] < max(p.values()) or not math.isclose(sum(p.values()), 1, abs_tol=0.015)):
        raise ValueError("unexpected choice response")
    # Top-label ECE uses the selected outcome's probability, not the separate confidence field.
    return choice, p[choice]


def load_benchmark_key():
    key = os.environ.get("DECISION_BENCH_API_KEY", "")
    if not key:
        path = os.environ.get("DECISION_BENCH_API_KEY_FILE") or "~/.config/next27/decision-bench.key"
        try:
            # Nonblocking so a FIFO cannot stall before the descriptor check.
            fd = os.open(os.path.expanduser(path), os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        except (OSError, ValueError):
            raise ValueError("cannot open the benchmark key file; set DECISION_BENCH_API_KEY or provide a private key file") from None
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o600 or info.st_uid != os.getuid():
                raise ValueError("benchmark key file must be regular, owned by the current user, and mode 0600")
            with os.fdopen(fd, encoding="ascii", closefd=False) as f:
                key = f.read().strip()
        except (OSError, UnicodeError):
            raise ValueError("cannot read the benchmark key file") from None
        finally:
            os.close(fd)
    # Accept dotted authorization keys as well as legacy tokens; still reject whitespace and header controls.
    if not key or not key.isascii() or not all(c.isalnum() or c in "_.-" for c in key):
        raise ValueError("invalid benchmark key; set DECISION_BENCH_API_KEY or provide a private key file")
    return key


def post_decision(body, key):
    # Exact HTTPS host/path, no proxy or redirect handling, no retries, no key in URL or argv.
    conn = http.client.HTTPSConnection("generativelanguage.googleapis.com", timeout=30)
    try:
        conn.request("POST", "/v1beta/decisions", body, {"Content-Type": "application/json", "x-goog-api-key": key})
        with conn.getresponse() as resp:
            if resp.status != 200:
                raise RuntimeError(f"HTTP {resp.status}")
            return json.loads(resp.read(64 * 1024))
    finally:
        conn.close()


def run(rows, journal, cap, other_spend, request, *, pace=PACE_SECONDS):
    preflight = estimate(rows)
    if (not cap.is_finite() or not 0 < cap <= RUN_CAP or not other_spend.is_finite() or other_spend < 0):
        raise ValueError("invalid run cap or prior spend")
    cap = min(cap, CFP_CAP - other_spend)
    if max(Decimal(preflight["workload_usd_estimate"]), MAX_REQUEST_USD) >= cap:
        raise ValueError("estimated workload or first reservation does not fit both budgets")
    spent = Decimal(0)
    # Exclusive creation makes this a one-shot run, including incomplete runs. Never overwrite or
    # automatically resume: an unresolved reservation might have been charged after a timeout.
    with journal.open("x", encoding="utf-8") as f:
        def record(**event):
            f.write(json.dumps(event, allow_nan=False) + "\n")
            f.flush()
            os.fsync(f.fileno())

        record(event="start", model=MODEL, cap_usd=str(cap), **preflight)
        for index, (row_id, body) in enumerate(rows):
            if spent + MAX_REQUEST_USD > cap:
                record(event="stop", reason="budget", completed=index)
                return False
            record(event="reserve", row_id=row_id, usd=str(MAX_REQUEST_USD))
            started = time.monotonic()
            try:
                reply = request(body)
                latency = time.monotonic() - started
                n = parse_usage(reply)
            except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError, RuntimeError, OverflowError) as exc:
                # Keep the reservation outstanding; never persist exception details or server bodies.
                record(event="error", row_id=row_id, reason=type(exc).__name__)
                return False
            spent += n * RATE
            try:
                pred, prob = parse_choice(reply)
            except (ValueError, KeyError, TypeError, OverflowError):
                record(event="error", row_id=row_id, reason="invalid_choice", input_tokens=n, latency_s=latency)
                return False
            record(event="result", row_id=row_id, pred_queue=pred, confidence=prob, input_tokens=n, latency_s=latency)
            if index + 1 < len(rows):
                time.sleep(max(0.0, pace - (time.monotonic() - started)))
        record(event="complete", completed=len(rows), priced_input_usd=str(spent))
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--paid-run", action="store_true", help="authorize one metered Developer API run")
    ap.add_argument("--cap-usd", type=Decimal, help="explicit run ceiling, at most USD 2")
    ap.add_argument("--extra-cfp-spend-usd", type=Decimal,
                    help="required: reconciled spend/reservations outside the two repo ledgers (0 if none)")
    ap.add_argument("--ack-exclusive-cfp-spend", action="store_true",
                    help="confirm no other CfP spending from ledger snapshot through run end; no cross-run lock")
    args = ap.parse_args()
    if args.paid_run and not args.ack_exclusive_cfp_spend:
        ap.error("paid run requires --ack-exclusive-cfp-spend: reconcile prior charges/reserves and ensure exclusive CfP spending until the run ends (no cross-run lock)")
    rows = workload()
    other_spend = logged_cfp_spend()
    print(json.dumps({**estimate(rows), "logged_cfp_spend_usd": str(other_spend),
                      "cfp_cap_usd": str(CFP_CAP), "run_cap_usd": str(RUN_CAP),
                      "pace_seconds": PACE_SECONDS, "dry_run": not args.paid_run}, indent=2), flush=True)
    if not args.paid_run:
        return
    if (args.cap_usd is None or args.extra_cfp_spend_usd is None or not args.extra_cfp_spend_usd.is_finite()
            or args.extra_cfp_spend_usd < 0):
        ap.error("paid run requires --cap-usd and confirmed --extra-cfp-spend-usd")
    try:
        key = load_benchmark_key()
    except ValueError as exc:
        ap.error(str(exc))
    try:
        ok = run(rows, JOURNAL, args.cap_usd, other_spend + args.extra_cfp_spend_usd,
                 lambda body: post_decision(body, key))
    except FileExistsError:
        ap.error("journal already exists; reconcile recorded spend before considering any rerun")
    except (ValueError, InvalidOperation) as exc:
        ap.error(str(exc))
    if not ok:
        raise SystemExit("Run incomplete; see journal and reconcile outstanding spend. No retries performed.")
    print(f"Complete: {JOURNAL}")


if __name__ == "__main__":
    main()
