"""Live demo (< 6 min): route 5 pre-screened customer requests, fall back to Gemini on abstain,
then print the comparison table and key numbers from results/ (precomputed by the full run).

Every Gemini call here is real and logged to results/spend.jsonl.
"""
import argparse
import json
import os
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""

from api_eval import classify  # noqa: E402
from config import FALLBACK_MODEL, RESULTS  # noqa: E402
from decision_model import DecisionModel  # noqa: E402


def pause(args, msg=""):
    if args.pause:
        input(f"\n[{msg} press Enter]")
    else:
        time.sleep(args.delay)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pause", action="store_true", help="wait for Enter between beats (presenter mode)")
    ap.add_argument("--delay", type=float, default=1.0)
    args = ap.parse_args()

    print("=" * 78)
    print("One decision, typed: which team owns this customer request?")
    print('Contract: {"queue": <one of 10 teams>, "confidence": 0..1, "abstain": bool}')
    print("Decision model: EmbeddingGemma-300m + trained head, on CPU. Fallback: " + FALLBACK_MODEL)
    print("=" * 78)
    model = DecisionModel.load(threads=2)
    print(f"Abstain threshold (set on the calibration split): confidence < {model.threshold}")
    model.decide("warm up")
    reqs = json.loads((RESULTS / "demo_requests.json").read_text())
    log = []
    for i, r in enumerate(reqs, 1):
        pause(args, f"request {i}")
        print(f"\n[{i}/5] Customer: \"{r['text']}\"")
        t0 = time.perf_counter()
        d = model.decide(r["text"])
        ms = (time.perf_counter() - t0) * 1000
        print(f"  Gemma decision ({ms:.0f} ms, CPU): {json.dumps(d)}")
        rec = {"row_id": r["row_id"], "true_queue": r["true_queue"], "gemma": d, "gemma_ms": round(ms, 1)}
        if d["abstain"]:
            print(f"  -> not sure (confidence {d['confidence']:.2f} < {model.threshold}); asking {FALLBACK_MODEL} ...")
            g = classify(FALLBACK_MODEL, r["text"], purpose="live_demo")
            print(f"  Gemini decision ({g['latency_s']*1000:.0f} ms, API): queue={g['pred_queue']} "
                  f"confidence={g['confidence']}")
            rec["gemini"] = g
            final = g["pred_queue"]
        else:
            final = d["queue"]
        print(f"  Routed to: {final}   (dataset label: {r['true_queue']})")
        rec["final"] = final
        log.append(rec)

    pause(args, "comparison table")
    print("\n" + "=" * 78)
    print("Measured on held-out requests (precomputed: results/metrics.json, numbers.md)")
    print("=" * 78)
    print((RESULTS / "comparison.md").read_text())
    m = json.loads((RESULTS / "metrics.json").read_text())
    cs = m["systems"]["cascade"]["full"]
    print(f"Full held-out (n={cs['n']}): Gemma answers {cs['coverage_by_gemma']:.1%} itself, "
          f"accuracy on those {cs['accuracy_gemma_kept']:.3f}; with Gemini fallback overall {cs['accuracy']:.3f}.")
    print(f"Calibration error (ECE): {m['calibration']['ece_calibrated']:.3f} calibrated vs "
          f"{m['calibration']['ece_uncalibrated']:.3f} uncalibrated.")
    print("Gemma cost is an ESTIMATE (Cloud Run CPU list price x measured CPU latency); API costs are measured tokens.")
    (RESULTS / "recording").mkdir(exist_ok=True)
    (RESULTS / "recording" / "live_demo_log.json").write_text(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
