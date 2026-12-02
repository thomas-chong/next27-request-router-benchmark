"""Tuned Gemini 3.5 Flash-Lite baseline: Vertex AI supervised fine-tuning on the train split, eval on the API subsample.

Steps (each is resumable; state lives in results/tuning/):
  prepare   build train/validation JSONL (train split -> train, calibration split -> validation), check that no
            held-out text is in either file, count tokens (Gemini API countTokens, free), write cost_estimate.json
            and stop if spend so far + estimate > the gate.
  launch    create the GCS bucket, upload the JSONL, create ONE tuning job, poll its state (bounded), log the
            tuning cost to results/spend.jsonl (kind "tuning", marked as an estimate).
  eval      call the tuned endpoint on the same 1,000-row held-out subsample; cached per row in
            results/api/flash_lite_tuned.jsonl; every call is logged in results/spend.jsonl.
  undeploy  undeploy the tuned model from its endpoint (only what this script created).

Auth: gcloud user credentials via `gcloud auth print-access-token` (kept in memory, never printed or written) and
GEMINI_API_KEY for countTokens (header only).
"""
import argparse
import json
import os
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

from config import (DATA, FLASH_LITE_TUNED, PRICES, QUEUE_NAMES, RESULTS, SEED, TUNING_BASE_MODEL, TUNING_EPOCHS,
                    TUNING_LOCATION, TUNING_PROJECT, TUNING_USD_PER_1M_TRAIN_TOKENS, VERTEX_PRICE_SOURCE)
from gemini_client import SPEND_LOG, spent_so_far

OUT = RESULTS / "tuning"
STATE = OUT / "job.json"
GATE_USD = 20.0                 # stop before launch if spend so far + estimate exceeds this
OTHER_SPEND_USD = 0.0587        # T2 spend, logged outside this demo's spend.jsonl
VAL_MAX = 5000                  # doc limit: 5000 or 30% of training examples
POLL_S, POLL_MAX_S = 120, 4 * 3600
COUNT_URL = "https://generativelanguage.googleapis.com/v1beta/models/{m}:countTokens"
SCHEMA = {"type": "OBJECT", "properties": {"queue": {"type": "STRING", "enum": QUEUE_NAMES}}, "required": ["queue"]}


def prompt(text):
    # Short instruction: the tuned model learns the queue definitions from 8,000 labelled examples.
    return ("Route this customer request at a digital bank to the team that owns it. "
            f"Teams: {', '.join(QUEUE_NAMES)}.\n"
            f'Request: "{text}"\n'
            'Reply as JSON: {"queue": <team>}.')


def example(text, queue):
    return {"contents": [{"role": "user", "parts": [{"text": prompt(text)}]},
                         {"role": "model", "parts": [{"text": json.dumps({"queue": queue})}]}]}


def norm(s):
    return s.str.strip().str.lower()


def token():
    return subprocess.run(["gcloud", "auth", "print-access-token"], check=True, capture_output=True,
                          text=True).stdout.strip()


def vertex(project):
    return f"https://aiplatform.{TUNING_LOCATION}.rep.googleapis.com/v1/projects/{project}/locations/{TUNING_LOCATION}"


def count_tokens(rows):
    key = os.environ["GEMINI_API_KEY"]
    total = 0
    for i in range(0, len(rows), 100):
        contents = [c for r in rows[i:i + 100] for c in r["contents"]]
        r = requests.post(COUNT_URL.format(m=TUNING_BASE_MODEL), json={"contents": contents}, timeout=60,
                          headers={"x-goog-api-key": key, "Content-Type": "application/json"})
        r.raise_for_status()
        total += r.json()["totalTokens"]
    return total


def prepare(args):
    OUT.mkdir(parents=True, exist_ok=True)
    tr, ca, he = (pd.read_csv(DATA / f) for f in ("train.csv", "calib.csv", "heldout.csv"))
    held = set(norm(he["text"]))
    tr_dup, ca_dup = norm(tr["text"]).isin(held), norm(ca["text"]).isin(held)
    tr, ca = tr[~tr_dup], ca[~ca_dup]
    if len(ca) > VAL_MAX:
        ca = ca.groupby("queue", group_keys=False).sample(frac=VAL_MAX / len(ca), random_state=SEED)
    train = [example(r.text, r.queue) for r in tr.itertuples()]
    val = [example(r.text, r.queue) for r in ca.itertuples()]
    for name, rows in (("train.jsonl", train), ("validation.jsonl", val)):
        (OUT / name).write_text("".join(json.dumps(r) + "\n" for r in rows))
    # Leakage check on the files actually written: no held-out request text may appear in either.
    written = {json.loads(l)["contents"][0]["parts"][0]["text"] for n in ("train.jsonl", "validation.jsonl")
               for l in (OUT / n).read_text().splitlines()}
    leaked = sum(prompt(t) in written for t in he["text"])
    assert leaked == 0, f"{leaked} held-out requests found in the tuning files"
    labels_ok = {json.loads(r["contents"][1]["parts"][0]["text"])["queue"] for r in train + val} <= set(QUEUE_NAMES)
    assert labels_ok

    train_tokens = count_tokens(train)
    tune_usd = train_tokens * TUNING_EPOCHS / 1e6 * TUNING_USD_PER_1M_TRAIN_TOKENS
    # Inference estimate for the 1,000-row eval: mean prompt tokens per training example x tuned-endpoint price.
    per_row_in = train_tokens / len(train)
    infer_usd = 1000 * (per_row_in * PRICES[FLASH_LITE_TUNED]["input"] + 12 * PRICES[FLASH_LITE_TUNED]["output"]) / 1e6
    so_far = spent_so_far() + OTHER_SPEND_USD
    est = {
        "base_model": TUNING_BASE_MODEL, "location": TUNING_LOCATION, "epochs": TUNING_EPOCHS,
        "train_examples": len(train), "validation_examples": len(val),
        "train_tokens_per_epoch": train_tokens, "billable_training_tokens": train_tokens * TUNING_EPOCHS,
        "token_count_method": "Gemini API countTokens on the exact JSONL contents (user + model turns), 100 per call",
        "usd_per_1m_training_tokens": TUNING_USD_PER_1M_TRAIN_TOKENS, "tuning_usd": round(tune_usd, 4),
        "inference_usd_per_1m": PRICES[FLASH_LITE_TUNED], "inference_1000_rows_usd": round(infer_usd, 4),
        "inference_assumption": "mean tokens of a training example as input (upper bound: includes the answer) "
                                "+ 12 output tokens, tuned endpoint price = 1.5 x base non-global",
        "total_estimate_usd": round(tune_usd + infer_usd, 4),
        "spend_so_far_usd": round(so_far, 4), "spend_so_far_note": "results/spend.jsonl (T1) + T2 0.0587",
        "gate_usd": GATE_USD, "within_gate": so_far + tune_usd + infer_usd <= GATE_USD,
        "leakage_check": {"heldout_texts": len(he), "train_dups_of_heldout_removed": int(tr_dup.sum()),
                          "calib_dups_of_heldout_removed": int(ca_dup.sum()),
                          "heldout_prompts_found_in_tuning_files": leaked},
        "price_source": VERTEX_PRICE_SOURCE,
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (OUT / "cost_estimate.json").write_text(json.dumps(est, indent=2))
    print(json.dumps({k: est[k] for k in ("train_examples", "validation_examples", "train_tokens_per_epoch",
                                          "epochs", "tuning_usd", "inference_1000_rows_usd", "spend_so_far_usd",
                                          "within_gate")}))
    return est


def launch(args):
    est = json.loads((OUT / "cost_estimate.json").read_text())
    if not est["within_gate"]:
        raise SystemExit(f"cost gate: spend so far + estimate > USD {GATE_USD}; not launching")
    project = args.project
    bucket = f"gs://{project}-t1-tuning"
    state = json.loads(STATE.read_text()) if STATE.exists() else {}
    if "name" not in state:
        if subprocess.run(["gcloud", "storage", "buckets", "describe", bucket, "--project", project],
                          capture_output=True).returncode != 0:
            subprocess.run(["gcloud", "storage", "buckets", "create", bucket, "--project", project,
                            "--location", "US", "--uniform-bucket-level-access"], check=True)
        for f in ("train.jsonl", "validation.jsonl"):
            subprocess.run(["gcloud", "storage", "cp", str(OUT / f), f"{bucket}/t1/{f}", "--project", project],
                           check=True)
        body = {"baseModel": TUNING_BASE_MODEL,
                "supervisedTuningSpec": {"trainingDatasetUri": f"{bucket}/t1/train.jsonl",
                                         "validationDatasetUri": f"{bucket}/t1/validation.jsonl",
                                         "hyperParameters": {"epochCount": TUNING_EPOCHS}},
                "tunedModelDisplayName": "t1-banking77-queue-flash-lite"}
        r = requests.post(f"{vertex(project)}/tuningJobs", json=body, timeout=60,
                          headers={"Authorization": f"Bearer {token()}"})
        if r.status_code != 200:
            raise SystemExit(f"tuningJobs.create HTTP {r.status_code}: {r.text[:500]}")
        state = {"name": r.json()["name"], "project": project, "bucket": bucket, "request": body,
                 "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        STATE.write_text(json.dumps(state, indent=2))
        print("created", state["name"])
    t0 = time.time()
    while True:
        r = requests.get(f"https://aiplatform.{TUNING_LOCATION}.rep.googleapis.com/v1/{state['name']}", timeout=60,
                         headers={"Authorization": f"Bearer {token()}"})
        r.raise_for_status()
        job = r.json()
        print(time.strftime("%H:%M:%S"), job["state"], flush=True)
        if job["state"] not in ("JOB_STATE_PENDING", "JOB_STATE_RUNNING", "JOB_STATE_QUEUED"):
            break
        if time.time() - t0 > POLL_MAX_S:
            raise SystemExit("polling limit (4 h) reached; job still running; re-run `make tune` to resume polling")
        time.sleep(POLL_S)
    state["job"] = job
    STATE.write_text(json.dumps(state, indent=2))
    if job["state"] != "JOB_STATE_SUCCEEDED":
        raise SystemExit(f"tuning job ended in {job['state']}: {json.dumps(job.get('error', {}))[:500]}")
    stats = job.get("tuningDataStats", {}).get("supervisedTuningDataStats", {})
    billable = int(stats.get("totalBillableTokenCount", 0)) or est["billable_training_tokens"]
    usd = billable / 1e6 * TUNING_USD_PER_1M_TRAIN_TOKENS
    if not any(json.loads(l).get("kind") == "tuning" for l in SPEND_LOG.read_text().splitlines() if l.strip()):
        rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "model": TUNING_BASE_MODEL,
               "purpose": "flash_lite_tuned_training", "kind": "tuning", "training_tokens": billable,
               "training_tokens_source": "tuningDataStats.totalBillableTokenCount" if stats.get(
                   "totalBillableTokenCount") else "countTokens x epochs (estimate)",
               "epochs": TUNING_EPOCHS, "usd_per_1m_training_tokens": TUNING_USD_PER_1M_TRAIN_TOKENS,
               "usd": round(usd, 6), "usd_is_estimate": True,
               "usd_note": "list price x billable tokens; not reconciled with Cloud Billing",
               "price_source": VERTEX_PRICE_SOURCE}
        with SPEND_LOG.open("a") as f:
            f.write(json.dumps(rec) + "\n")
    print(json.dumps({"endpoint": job["tunedModel"]["endpoint"], "billable_tokens": billable, "usd_est": usd}))


def _log_call(usage):
    p = PRICES[FLASH_LITE_TUNED]
    inp = usage.get("promptTokenCount", 0)
    out = usage.get("candidatesTokenCount", 0) + usage.get("thoughtsTokenCount", 0)
    rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "model": FLASH_LITE_TUNED,
           "purpose": "flash_lite_tuned", "input_tokens": inp, "output_tokens": out,
           "thought_tokens": usage.get("thoughtsTokenCount", 0), "usd_per_1m_input": p["input"],
           "usd_per_1m_output": p["output"], "usd": round(inp / 1e6 * p["input"] + out / 1e6 * p["output"], 8),
           "price_source": VERTEX_PRICE_SOURCE}
    with SPEND_LOG.open("a") as f:
        f.write(json.dumps(rec) + "\n")


def evaluate(args):
    state = json.loads(STATE.read_text())
    url = f"https://aiplatform.{TUNING_LOCATION}.rep.googleapis.com/v1/{state['job']['tunedModel']['endpoint']}:generateContent"
    te = pd.read_csv(DATA / "heldout.csv")
    te = te[te["in_api_subsample"]]
    path = RESULTS / "api" / "flash_lite_tuned.jsonl"
    done = {json.loads(l)["row_id"] for l in path.read_text().splitlines()} if path.exists() else set()
    todo = te[~te["row_id"].isin(done)]
    if args.limit:
        todo = todo.head(args.limit)
    lock = threading.Lock()
    tok = {"v": token(), "t": time.time()}

    def bearer():
        with lock:
            if time.time() - tok["t"] > 1800:
                tok.update(v=token(), t=time.time())
            return tok["v"]

    def work(r):
        body = {"contents": [{"role": "user", "parts": [{"text": prompt(r.text)}]}],
                "generationConfig": {"responseMimeType": "application/json", "responseSchema": SCHEMA,
                                     "temperature": 0, "thinkingConfig": {"thinkingLevel": "MINIMAL"}}}
        delay = 5.0
        for _ in range(6):
            t0 = time.perf_counter()
            resp = requests.post(url, json=body, timeout=120, headers={"Authorization": f"Bearer {bearer()}"})
            lat = time.perf_counter() - t0
            if resp.status_code == 200:
                break
            if resp.status_code in (429, 500, 503, 504):
                time.sleep(delay)
                delay = min(delay * 2, 90)
                continue
            raise RuntimeError(f"tuned endpoint HTTP {resp.status_code}: {resp.text[:300]}")
        else:
            raise RuntimeError("tuned endpoint: retries exhausted")
        d = resp.json()
        usage = d.get("usageMetadata", {})
        with lock:
            _log_call(usage)
        try:
            text = "".join(p.get("text", "") for p in d["candidates"][0]["content"]["parts"] if not p.get("thought"))
            q = json.loads(text).get("queue")
        except (KeyError, IndexError, json.JSONDecodeError, AttributeError):
            q = None
        rec = {"row_id": int(r.row_id), "true_queue": r.queue, "model": FLASH_LITE_TUNED, "run": "flash_lite_tuned",
               "pred_queue": q if q in QUEUE_NAMES else None, "confidence": None, "latency_s": round(lat, 4),
               "input_tokens": usage.get("promptTokenCount", 0),
               "output_tokens": usage.get("candidatesTokenCount", 0) + usage.get("thoughtsTokenCount", 0)}
        with lock, path.open("a") as f:
            f.write(json.dumps(rec) + "\n")

    with ThreadPoolExecutor(args.workers) as ex:
        list(ex.map(work, todo.itertuples()))
    print(f"flash_lite_tuned: {len(done)} cached, {len(todo)} new -> {path}")


def undeploy(args):
    state = json.loads(STATE.read_text())
    ep = state["job"]["tunedModel"]["endpoint"]
    base = f"https://aiplatform.{TUNING_LOCATION}.rep.googleapis.com/v1/{ep}"
    h = {"Authorization": f"Bearer {token()}"}
    r = requests.get(base, headers=h, timeout=60)
    r.raise_for_status()
    for dm in r.json().get("deployedModels", []):
        u = requests.post(f"{base}:undeployModel", json={"deployedModelId": dm["id"]}, headers=h, timeout=60)
        print("undeployModel", dm["id"], u.status_code)
    state["undeployed"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    STATE.write_text(json.dumps(state, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["prepare", "launch", "eval", "undeploy"])
    ap.add_argument("--project", default=TUNING_PROJECT)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    {"prepare": prepare, "launch": launch, "eval": evaluate, "undeploy": undeploy}[args.step](args)


if __name__ == "__main__":
    main()
