"""Run a hosted model on the held-out API subsample. Resumable: cached per row in results/api/<run>.jsonl.

Runs: flash_lite_zero, flash_lite_few, flash_zero, gemma_hosted_zero.
Every call is logged with token usage and USD in results/spend.jsonl (see gemini_client.py).
"""
import argparse
import json
import threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from config import DATA, FLASH, FLASH_LITE, GEMMA_HOSTED, QUEUE_NAMES, QUEUES, RESULTS, SEED
from gemini_client import generate_json

RUNS = {
    "flash_lite_zero": (FLASH_LITE, False),
    "flash_lite_few": (FLASH_LITE, True),
    "flash_zero": (FLASH, False),
    "gemma_hosted_zero": (GEMMA_HOSTED, False),
}
THINKING = {FLASH_LITE: {"thinkingLevel": "minimal"}, FLASH: {"thinkingLevel": "low"}, GEMMA_HOSTED: None}

SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "queue": {"type": "STRING", "enum": QUEUE_NAMES},
        "confidence": {"type": "NUMBER", "description": "probability from 0 to 1 that the queue is correct"},
    },
    "required": ["queue", "confidence"],
}


def few_shot_block():
    tr = pd.read_csv(DATA / "train.csv")
    ex = tr.groupby("queue").sample(5, random_state=SEED).sort_values("queue")
    lines = [f'Request: "{r.text}"\nAnswer: {{"queue": "{r.queue}"}}' for r in ex.itertuples()]
    return "Examples:\n" + "\n\n".join(lines) + "\n\n"


def build_prompt(text, few=""):
    queues = "\n".join(f"- {q}: {QUEUES[q][0]}" for q in QUEUE_NAMES)
    return (
        "You route customer requests at a digital bank to the team that owns them.\n"
        f"Teams:\n{queues}\n\n{few}"
        "Pick exactly one team for the request below and give your confidence (0 to 1) that it is correct.\n"
        f'Request: "{text}"\n'
        'Reply as JSON: {"queue": <team>, "confidence": <number>}.'
    )


def classify(model, text, few="", purpose="eval"):
    out, usage, lat = generate_json(model, build_prompt(text, few), SCHEMA, purpose, thinking=THINKING[model])
    q = out.get("queue") if isinstance(out, dict) else None
    conf = out.get("confidence") if isinstance(out, dict) else None
    return {"pred_queue": q if q in QUEUE_NAMES else None, "confidence": conf, "latency_s": round(lat, 4),
            "input_tokens": usage.get("promptTokenCount", 0),
            "output_tokens": usage.get("candidatesTokenCount", 0) + usage.get("thoughtsTokenCount", 0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", choices=list(RUNS))
    ap.add_argument("--limit", type=int, default=None, help="only the first N rows of the subsample")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--rows", default="api", choices=["api", "all"])
    ap.add_argument("--ids", default=None, help="CSV with a row_id column: only these held-out rows")
    ap.add_argument("--out", default=None, help="output jsonl (default results/api/<run>.jsonl)")
    args = ap.parse_args()
    model, use_few = RUNS[args.run]
    few = few_shot_block() if use_few else ""

    te = pd.read_csv(DATA / "heldout.csv")
    if args.rows == "api":
        te = te[te["in_api_subsample"]]
    if args.ids:
        te = pd.read_csv(DATA / "heldout.csv")
        te = te[te["row_id"].isin(pd.read_csv(args.ids)["row_id"])]
    if args.limit:
        te = te.head(args.limit)
    path = Path(args.out) if args.out else RESULTS / "api" / f"{args.run}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["row_id"] for l in path.read_text().splitlines()} if path.exists() else set()
    todo = te[~te["row_id"].isin(done)]
    lock = threading.Lock()

    def work(r):
        rec = {"row_id": int(r.row_id), "true_queue": r.queue, "model": model, "run": args.run,
               **classify(model, r.text, few, purpose=args.run)}
        with lock, path.open("a") as f:
            f.write(json.dumps(rec) + "\n")

    with ThreadPoolExecutor(args.workers) as ex:
        list(ex.map(work, todo.itertuples()))
    print(f"{args.run}: {len(done)} cached, {len(todo)} new -> {path}")


if __name__ == "__main__":
    main()
