"""Minimal Gemini API client (REST) with a spend log.

The key is read from the GEMINI_API_KEY environment variable and sent only in the
x-goog-api-key header. It is never printed, logged or written to disk.
Every billable call appends one line to results/spend.jsonl.
"""
import json
import os
import time
from pathlib import Path

import requests

from config import PRICES, PRICE_SOURCE, RESULTS, SPEND_CAP_USD

API = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
SPEND_LOG = RESULTS / "spend.jsonl"


def spent_so_far() -> float:
    if not SPEND_LOG.exists():
        return 0.0
    return sum(json.loads(l)["usd"] for l in SPEND_LOG.read_text().splitlines() if l.strip())


def _log(model, usage, purpose):
    p = PRICES[model]
    inp = usage.get("promptTokenCount", 0)
    out = usage.get("candidatesTokenCount", 0) + usage.get("thoughtsTokenCount", 0)
    usd = inp / 1e6 * p["input"] + out / 1e6 * p["output"]
    rec = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": model,
        "purpose": purpose,
        "input_tokens": inp,
        "output_tokens": out,
        "thought_tokens": usage.get("thoughtsTokenCount", 0),
        "usd_per_1m_input": p["input"],
        "usd_per_1m_output": p["output"],
        "usd": round(usd, 8),
        "price_source": PRICE_SOURCE,
    }
    SPEND_LOG.parent.mkdir(parents=True, exist_ok=True)
    with SPEND_LOG.open("a") as f:
        f.write(json.dumps(rec) + "\n")
    return rec


def generate_json(model, prompt, schema, purpose, thinking=None, max_retries=6):
    """Call generateContent with a JSON response schema. Returns (parsed, usage, latency_s)."""
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("GEMINI_API_KEY is not set")
    if spent_so_far() >= SPEND_CAP_USD:
        raise RuntimeError(f"spend cap USD {SPEND_CAP_USD} reached; stopping")
    gen = {"responseMimeType": "application/json", "responseSchema": schema, "temperature": 0}
    if thinking:
        gen["thinkingConfig"] = thinking
    body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}], "generationConfig": gen}
    delay = 5.0
    for attempt in range(max_retries):
        t0 = time.perf_counter()
        r = requests.post(API.format(model=model), json=body, timeout=120,
                          headers={"x-goog-api-key": key, "Content-Type": "application/json"})
        lat = time.perf_counter() - t0
        if r.status_code == 200:
            d = r.json()
            usage = d.get("usageMetadata", {})
            _log(model, usage, purpose)
            try:
                text = "".join(p.get("text", "") for p in d["candidates"][0]["content"]["parts"]
                               if not p.get("thought"))
                return json.loads(text), usage, lat
            except (KeyError, IndexError, json.JSONDecodeError):
                return None, usage, lat
        if r.status_code in (429, 500, 503, 504):
            time.sleep(delay)
            delay = min(delay * 2, 90)
            continue
        raise RuntimeError(f"{model} HTTP {r.status_code}: {r.text[:300]}")
    raise RuntimeError(f"{model}: retries exhausted (last HTTP {r.status_code})")
