"""Measure single-request latency of the local Gemma decision model on CPU.

Torch is limited to 2 threads to approximate a 2 vCPU Cloud Run instance (an approximation: gx10 CPU cores are
not Cloud Run vCPUs). Each request is one text, embedded and classified end to end, no batching.
"""
import json
import time

import numpy as np
import pandas as pd

from config import CLOUD_RUN_VCPU, DATA, RESULTS
from decision_model import DecisionModel

N = 300


def main():
    m = DecisionModel.load(threads=CLOUD_RUN_VCPU)
    te = pd.read_csv(DATA / "heldout.csv")
    te = te[te["in_api_subsample"]].head(N)
    for t in te["text"].head(5):
        m.decide(t)  # warm-up
    rows = []
    for r in te.itertuples():
        t0 = time.perf_counter()
        m.decide(r.text)
        rows.append({"row_id": int(r.row_id), "latency_s": time.perf_counter() - t0})
    lat = np.array([x["latency_s"] for x in rows])
    out = {"n": len(lat), "torch_threads": CLOUD_RUN_VCPU, "p50_s": float(np.percentile(lat, 50)),
           "p95_s": float(np.percentile(lat, 95)), "mean_s": float(lat.mean()),
           "machine": "gx10 (NVIDIA GB10) CPU only, CUDA_VISIBLE_DEVICES=''"}
    pd.DataFrame(rows).to_csv(RESULTS / "latency_gemma_local.csv", index=False)
    (RESULTS / "latency_gemma_local.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out))


if __name__ == "__main__":
    main()
