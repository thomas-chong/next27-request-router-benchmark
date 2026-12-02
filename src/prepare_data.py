"""Download BANKING77 (pinned revision), map intents to 10 routing queues, split.

Splits: official train -> train + calibration (stratified by intent, 20%); official test -> held-out.
There is no date field in BANKING77, so there is no date-based split.
Also draws the stratified API subsample of the held-out set (same rows for every API model).
"""
import hashlib
import json

import pandas as pd
import pyarrow.parquet as pq
import requests
from sklearn.model_selection import train_test_split

from config import (API_SUBSAMPLE, CALIB_FRACTION, DATA, DATA_RAW, DATASET_URLS, INTENT_TO_QUEUE,
                    QUEUE_NAMES, RESULTS, SEED)


def download():
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    meta = {}
    for split, url in DATASET_URLS.items():
        p = DATA_RAW / f"banking77-{split}.parquet"
        if not p.exists():
            r = requests.get(url, timeout=60)
            r.raise_for_status()
            p.write_bytes(r.content)
        meta[split] = {"url": url, "bytes": p.stat().st_size,
                       "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
    return meta


def load(split):
    p = DATA_RAW / f"banking77-{split}.parquet"
    names = json.loads(pq.read_schema(p).metadata[b"huggingface"])["info"]["features"]["label"]["names"]
    df = pd.read_parquet(p)
    df["intent"] = df["label"].map(lambda i: names[i])
    df["queue"] = df["intent"].map(INTENT_TO_QUEUE)
    assert df["queue"].notna().all(), "unmapped intent"
    assert set(names) == set(INTENT_TO_QUEUE), "mapping must cover all 77 intents exactly"
    return df[["text", "intent", "queue"]]


def main():
    meta = download()
    tr, te = load("train"), load("test")
    tr_fit, calib = train_test_split(tr, test_size=CALIB_FRACTION, stratify=tr["intent"], random_state=SEED)
    te = te.reset_index(drop=True)
    te["row_id"] = te.index
    _, sub = train_test_split(te, test_size=API_SUBSAMPLE, stratify=te["intent"], random_state=SEED)
    te["in_api_subsample"] = te["row_id"].isin(sub["row_id"])
    DATA.mkdir(exist_ok=True)
    tr_fit.to_csv(DATA / "train.csv", index=False)
    calib.to_csv(DATA / "calib.csv", index=False)
    te.to_csv(DATA / "heldout.csv", index=False)
    info = {
        "source": meta,
        "rows": {"train_official": len(tr), "test_official": len(te), "train_fit": len(tr_fit),
                 "calibration": len(calib), "heldout": len(te), "api_subsample": int(te["in_api_subsample"].sum())},
        "queue_counts_heldout": te["queue"].value_counts().reindex(QUEUE_NAMES).to_dict(),
        "queue_counts_train_fit": tr_fit["queue"].value_counts().reindex(QUEUE_NAMES).to_dict(),
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "data_info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info["rows"]))


if __name__ == "__main__":
    main()
