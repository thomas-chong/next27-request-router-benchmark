"""Embed splits with EmbeddingGemma (CPU), train the head, calibrate, pick the abstain threshold.

All choices (C, temperature, threshold) use train / calibration only; the held-out set is touched once,
for prediction. Writes results/predictions_gemma.csv and models/decision_model.pkl.
--spike: small run (1,500 train / 500 calib / 500 held-out) into results/spike/.
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

from config import DATA, MODELS, QUEUE_NAMES, RESULTS, SEED, TARGET_ACCURACY
from decision_model import DecisionModel, embed, load_encoder, softmax_t


def cached_embeddings(encoder, df, name, tag):
    p = DATA / f"emb_{name}{tag}.npy"
    if p.exists():
        e = np.load(p)
        if len(e) == len(df):
            return e, 0.0
    t0 = time.perf_counter()
    e = embed(encoder, df["text"].tolist())
    dt = time.perf_counter() - t0
    np.save(p, e)
    return e, dt


def fit_temperature(logits, y):
    def nll(t):
        p = softmax_t(logits, t)
        return -np.log(p[np.arange(len(y)), y] + 1e-12).mean()
    return float(minimize_scalar(nll, bounds=(0.05, 20), method="bounded").x)


def pick_threshold(conf, correct, target):
    """Lowest threshold whose retained calibration accuracy >= target (max coverage at that accuracy)."""
    for t in np.round(np.arange(0.0, 1.0001, 0.01), 2):
        keep = conf >= t
        if keep.sum() and correct[keep].mean() >= target:
            return float(t)
    return 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spike", action="store_true")
    args = ap.parse_args()
    tag = "_spike" if args.spike else ""
    out = RESULTS / "spike" if args.spike else RESULTS
    out.mkdir(parents=True, exist_ok=True)

    tr, ca, te = (pd.read_csv(DATA / f) for f in ("train.csv", "calib.csv", "heldout.csv"))
    if args.spike:
        tr = tr.sample(1500, random_state=SEED)
        ca = ca.sample(500, random_state=SEED)
        te = te.sample(500, random_state=SEED)

    enc = load_encoder()
    timings = {}
    Xtr, timings["train"] = cached_embeddings(enc, tr, "train", tag)
    Xca, timings["calib"] = cached_embeddings(enc, ca, "calib", tag)
    Xte, timings["heldout"] = cached_embeddings(enc, te, "heldout", tag)
    idx = {q: i for i, q in enumerate(QUEUE_NAMES)}
    ytr, yca, yte = (d["queue"].map(idx).values for d in (tr, ca, te))

    cv = {}
    for c in (1, 4, 16, 64):
        lr = LogisticRegression(C=c, max_iter=3000)
        cv[c] = float(cross_val_score(lr, Xtr, ytr, cv=3, scoring="accuracy").mean())
    best_c = max(cv, key=cv.get)
    head = LogisticRegression(C=best_c, max_iter=3000).fit(Xtr, ytr)

    T = fit_temperature(head.decision_function(Xca), yca)
    pca = softmax_t(head.decision_function(Xca), T)
    thr = pick_threshold(pca.max(1), pca.argmax(1) == yca, TARGET_ACCURACY)
    model = DecisionModel(head, T, thr)
    if not args.spike:
        model.save()

    pte = model.probs_from_emb(Xte)
    pte_raw = softmax_t(head.decision_function(Xte), 1.0)
    pred = pd.DataFrame({
        "row_id": te["row_id"].values, "intent": te["intent"].values, "true_queue": te["queue"].values,
        "pred_queue": [QUEUE_NAMES[k] for k in pte.argmax(1)],
        "confidence": pte.max(1).round(6), "confidence_uncalibrated": pte_raw.max(1).round(6),
        "abstain": pte.max(1) < thr,
    })
    for i, q in enumerate(QUEUE_NAMES):
        pred[f"p_{q}"] = pte[:, i].round(6)
    pred.to_csv(out / "predictions_gemma.csv", index=False)
    pred.loc[pred["abstain"], ["row_id"]].to_csv(out / "abstained_ids.csv", index=False)
    info = {"cv_accuracy_by_C": cv, "C": best_c, "temperature": T, "threshold": thr,
            "target_calib_accuracy": TARGET_ACCURACY,
            "calib_accuracy_all": float((pca.argmax(1) == yca).mean()),
            "calib_coverage_at_threshold": float((pca.max(1) >= thr).mean()),
            "embedding_seconds": timings, "rows": {"train": len(tr), "calib": len(ca), "heldout": len(te)}}
    (out / "train_info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
