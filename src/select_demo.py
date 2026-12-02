"""Pick 5 pre-screened held-out requests for the live demo: 4 confident (different queues) + 1 that abstains.

Pre-screen: skip any text with an e-mail, URL, phone-like or long digit run, or a capitalised word pair that
could be a person's name. BANKING77 has no personal data by design; the screen is a second check.
The abstaining example is chosen where the Gemini fallback (logged in results/api/fallback_heldout.jsonl) was right.
"""
import json
import re

import pandas as pd

from config import DATA, RESULTS

PII = re.compile(r"[\w.+-]+@[\w-]+\.\w+|https?://|www\.|\d{4,}|\+?\d[\d\s().-]{7,}\d|\b[A-Z][a-z]+ [A-Z][a-z]+\b")


def main():
    held = pd.read_csv(DATA / "heldout.csv").set_index("row_id")
    g = pd.read_csv(RESULTS / "predictions_gemma.csv").set_index("row_id")
    g["text"] = held["text"]
    ok = g[~g["text"].str.contains(PII) & g["text"].str.len().between(35, 110)]
    confident = ok[(ok["pred_queue"] == ok["true_queue"]) & ~ok["abstain"]].sort_values("confidence", ascending=False)
    picks = []
    for q in ("card_faults", "transfers", "fraud_security", "identity_verification"):
        picks.append(int(confident[confident["true_queue"] == q].index[0]))
    fb = pd.DataFrame([json.loads(l) for l in (RESULTS / "api" / "fallback_heldout.jsonl").read_text().splitlines()])
    fb_ok = set(fb.loc[fb["pred_queue"] == fb["true_queue"], "row_id"])
    ab = ok[ok["abstain"] & ok.index.isin(fb_ok)].sort_values("confidence")
    picks.insert(2, int(ab.index[len(ab) // 2]))
    out = [{"row_id": i, "text": held.loc[i, "text"], "true_queue": held.loc[i, "queue"]} for i in picks]
    (RESULTS / "demo_requests.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
