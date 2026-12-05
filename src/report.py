"""Compute every reported metric from raw outputs; write metrics.json, comparison.md, curve, numbers.md.

Inputs: results/predictions_gemma.csv, results/api/*.jsonl, results/latency_gemma_local.json,
results/train_info.json, results/spend.jsonl, results/data_info.json,
optional results/cloudrun-cpu-2026-12-01/{summary,cost-estimate}.json.
"""
import argparse
import json
import math
from decimal import Decimal, InvalidOperation
from typing import Any

import decision_eval as decision

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from config import (CLOUD_RUN_GIB, CLOUD_RUN_PRICE, CLOUD_RUN_SOURCE, CLOUD_RUN_VCPU, FLASH, FLASH_PRICE_2027,
                    PRICE_SOURCE, PRICES, QUEUE_NAMES, RESULTS)

API_RUNS = {
    "flash_lite_zero": "Gemini 3.5 Flash-Lite, zero-shot",
    "flash_lite_few": "Gemini 3.5 Flash-Lite, few-shot (50 examples)",
    "flash_zero": "Gemini 3.8 Flash, zero-shot",
    "gemma_hosted_zero": "Gemma 4 26B A4B (hosted, Gemini API), zero-shot",
}
# Tuned baseline: reported only once its eval cache exists (src/tune_flash_lite.py).
if (RESULTS / "api" / "flash_lite_tuned.jsonl").exists():
    API_RUNS["flash_lite_tuned"] = "Gemini 3.5 Flash-Lite, supervised fine-tuned on the train split (Gemini Enterprise Agent Platform)"


def ece(conf, correct, bins=10):
    b = np.clip((conf * bins).astype(int), 0, bins - 1)
    return float(sum(abs(correct[b == i].mean() - conf[b == i].mean()) * (b == i).mean()
                     for i in range(bins) if (b == i).any()))


def macro_f1(y, p):
    return float(f1_score(y, p.fillna("none"), labels=QUEUE_NAMES, average="macro", zero_division=0))


def validate_cohort(source, df, expected):
    if (not df.index.is_unique or not pd.api.types.is_integer_dtype(df.index.dtype)
            or set(df.index) != set(expected.index)):
        raise ValueError(f"{source}: missing, unexpected, or duplicate cohort IDs")
    df = df.loc[expected.index]
    if not df["true_queue"].equals(expected):
        raise ValueError(f"{source}: labels do not match held-out")
    return df


def load_api(run, expected):
    rows = [json.loads(l) for l in (RESULTS / "api" / f"{run}.jsonl").read_text().splitlines()]
    if any(type(row.get("row_id")) is not int for row in rows):
        raise ValueError(f"{run}: invalid cohort IDs")
    df = pd.DataFrame(rows).set_index("row_id") if rows else pd.DataFrame()
    return validate_cohort(run, df, expected)


def call_cost(df, model):
    p = PRICES[model]
    return df["input_tokens"] / 1e6 * p["input"] + df["output_tokens"] / 1e6 * p["output"]


def managed_metrics(held, journal=None):
    journal = decision.JOURNAL if journal is None else journal
    rows = decision.workload()
    preflight = decision.estimate(rows)
    summary = {"status": "Not measured; paid run pending", "attempted": 0, "errors": 0,
               "known_priced_input_usd": "0", "outstanding_reserve_usd": "0",
               "requires_reconciliation": False, "preflight": preflight}
    if not journal.exists():
        return summary
    ids = [i for i, _ in rows]
    results = []
    known = reserve = Decimal(0)
    valid = True
    terminal = False
    complete = False
    cap = None
    row_id = None
    with journal.open("rb") as f:
        for line in f:
            # The writer flushes and fsyncs newline-terminated events before continuing.
            # Never use an unterminated tail to clear its preceding reservation.
            if not line.endswith(b"\n") or terminal:
                valid = False
                break
            try:
                event = json.loads(line)
                kind = event["event"]
                if cap is None:
                    cap = Decimal(event["cap_usd"])
                    if (kind != "start" or event["model"] != decision.MODEL
                            or event["protocol_sha256"] != preflight["protocol_sha256"]
                            or type(event["requests"]) is not int or event["requests"] != len(ids)
                            or not cap.is_finite() or not decision.MAX_REQUEST_USD < cap <= decision.RUN_CAP):
                        raise ValueError("invalid start")
                elif kind == "reserve":
                    row_id = event["row_id"]
                    if (reserve or len(results) >= len(ids) or type(row_id) is not int or row_id != ids[len(results)]
                            or Decimal(event["usd"]) != decision.MAX_REQUEST_USD or known + decision.MAX_REQUEST_USD > cap):
                        raise ValueError("invalid reservation")
                    reserve = decision.MAX_REQUEST_USD
                    summary["attempted"] += 1
                elif kind in ("result", "error") and reserve and type(event["row_id"]) is int and event["row_id"] == row_id:
                    if kind == "error":
                        summary["errors"] += 1
                        terminal = True
                        if event.get("reason") != "invalid_choice" and "input_tokens" not in event:
                            continue  # No known usage; retain the outstanding reservation.
                        if event.get("reason") != "invalid_choice":
                            raise ValueError("unexpected usage on error")
                    n, latency = event["input_tokens"], event["latency_s"]
                    if (type(n) is not int or not 0 < n <= decision.MAX_INPUT
                            or type(latency) not in (int, float) or not math.isfinite(latency) or latency < 0):
                        raise ValueError("invalid usage or latency")
                    known += n * decision.RATE
                    reserve = Decimal(0)
                    if kind == "result":
                        conf = event["confidence"]
                        if event["pred_queue"] not in QUEUE_NAMES or type(conf) not in (int, float) or not 0 <= conf <= 1:
                            raise ValueError("invalid prediction")
                        results.append(event)
                elif kind in ("stop", "complete") and not reserve and type(event["completed"]) is int:
                    terminal = True
                    if kind == "complete":
                        if event["completed"] != len(ids) or len(results) != len(ids) or Decimal(event["priced_input_usd"]) != known:
                            raise ValueError("invalid completion")
                        complete = True
                    elif (event["reason"] != "budget" or event["completed"] != len(results) or len(results) >= len(ids)
                          or known + decision.MAX_REQUEST_USD <= cap):
                        raise ValueError("invalid stop")
                else:
                    raise ValueError("invalid journal event order")
            except (ValueError, InvalidOperation, KeyError, TypeError, OverflowError):
                valid = False
                break
    summary.update(status="Incomplete or mismatched run; not compared", known_priced_input_usd=str(known),
                   outstanding_reserve_usd=str(reserve), requires_reconciliation=not (valid and complete))
    if not (valid and complete):
        return summary
    d = pd.DataFrame(results).set_index("row_id")
    true = held.loc[ids, "queue"]
    correct = d["pred_queue"] == true
    return {**summary, "status": "Measured", "n": len(d), "accuracy": float(correct.mean()),
            "macro_f1": macro_f1(true, d["pred_queue"]), "ece": ece(d["confidence"].values, correct.values),
            "latency_p50_s": float(d["latency_s"].median()), "latency_p95_s": float(d["latency_s"].quantile(.95)),
            "input_tokens": int(d["input_tokens"].sum()), "cost_per_1k_usd": float(known * 1000 / len(d))}


def main(numbers_only=False):
    g = pd.read_csv(RESULTS / "predictions_gemma.csv").set_index("row_id")
    held = pd.read_csv(RESULTS.parent / "data" / "heldout.csv").set_index("row_id")
    if not held.index.is_unique or not pd.api.types.is_integer_dtype(held.index.dtype) or not held["queue"].isin(QUEUE_NAMES).all():
        raise ValueError("invalid held-out IDs or labels")
    sub_ids = held.index[held["in_api_subsample"]]
    managed = managed_metrics(held)
    g = validate_cohort("predictions_gemma.csv", g, held["queue"])
    tinfo = json.loads((RESULTS / "train_info.json").read_text())
    lat = json.loads((RESULTS / "latency_gemma_local.json").read_text())
    thr = tinfo["threshold"]
    g["correct"] = g["pred_queue"] == g["true_queue"]

    # Cloud Run cost ESTIMATE per decision: request-based billing, concurrency 1, billed time = local p50.
    per_dec = lat["p50_s"] * (CLOUD_RUN_VCPU * CLOUD_RUN_PRICE["vcpu_second"] + CLOUD_RUN_GIB *
                              CLOUD_RUN_PRICE["gib_second"]) + CLOUD_RUN_PRICE["per_million_requests"] / 1e6
    gemma_cost_1k = per_dec * 1000

    api = {r: load_api(r, held.loc[sub_ids, "queue"]) for r in API_RUNS}
    # Dedicated full-cohort fallback cache includes independent reruns of matched IDs.
    # Keep each historical scope on its own run; never deduplicate across the caches.
    fb = api["flash_lite_zero"]
    fb_full = load_api("fallback_heldout", held.loc[g.index[g["confidence"] < thr], "queue"])
    systems: dict[str, dict[str, Any]] = {}

    # Gemma decision model alone (no abstain), on the API subsample and on the full held-out set.
    for scope, ids in (("subsample", sub_ids), ("full", g.index)):
        d = g.loc[ids]
        systems.setdefault("gemma_local", {})[scope] = {
            "n": len(d), "accuracy": float(d["correct"].mean()),
            "macro_f1": macro_f1(d["true_queue"], d["pred_queue"])}
    systems["gemma_local"].update({
        "label": "Gemma decision model (EmbeddingGemma-300m + head), CPU, no abstain",
        "latency_p50_s": lat["p50_s"], "latency_p95_s": lat["p95_s"], "latency_note": "local CPU, 2 torch threads",
        "cost_per_1k_usd": gemma_cost_1k, "cost_kind": "ESTIMATE (Cloud Run CPU price x measured local latency)"})

    # API models on the subsample.
    for run, label in API_RUNS.items():
        d = api[run].reindex(sub_ids)
        model = d["model"].dropna().iloc[0]
        costs = call_cost(d, model)
        systems[run] = {
            "label": label, "model": model,
            "subsample": {"n": int(d["true_queue"].notna().sum()), "accuracy": float((d["pred_queue"] == d["true_queue"]).mean()),
                          "macro_f1": macro_f1(d["true_queue"], d["pred_queue"]),
                          "unparsed": int(d["pred_queue"].isna().sum())},
            "latency_p50_s": float(d["latency_s"].median()), "latency_p95_s": float(d["latency_s"].quantile(0.95)),
            "latency_note": ("Gemini Enterprise Agent Platform tuned endpoint (us multi-region)" if run == "flash_lite_tuned" else "Gemini API")
                            + " from a local workstation (Hong Kong network), 4 concurrent workers (2 for hosted Gemma)",
            "cost_per_1k_usd": float(costs.mean() * 1000),
            "cost_kind": "MEASURED tokens x list price" + (" (free tier only; no paid tier exists)" if PRICES[model]["input"] == 0 else ""),
            "mean_input_tokens": float(d["input_tokens"].mean()), "mean_output_tokens": float(d["output_tokens"].mean()),
        }
        if model == FLASH:
            systems[run]["cost_per_1k_usd_from_2027"] = float(
                (d["input_tokens"] / 1e6 * FLASH_PRICE_2027["input"] + d["output_tokens"] / 1e6 * FLASH_PRICE_2027["output"]).mean() * 1000)

    # Cascade: Gemma answers when confidence >= threshold, else Gemini 3.5 Flash-Lite zero-shot answers.
    fb_cost = float(call_cost(fb, "gemini-3.5-flash-lite").mean())
    for scope, ids, src in (("subsample", sub_ids, fb), ("full", g.index, fb_full)):
        d = g.loc[ids].copy()
        ab = d["confidence"] < thr
        final = d["pred_queue"].where(~ab, src["pred_queue"].reindex(d.index))
        missing = int(final[ab].isna().sum())
        systems.setdefault("cascade", {})[scope] = {
            "n": len(d), "accuracy": float((final == d["true_queue"]).mean()),
            "macro_f1": macro_f1(d["true_queue"], final),
            "coverage_by_gemma": float((~ab).mean()), "abstain_rate": float(ab.mean()),
            "accuracy_gemma_kept": float(d.loc[~ab, "correct"].mean()),
            "accuracy_gemma_on_abstained": float(d.loc[ab, "correct"].mean()) if ab.any() else None,
            "accuracy_fallback_on_abstained": float((final[ab] == d.loc[ab, "true_queue"]).mean()) if ab.any() else None,
            "fallback_missing": missing}
    ab_rate = systems["cascade"]["full"]["abstain_rate"]
    fb_lat = fb["latency_s"]
    systems["cascade"].update({
        "label": f"Gemma decision model + abstain (conf < {thr}) -> Gemini 3.5 Flash-Lite",
        "threshold": thr,
        "latency_fast_path_p50_s": lat["p50_s"], "latency_fast_path_p95_s": lat["p95_s"],
        "modeled_latency_fallback_path_p50_sum_s": float(lat["p50_s"] + fb_lat.median()),
        "modeled_latency_fallback_path_p95_sum_s": float(lat["p95_s"] + fb_lat.quantile(0.95)),
        "latency_note": "Measured local CPU only; modeled fallback sums matching component percentiles, not end-to-end percentiles",
        "cost_per_1k_usd": gemma_cost_1k + ab_rate * fb_cost * 1000,
        "cost_kind": "MODELED (Cloud Run CPU estimate + full held-out abstain rate × mean Flash-Lite charge across all 1,000 zero-shot API rows; not abstained-only charges)"})

    # Calibration on the full held-out set.
    conf, unc, cor = g["confidence"].values, g["confidence_uncalibrated"].values, g["correct"].values
    calib = {"ece_calibrated": ece(conf, cor), "ece_uncalibrated": ece(unc, cor), "bins": 10,
             "mean_confidence_calibrated": float(conf.mean()), "accuracy": float(cor.mean()),
             "temperature": tinfo["temperature"], "threshold": thr,
             "threshold_target_calib_accuracy": tinfo["target_calib_accuracy"],
             "calib_split_accuracy": tinfo["calib_accuracy_all"]}

    spend = [json.loads(l) for l in (RESULTS / "spend.jsonl").read_text().splitlines() if l.strip()]
    data_info = json.loads((RESULTS / "data_info.json").read_text())
    tuning = None
    if (RESULTS / "tuning" / "cost_estimate.json").exists():
        est = json.loads((RESULTS / "tuning" / "cost_estimate.json").read_text())
        logged = [x for x in spend if x.get("kind") == "tuning"]
        tuning = {"estimate": est, "logged": logged[-1] if logged else None}
    # Only the checked-in ledger belongs to this reproducible report; sibling project spend is out of scope.
    prior_cfp_spend = sum((Decimal(str(row['usd'])) for row in spend), Decimal(0))
    known_cfp_spend = prior_cfp_spend + Decimal(managed["known_priced_input_usd"])
    hosted_cpu_dir = RESULTS / "cloudrun-cpu-2026-12-01"
    hosted_cpu: dict[str, Any] | None = None
    if (hosted_cpu_dir / "summary.json").exists() and (hosted_cpu_dir / "cost-estimate.json").exists():
        run = json.loads((hosted_cpu_dir / "summary.json").read_text())
        if (run["complete"] and run["expected_device"] == "cpu"
                and run["warm_completed"] == run["matched_rows"] == len(sub_ids)):
            estimate = json.loads((hosted_cpu_dir / "cost-estimate.json").read_text())
            window_usd = Decimal(str(run["wall_elapsed_s"])) * Decimal(estimate["list_usd_per_instance_second_approx"])
            hosted_cpu = {"summary": run, "estimate": estimate,
                          "workload_window_usd_per_1k": str(window_usd * 1000 / run["warm_completed"]),
                          "known_plus_estimated_cfp_usd": str(known_cfp_spend + Decimal(estimate["operator_estimated_run_usd_rounded"]))}
    metrics = {"systems": systems, "tuning": tuning, "calibration": calib,
               "managed_decision": managed, "hosted_cpu": hosted_cpu,
               "local_ece_subsample": ece(g.loc[sub_ids, "confidence"].values, g.loc[sub_ids, "correct"].values),
               "majority_class_accuracy_subsample": float(held.loc[sub_ids, "queue"].value_counts(normalize=True).iloc[0]),
               "spend": {"total_usd": sum(s["usd"] for s in spend), "calls": sum(x.get("kind") != "tuning" for x in spend),
                         "tuning_usd": sum(x["usd"] for x in spend if x.get("kind") == "tuning"),
                         "prior_cfp_spend_usd": str(prior_cfp_spend), "known_cfp_spend_usd": str(known_cfp_spend),
                         "managed_known_priced_input_usd": managed["known_priced_input_usd"],
                         "managed_outstanding_reserve_usd": managed["outstanding_reserve_usd"],
                         "managed_requires_reconciliation": managed["requires_reconciliation"],
                         "price_source": PRICE_SOURCE},
               "cloud_run_estimate": {"source": CLOUD_RUN_SOURCE, "price": CLOUD_RUN_PRICE, "vcpu": CLOUD_RUN_VCPU,
                                      "gib": CLOUD_RUN_GIB, "billed_seconds_per_decision": lat["p50_s"],
                                      "usd_per_decision": per_dec},
               "data": data_info["rows"]}
    write_numbers(metrics, len(g), len(sub_ids))
    if numbers_only:
        return

    # Accuracy-vs-coverage (full held-out for Gemma; subsample for API models' verbalised confidence).
    curve = []
    for t in np.round(np.arange(0.0, 1.0, 0.01), 2):
        k = conf >= t
        curve.append({"threshold": float(t), "coverage": float(k.mean()),
                      "accuracy_kept": float(cor[k].mean()) if k.any() else None})
    # Cascade dial on the subsample: share sent to Gemini vs overall accuracy.
    ds = g.loc[sub_ids]
    fbp = fb["pred_queue"].reindex(sub_ids)
    dial = []
    for t in np.round(np.arange(0.0, 1.0, 0.01), 2):
        ab = ds["confidence"] < t
        final = ds["pred_queue"].where(~ab, fbp)
        dial.append({"threshold": float(t), "share_to_gemini": float(ab.mean()),
                     "accuracy": float((final == ds["true_queue"]).mean()),
                     "cost_per_1k_usd": gemma_cost_1k + float(ab.mean()) * fb_cost * 1000})
    pd.DataFrame(curve).to_csv(RESULTS / "coverage_curve.csv", index=False)
    pd.DataFrame(dial).to_csv(RESULTS / "cascade_dial.csv", index=False)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    cdf = pd.DataFrame(curve).dropna()
    ax[0].plot(cdf["coverage"], cdf["accuracy_kept"], color="#1a73e8", lw=2, label="Gemma decision model (held-out, n=%d)" % len(g))
    for run, color in (("flash_lite_zero", "#e37400"), ("flash_zero", "#188038"), ("gemma_hosted_zero", "#9334e6")):
        d = api[run].reindex(sub_ids).dropna(subset=["confidence"])
        c = d["confidence"].astype(float).values
        ok = (d["pred_queue"] == d["true_queue"]).values
        pts = [((c >= t).mean(), ok[c >= t].mean()) for t in np.unique(c)]
        pts = sorted(pts)
        ax[0].plot([p[0] for p in pts], [p[1] for p in pts], ".-", color=color, ms=3, lw=1,
                   label=f"{API_RUNS[run]} (self-reported conf., n={len(d)})")
    k = conf >= thr
    ax[0].scatter([k.mean()], [cor[k].mean()], color="black", zorder=5, label=f"chosen threshold {thr}")
    ax[0].set_xlabel("coverage (share of requests answered)")
    ax[0].set_ylabel("accuracy on answered requests")
    ax[0].set_title("Accuracy vs coverage")
    ax[0].legend(fontsize=7, loc="lower left")
    ax[0].grid(alpha=0.3)
    ddf = pd.DataFrame(dial)
    ax[1].plot(ddf["share_to_gemini"], ddf["accuracy"], color="#1a73e8", lw=2, label="Gemma + fallback to Flash-Lite")
    ax[1].axhline(systems["flash_lite_zero"]["subsample"]["accuracy"], color="#e37400", ls="--", lw=1, label="Flash-Lite alone")
    ax[1].axhline(systems["flash_zero"]["subsample"]["accuracy"], color="#188038", ls="--", lw=1, label="3.8 Flash alone")
    ax[1].set_xlabel("share of requests sent to Gemini (API subsample, n=%d)" % len(sub_ids))
    ax[1].set_ylabel("overall accuracy")
    ax[1].set_title("The abstain threshold as a business dial")
    ax[1].legend(fontsize=7)
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS / "coverage_curve.png", dpi=150)
    fig.savefig(RESULTS / "coverage_curve.svg")

    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # Comparison table (API subsample, identical rows for every system).
    order = ["gemma_local", "cascade", "flash_lite_zero", "flash_lite_few", "flash_zero", "gemma_hosted_zero"]
    order += [r for r in ("flash_lite_tuned",) if r in systems]
    lines = [f"Same {len(sub_ids)} held-out requests (stratified subsample of the BANKING77 test split) for every row.",
             "",
             "| System | Accuracy | Macro-F1 | p50 latency | p95 latency | Cost / 1,000 decisions |",
             "|---|---:|---:|---:|---:|---:|"]
    if hosted_cpu and hosted_cpu['summary']['warm_completed'] == len(sub_ids):
        run = hosted_cpu['summary']
        if run['baseline_queue_mismatches'] == 0:
            e2e = run['warm_e2e_ms']
            lines.append(f"| Gemma router on Cloud Run CPU (2026-12-01 rehearsal; no abstain scoring) | "
                         f"{run['accuracy']:.3f} | {systems['gemma_local']['subsample']['macro_f1']:.3f} | "
                         f"{e2e['p50']:.0f} ms | {e2e['p95']:.0f} ms | "
                         f"${Decimal(hosted_cpu['workload_window_usd_per_1k']):.3f} (est., workload window) |")
    for k_ in order:
        s = systems[k_]
        cost = s["cost_per_1k_usd"]
        if k_ == "cascade":
            tag, timing = " (modeled)", "— | —"
        else:
            tag = " (est.)" if "ESTIMATE" in s["cost_kind"] else (" (free tier)" if "free tier" in s["cost_kind"] else "")
            timing = f"{s['latency_p50_s']*1000:.0f} ms | {s['latency_p95_s']*1000:.0f} ms"
        label = s['label']
        if k_ == 'cascade':
            label += ' (historical fallback experiment; not the live policy)'
        elif k_ == 'gemma_local':
            label += ' (historical local proxy)'
        else:
            label += ' (November 2026 baseline)'
        lines.append(f"| {label} | {s['subsample']['accuracy']:.3f} | {s['subsample']['macro_f1']:.3f} | "
                     f"{timing} | ${cost:.4f}{tag} |")
    if managed["status"] == "Measured":
        lines.append(f"| Gemini Decision 1 (Gemini Developer API) | {managed['accuracy']:.3f} | {managed['macro_f1']:.3f} | "
                     f"{managed['latency_p50_s']*1000:.0f} ms | {managed['latency_p95_s']*1000:.0f} ms | "
                     f"${managed['cost_per_1k_usd']:.7f} (input tokens × list price) |")
    else:
        lines.append(f"| Gemini Decision 1 ({managed['status']}) | — | — | — | — | — |")
    if hosted_cpu and hosted_cpu['summary']['warm_completed'] == len(sub_ids) and hosted_cpu['summary']['baseline_queue_mismatches'] == 0:
        compute = hosted_cpu['summary']['warm_compute_ms']
        lines += ["", f"Hosted rehearsal latency is warm client end-to-end; server compute p50/p95 was {compute['p50']:.0f}/{compute['p95']:.0f} ms (N1-16). Macro-F1 follows from zero queue mismatches against the matched local baseline."]
    lines += ["", "Cascade end-to-end p50/p95 were not measured. Modeled cost uses the Cloud Run CPU estimate plus the full held-out "
              "abstain rate times the mean token-priced Flash-Lite call over all 1,000 zero-shot rows, not only abstentions.",
              "", "The historical local proxy uses local latency and request-based CPU pricing; the hosted estimate uses the observed workload window (N1-19), not the full lifecycle or an invoice. "
              "Chat baselines are previous-generation runs from November 2026. "
              "Decision 1 latency is serial, client-observed HTTPS excluding pacing; no Gemini Enterprise Agent Platform deployment was tested for Decision 1.",
              "", f"Decision 1 journal: {managed['attempted']}/{len(sub_ids)} attempted; {managed['errors']} recorded errors; "
              f"${managed['known_priced_input_usd']} known token-priced input, ${managed['outstanding_reserve_usd']} outstanding reserve. "
              f"Known router API spend: ${known_cfp_spend} (${prior_cfp_spend} in the local API ledger plus Decision 1 input). "
              "The separate historical Cloud Run workload-window estimate is N1-19; run spend estimate is N1-20 in numbers.md. These are repo records, not a project-wide spend or Cloud Billing reconciliation."]
    if managed["requires_reconciliation"]:
        lines.append("The incomplete or mismatched journal may require additional reconciliation; do not interpret missing records as zero spend.")
    (RESULTS / "comparison.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def write_numbers(m, n_full, n_sub):
    s, c = m["systems"], m["calibration"]
    cs = s["cascade"]
    rows = [
        ("N1-1", "Calibration error (ECE, 10 bins) of the Gemma decision model on held-out, calibrated vs uncalibrated",
         f"{c['ece_calibrated']:.3f} vs {c['ece_uncalibrated']:.3f} (n={n_full})", "src/report.py -> metrics.json calibration"),
        ("N1-2", f"Human-review hold and auto-routing coverage (threshold {cs['threshold']})",
         f"{round(cs['full']['abstain_rate'] * n_full)}/{n_full} ({cs['full']['abstain_rate']:.1%}) held for review; "
         f"{cs['full']['coverage_by_gemma']:.1%} auto-routed with {cs['full']['accuracy_gemma_kept']:.1%} retained accuracy. No human accuracy measured.",
         "src/report.py -> metrics.json systems.cascade.full"),
        ("N1-3", "Measured component p50 / p95 and modeled fallback latency sums",
         f"Gemma fast path (local CPU, 2 threads) {s['gemma_local']['latency_p50_s']*1000:.0f} / {s['gemma_local']['latency_p95_s']*1000:.0f} ms; "
         f"modeled fallback {cs['modeled_latency_fallback_path_p50_sum_s']*1000:.0f} / {cs['modeled_latency_fallback_path_p95_sum_s']*1000:.0f} ms "
         "(sums of separate Gemma and all-1,000 Flash-Lite component percentiles, not measured end-to-end percentiles); "
         f"Flash-Lite {s['flash_lite_zero']['latency_p50_s']*1000:.0f} / {s['flash_lite_zero']['latency_p95_s']*1000:.0f} ms; "
         f"Flash-Lite few-shot {s['flash_lite_few']['latency_p50_s']*1000:.0f} / {s['flash_lite_few']['latency_p95_s']*1000:.0f} ms; "
         f"3.8 Flash {s['flash_zero']['latency_p50_s']*1000:.0f} / {s['flash_zero']['latency_p95_s']*1000:.0f} ms; "
         f"hosted Gemma 4 26B {s['gemma_hosted_zero']['latency_p50_s']*1000:.0f} / {s['gemma_hosted_zero']['latency_p95_s']*1000:.0f} ms",
         "src/bench_latency.py, src/api_eval.py -> src/report.py"),
        ("N1-4", f"Accuracy (macro-F1) per system on the same {n_sub} held-out requests",
         "; ".join(f"{s[k]['label']}: {s[k]['subsample']['accuracy']:.3f} ({s[k]['subsample']['macro_f1']:.3f})"
                   for k in ("gemma_local", "cascade", "flash_lite_zero", "flash_lite_few", "flash_zero", "gemma_hosted_zero")),
         "src/report.py -> results/comparison.md"),
        ("N1-5", "Historical cost reference per 1,000 decisions (USD; local-latency CPU and cascade modeled)",
         "; ".join(f"{s[k]['label']}: ${s[k]['cost_per_1k_usd']:.4f} [{s[k]['cost_kind']}]"
                   for k in ("gemma_local", "cascade", "flash_lite_zero", "flash_lite_few", "flash_zero", "gemma_hosted_zero"))
         + f"; 3.8 Flash at 2027 list price: ${s['flash_zero']['cost_per_1k_usd_from_2027']:.4f}",
         "src/report.py (tokens from results/api/*.jsonl x price; 2 vCPU / 2 GiB request-based Cloud Run prices x local p50 plus request fee)"),
        ("N1-6", "Accuracy at the chosen coverage",
         f"Gemma alone on the {cs['full']['coverage_by_gemma']:.1%} it answers: {cs['full']['accuracy_gemma_kept']:.3f}; "
         f"Gemma + Flash-Lite fallback overall: {cs['full']['accuracy']:.3f} (n={n_full})",
         "src/report.py -> metrics.json systems.cascade.full"),
        ("N1-7", "Gemma decision model accuracy on the full held-out set, no abstain",
         f"{s['gemma_local']['full']['accuracy']:.3f} (macro-F1 {s['gemma_local']['full']['macro_f1']:.3f}; n={n_full}); majority-class baseline {m['majority_class_accuracy_subsample']:.3f}",
         "src/train.py -> results/predictions_gemma.csv -> src/report.py"),
        ("N1-9", "On the requests the Gemma model abstains on: its own accuracy vs the Flash-Lite fallback's accuracy",
         f"Gemma {cs['full']['accuracy_gemma_on_abstained']:.3f} vs Flash-Lite {cs['full']['accuracy_fallback_on_abstained']:.3f} "
         f"(n={round(cs['full']['abstain_rate'] * n_full)} abstained of {n_full})",
         "src/report.py -> metrics.json systems.cascade.full"),
        ("N1-12", "Data split sizes (BANKING77, rows)",
         "; ".join(f"{k} {v:,}" for k, v in json.loads((RESULTS / "train_info.json").read_text())["rows"].items()),
         "src/prepare_data.py, src/train.py -> results/train_info.json"),
    ]
    if "flash_lite_tuned" in s:
        t = s["flash_lite_tuned"]
        rows.append(("N1-10", f"Tuned Gemini 3.5 Flash-Lite on the same {n_sub} held-out requests: accuracy (macro-F1), "
                     "p50 / p95 latency, cost per 1,000 decisions",
                     f"{t['subsample']['accuracy']:.3f} ({t['subsample']['macro_f1']:.3f}; unparsed {t['subsample']['unparsed']}); "
                     f"{t['latency_p50_s']*1000:.0f} / {t['latency_p95_s']*1000:.0f} ms; ${t['cost_per_1k_usd']:.4f} "
                     f"[{t['cost_kind']}, tuned-endpoint price = 1.5 x base]",
                     "src/tune_flash_lite.py eval -> results/api/flash_lite_tuned.jsonl -> src/report.py"))
    if m.get("tuning"):
        e, lg = m["tuning"]["estimate"], m["tuning"]["logged"]
        val = (f"estimate ${e['tuning_usd']:.4f} ({e['billable_training_tokens']:,} training tokens = "
               f"{e['train_tokens_per_epoch']:,} x {e['epochs']} epochs x ${e['usd_per_1m_training_tokens']}/1M)")
        if lg:
            val += (f"; logged ${lg['usd']:.4f} from {lg['training_tokens']:,} tokens ({lg['training_tokens_source']}); "
                    "actual billed cost: not checked against Cloud Billing")
        else:
            val += "; job not run"
        rows.append(("N1-11", "One-time cost of the Flash-Lite tuning job (USD)", val,
                     "src/tune_flash_lite.py -> results/tuning/cost_estimate.json, results/spend.jsonl"))
    rows += [
        ("N1-8", "Historical demo spend from the original API ledger (Decision 1 tracked separately)",
         f"${m['spend']['total_usd']:.4f} over {m['spend']['calls']} calls"
         + (f" (incl. tuning job ${m['spend']['tuning_usd']:.4f}, estimate)" if m['spend']['tuning_usd'] else "")
         + f"; separately, Decision 1 known token-priced input ${m['spend']['managed_known_priced_input_usd']} and "
           f"outstanding reserve ${m['spend']['managed_outstanding_reserve_usd']}. "
           f"Known router-benchmark ledger spend ${m['spend']['known_cfp_spend_usd']} "
           f"(${m['spend']['prior_cfp_spend_usd']} from this repository's ledger plus Decision 1 input; excludes other project spend and is not a Cloud Billing reconciliation)."
         + (" Incomplete or mismatched journal: missing records are not evidence of zero spend."
            if m['spend']['managed_requires_reconciliation'] else ""),
         "results/spend.jsonl + Decision 1 journal -> src/report.py"),
    ]
    managed = m["managed_decision"]
    val = f"{managed['status']} (attempted {managed['attempted']}/{n_sub}; recorded errors {managed['errors']})"
    if managed["status"] == "Measured":
        val += (f"; accuracy {managed['accuracy']:.3f}, macro-F1 {managed['macro_f1']:.3f}, ECE {managed['ece']:.3f}; "
                f"p50/p95 {managed['latency_p50_s']*1000:.0f}/{managed['latency_p95_s']*1000:.0f} ms; "
                f"${managed['cost_per_1k_usd']:.7f}/1,000 ({managed['input_tokens']:,} measured input tokens across "
                f"{managed['n']:,} decisions × $0.10/1M input tokens; zero output tokens)")
    else:
        val += "; accuracy, macro-F1, ECE, p50/p95 and measured cost all unavailable"
    val += f"; temperature-scaled local classifier ECE on the same split: {m['local_ece_subsample']:.3f}"
    rows.append(("N1-13", f"Managed Gemini Decision 1 on the frozen {n_sub}-row BANKING77 split", val,
                 "src/decision_eval.py -> results/api/gemini_decision_1.jsonl -> src/report.py"))
    cost = s["gemma_local"]["cost_per_1k_usd"]
    margins = {k: s[k]["cost_per_1k_usd"] - cost for k in ("flash_lite_zero", "flash_lite_few", "flash_lite_tuned") if k in s}
    payback = "; ".join(f"{s[k]['label']}: ${margin:.4f} saved/1,000 (~{1_000_000 / margin:,.0f} decisions per $1,000 net build premium)"
                        for k, margin in margins.items() if margin > 0)
    managed_payback = "Decision 1 break-even unavailable without a complete matched benchmark."
    if managed["status"] == "Measured":
        margin = managed["cost_per_1k_usd"] - cost
        managed_payback = (
            f"Against measured Decision 1 at ${managed['cost_per_1k_usd']:.7f}/1,000 (N1-13), the CPU estimate saves "
            f"${margin:.7f}/1,000 in variable compute/API cost; a hypothetical $1,000 incremental fixed build premium "
            f"breaks even at ~{1_000_000 / margin:,.0f} decisions." if margin > 0 else
            "The CPU estimate has no variable-cost savings against measured Decision 1 (N1-13), so it cannot recover a positive fixed premium.")
    rows.append(("N1-14", "Illustrative compute/API cost break-even (historical local proxy; superseded for stage decision by N1-19/N1-22)",
                 f"Historical Cloud Run CPU proxy ${cost:.4f}/1,000 (request-based list pricing × local p50, plus request fee; N1-5) "
                 f"ties Decision 1 at {cost / (1000 * float(decision.RATE)):.1f} mean input tokens/decision. "
                 f"Decision 1 is cheaper below that cutoff. {managed_payback} Historical baselines: {payback}.",
                 "src/report.py: savings = buy rate − build rate; break-even volume = 1,000 × net fixed-cost premium / savings"))
    preflight = managed["preflight"]
    rows.append(("N1-15", "Gemini Decision 1 benchmark preflight (not billed cost)",
                 f"${float(preflight['workload_usd_estimate']):.4f} for {n_sub} single-choice requests: "
                 f"{preflight['max_payload_bytes']:,} max JSON bytes + 512 overhead = {preflight['workload_tokens_per_row_estimate']:,} estimated tokens per row. "
                 f"Documented context-limit stress case ${float(preflight['context_limit_all_requests_usd']):.4f} for all rows, "
                 f"not the expected workload. Rolling reservation ${float(preflight['per_request_reservation_usd']):.7f} per call.",
                 "src/decision_eval.py dry run"))
    if hosted := m.get("hosted_cpu"):
        run, estimate = hosted["summary"], hosted["estimate"]
        first = run["cold_first_request"]
        e2e, server = run["warm_e2e_ms"], run["warm_compute_ms"]
        evidence = "results/cloudrun-cpu-2026-12-01"
        rows += [
            ("N1-16", "Live Cloud Run CPU: warm latency (p50/p95)",
             f"{estimate['region']}, {estimate['vcpu']} vCPU / {estimate['gib']} GiB, {estimate['billing_mode']} billing, concurrency 1; "
             f"{run['warm_completed']:,} matched warm requests after {run['warmups']} warmups; "
             f"client end-to-end {e2e['p50']:.0f}/{e2e['p95']:.0f} ms; server compute {server['p50']:.0f}/{server['p95']:.0f} ms. The first request is excluded.",
             f"{evidence}/svc-cpu.yaml, requests.jsonl, summary.json"),
            ("N1-17", "Live Cloud Run CPU: first post-deploy request and process startup",
             f"First post-deploy request {first['e2e_ms']:.0f} ms end-to-end; separately, container process startup "
             f"{first['startup_ms']:.0f} ms. Not a verified scale-from-zero measurement; do not combine the two timings.",
             f"{evidence}/summary.json: cold_first_request"),
            ("N1-18", "Live Cloud Run CPU: routing quality and local parity",
             f"Accuracy {run['accuracy']:.3f}, coverage {run['coverage']:.3f}, retained accuracy {run['retained_accuracy']:.3f}; "
             f"{run['baseline_queue_mismatches']} queue and {run['baseline_abstain_mismatches']} abstention mismatches "
             f"against the frozen local baseline (n={run['warm_completed']:,}).",
             f"{evidence}/summary.json"),
            ("N1-19", "Live Cloud Run CPU: estimated list cost per 1,000 decisions over the observed workload window",
             f"{run['wall_elapsed_s']:.3f} s × approx. ${estimate['list_usd_per_instance_second_approx']}/instance-second "
             f"≈ ${Decimal(hosted['workload_window_usd_per_1k']):.5f}/1,000 for the {estimate['vcpu']} vCPU / {estimate['gib']} GiB "
             f"{estimate['billing_mode']} configuration. This is an estimate for the benchmark workload window, not the full instance lifecycle "
             "or metered/billed cost; exact lifecycle and billed cost are unverified.",
             f"{evidence}/summary.json + cost-estimate.json -> src/report.py"),
            ("N1-20", "Router-benchmark spend with the live CPU run estimate separated from token-priced records",
             f"${m['spend']['known_cfp_spend_usd']} known from this repo's ledger and token-priced Decision 1 input (N1-8); "
             f"separately, about ${estimate['operator_estimated_run_usd_rounded']} rounded operator estimate at list for the CPU run, not an invoice. "
             f"Known plus estimated: about ${Decimal(hosted['known_plus_estimated_cfp_usd']):.2f}. "
             "The N1-19 workload-window estimate is not an additional charge.",
             f"N1-8 + {evidence}/cost-estimate.json -> src/report.py"),
            ("N1-21", "L4 deployment status (no measured result)", estimate["l4_status"],
             f"{evidence}/cost-estimate.json: operator report"),
            ("N1-22", "Always-warm single CPU instance monthly price equality (not ROI)",
             f"${estimate['list_usd_per_instance_second_approx']}/s × 730h × 3,600s/h = "
             f"${Decimal(estimate['list_usd_per_instance_second_approx']) * 730 * 3600:.2f}/month (about $270). "
             + (f"At Decision 1 ${m['managed_decision']['cost_per_1k_usd']:.7f}/1,000, equality is "
                f"~{float(Decimal(estimate['list_usd_per_instance_second_approx']) * 730 * 3600) / m['managed_decision']['cost_per_1k_usd'] / 1000:.2f}M decisions/month before fixed/other costs. "
                if m['managed_decision']['status'] == 'Measured' else "Decision 1 comparison unavailable. ")
             + "Assumes continuous single-instance billing and sufficient capacity; not universal ROI. Scale-to-zero removes idle instance spend but adds model load cold starts.",
             f"{evidence}/cost-estimate.json + N1-13 -> src/report.py"),
        ]
    from verify_claims import REPRODUCTION_RECEIPT, verify_reproduction
    if (RESULTS.parent / REPRODUCTION_RECEIPT).is_dir():
        replay = verify_reproduction(RESULTS.parent)
        rows.append(("N1-23", "Fresh offline CPU retraining (2026-12-05)",
                     f"{replay['rows']:,} held-out predictions; zero top-queue, confidence and abstain differences. Prediction and abstention CSV SHA-256 hashes match the frozen outputs byte-for-byte in the recorded environment. Not a guarantee across hardware or dependencies.",
                     f"{REPRODUCTION_RECEIPT}/comparison.json, manifest.json, train_info.json -> src/verify_claims.py"))
    out = ["# Cut support triage costs with Gemini Decision and Gemma — claims and provenance", "",
           "Generated by `src/report.py`; do not edit by hand. To refresh offline, run `.venv/bin/python src/report.py --numbers-only` from the repository root.", "",
           "| ID | Claim | Value | Script -> output |", "|---|---|---|---|"]
    historical = {"N1-3", "N1-4", "N1-5", "N1-6", "N1-8", "N1-9", "N1-10", "N1-11", "N1-14"}
    rows.sort(key=lambda row: row[0] != "N1-2")
    out += [f"| {a} | {b} | {v} | `{sc}` |" for a, b, v, sc in rows if a not in historical]
    out += ["", "## Historical experiments", "", "Previous-generation chat baselines measured November 2026; the historical cascade is not the stage policy.", "",
            "| ID | Claim | Value | Script -> output |", "|---|---|---|---|"]
    out += [f"| {a} | {b} | {v} | `{sc}` |" for a, b, v, sc in rows if a in historical]
    out += ["", "Notes:",
            "- MEASURED: API tokens from usageMetadata x list price (" + m["spend"]["price_source"] + ").",
            f"- HISTORICAL PROXY (N1-5): Cloud Run request-based prices ({m['cloud_run_estimate']['source']}) for a "
            f"{m['cloud_run_estimate']['vcpu']} vCPU / {m['cloud_run_estimate']['gib']} GiB configuration × measured local p50 latency, "
            "plus the request fee; concurrency 1, free tier ignored. This is not the live hosted configuration or its cost estimate.",
            "- Hosted Gemma 4 26B A4B on the Gemini API is free-tier only (paid tier 'Not available' on the pricing page); "
            "USD 0 is not a production price.",
            "- API latency is measured from a local workstation over the public internet with concurrent workers; it includes network time.",
            "- Held-out = official BANKING77 test split (3,080). API rows = stratified 1,000-row subsample of it (seed 0), "
            "used for every measured system in the comparison table. No date-based split exists in BANKING77.",
            "- Matched cascade scores use the same zero-shot cache as the Flash-Lite baseline. Full-cohort scores use the "
            f"separate {round(cs['full']['abstain_rate'] * n_full)}-row fallback run, which independently reran "
            f"{round(cs['subsample']['abstain_rate'] * n_sub)} IDs from the matched split; outputs were not merged.",
            f"- [Gemini Decisions API]({decision.API_DOC}) / [model pricing]({decision.MODEL_DOC}): "
            "Developer API v1beta, $0.10 per million input tokens and zero output tokens; "
            "[released November 11, 2026](https://aistudio.google.com/docs/changelog). Gemini Enterprise Agent Platform parity is open, "
            "not a promised launch ([Python #3436](https://github.com/googleapis/python-genai/issues/3436), "
            "[JS #2235](https://github.com/googleapis/js-genai/issues/2235)).",
            "- Managed confidence for ECE is the journaled selected-queue probability (the documented choice confidence is equivalent; not separately journaled). "
            f"ECE uses 10 equal-width bins, as for the local top-label probabilities. On the frozen held-out set, temperature-scaled ECE is {c['ece_calibrated']:.3f} vs {c['ece_uncalibrated']:.3f} uncalibrated (no improvement). "
            "Managed latency is serial client-observed HTTPS time, excluding pacing; do not equate it with concurrent or local CPU timing.",
            "- Decision zero-output usage was enforced at ingestion by `parse_usage`; raw response usage is not separately retained. Shared input is billed once per request, but each question's instructions/criteria add input tokens; this is not a flat fee per request. Only single-choice requests were benchmarked, not multi-question requests.",
            "- Flash-Lite cascade rows are historical comparisons, not the current live handoff: confidence < 0.65 goes to human review, not Gemini. No human accuracy, latency or cost was measured.",
            "- `make verify` uses Python 3 only, no model or paid calls. The committed metrics.json is a historical snapshot; `make report` regenerates it from local cached data only.",
            "- For actual CPU inference, explicitly run `make setup` (downloads dependencies), then obtain the gated `google/embeddinggemma-300m` snapshot in the Hugging Face cache after accepting its terms (e.g. `.venv/bin/hf download google/embeddinggemma-300m --revision 57c266a740f537b4dc058e1b0cda161fd15afa75` with authorized access; the historical Cloud Run revision was `57c266a740f537b4dc058e1b0cda161fd15afa75`, so check the returned snapshot path before comparing). `make offline-ready` checks cached loading; `make demo` trains a missing local head in isolation from historical evidence using the tracked splits. Allow ample RAM and CPU time (historical embedding alone ~20.6 minutes); no paid Gemini calls are required.",
            "- Break-even excludes engineering/maintenance, GPU/TPU and idle service cost, human review, network, residency and quality differences. "
            "Prompted/tuned rates use historical runs and the CPU estimate is not a GPU/TPU measurement. "
            "The preflight is a sizing heuristic, not an ROI point or bill.",
            "- Gemini 4 Hydrogen is not benchmarked here; earlier prompted/tuned numbers are historical baselines, not a current model ranking."]
    (RESULTS.parent / "numbers.md").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--numbers-only", action="store_true", help="regenerate numbers.md without changing other outputs")
    main(numbers_only=parser.parse_args().numbers_only)
