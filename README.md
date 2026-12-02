# Price a request router before you build one

Benchmark code for a Google Cloud Next '27 lightning-talk proposal. A cheap prediction still costs you if it sends work to the wrong team. This repo compares a custom router (a small classifier trained on EmbeddingGemma vectors) with the managed Gemini Decision 1 API.

**Headline result:** on the same 1,000 held-out public BANKING77 requests grouped into team queues, the custom router scored **97.8% accuracy before abstention**, against **90.0%** for Gemini Decision 1. The custom router is a supervised head trained on 8,002 labelled BANKING77 examples; Decision 1 gets only the queue descriptions. Every number traces to a script and output in [`numbers.md`](numbers.md).

Boundaries: serving cost for the custom router is estimated from Cloud Run list prices and timing, not taken from an invoice. Managed latency is serial client-observed API time, including the network. A hosted Cloud Run CPU rehearsal is recorded in [`results/cloudrun-cpu-2026-12-01/`](results/cloudrun-cpu-2026-12-01/). That service has been deleted, and no GPU result exists.

The trained head in `models/decision_model.json` is derived from EmbeddingGemma outputs and is subject to the [Gemma Terms of Use](https://ai.google.dev/gemma/terms).

### Original demo notes

One business decision, made by a small model: **which team owns this customer request?**
The decision model returns a typed contract — `{"queue", "confidence", "abstain"}` — with a calibrated
confidence. When it is not sure, it abstains and Gemini decides. We compare it with Gemini on the same held-out
requests: accuracy, accuracy at each coverage level, p50/p95 latency and cost per 1,000 decisions.

```bash
make demo        # builds anything missing (data, model, evaluations, report), then runs the live demo
```

Results: [`results/comparison.md`](results/comparison.md) (the table), [`numbers.md`](numbers.md) (every claim →
script → value), [`results/coverage_curve.png`](results/coverage_curve.png), [`results/metrics.json`](results/metrics.json).
Spike write-up: [`results/spike.md`](results/spike.md).

## Requirements
- CPU only. Every process runs with `CUDA_VISIBLE_DEVICES=""`; no GPU. (One separate, historical supervised-tuning job for Flash-Lite ran on Vertex AI; see Findings.)
- `uv` (for `make setup`), Python 3.12, about 3 GB disk, about 4 GB free RAM.
- EmbeddingGemma-300m in the local Hugging Face cache (`google/embeddinggemma-300m`; gated: accept the Gemma terms
  on Hugging Face and download once). It is loaded with `local_files_only=True`.
- `GEMINI_API_KEY` in the environment for the API comparisons and the live fallback. The key is only sent in the
  request header; it is never printed or written.

## Pipeline

| Step | Command | Script | Output |
|---|---|---|---|
| Data | `make data` | `src/prepare_data.py` | `data/{train,calib,heldout}.csv`, `results/data_info.json` |
| Spike | `make spike` | `src/train.py --spike` | `results/spike/`, `results/spike.md` |
| Decision model | `make train` | `src/train.py` | `models/decision_model.pkl`, `results/predictions_gemma.csv`, `results/train_info.json` |
| Local latency | `make bench` | `src/bench_latency.py` | `results/latency_gemma_local.{json,csv}` |
| Gemini / hosted Gemma | `make eval` | `src/api_eval.py` | `results/api/*.jsonl`, `results/spend.jsonl` |
| Fallback calls | `make fallback` | `src/api_eval.py --ids` | `results/api/fallback_heldout.jsonl` |
| Tuned Flash-Lite | `make tune`, `make tune-eval` | `src/tune_flash_lite.py` | `results/tuning/{train,validation}.jsonl`, `results/tuning/cost_estimate.json`, `results/tuning/job.json`, `results/api/flash_lite_tuned.jsonl` |
| Report | `make report` | `src/report.py` | `results/metrics.json`, `results/comparison.md`, `results/coverage_curve.{png,svg}`, `numbers.md` |
| Live demo | `make demo` | `src/select_demo.py`, `src/live_demo.py` | `results/demo_requests.json` |
| Recording | `make record` | `script(1)` | `results/recording/live_demo.{typescript,timing}` (replay: `scriptreplay -t live_demo.timing live_demo.typescript`) |

`make clean` removes derived outputs but keeps the raw data, the embedding cache and the paid API caches
(`results/api/*.jsonl`, `results/spend.jsonl`), so a clean re-run does not pay twice.

## Gemini Decision 1 benchmark

`python3 src/decision_eval.py` is an offline preflight: it reads no credentials and sends no requests. For a paid
run, the runner sends only the BANKING77 text, fixed instructions, and the same ten queue descriptions as the
prompted benchmark for the existing 1,000 held-out rows. It sends no row ID, label, train example, or calibration
example. It compares only a complete run.

For the separately authorized paid run, first check the [project's active limits](https://aistudio.google.com/docs/rate-limits)
and reconcile all CfP spend/reservations. Do not run other CfP workloads concurrently. Provide the explicitly
approved Developer API key in `DECISION_BENCH_API_KEY`, or leave it unset or empty and store the key on one line in
`~/.config/next27/decision-bench.key`. Set `DECISION_BENCH_API_KEY_FILE` to use a different path. Create the file with
mode `0600` before adding the key. It must be a regular file owned by the current user, not a symbolic link. The
benchmark never uses `GEMINI_API_KEY` or Vertex credentials.

Pass `--paid-run --cap-usd 2 --ack-exclusive-cfp-spend --extra-cfp-spend-usd <confirmed USD outside both repo ledgers>`
(use `0` only if none). The acknowledgment is not a lock: reserve exclusive access to the CfP budget until this run
completes and any outstanding amounts are reconciled.
The run is serial, with at least four seconds between starts. Each call reserves the cost of the documented context
limit before sending, then settles to recorded input usage. The process stops on the first failed or ambiguous call;
keep `results/api/gemini_decision_1.jsonl` and reconcile unresolved reservations before even considering a rerun.
The local guard uses repository ledgers plus the confirmed external amount; it cannot query Cloud Billing.

Offline tests: `.venv/bin/python -m unittest discover -s src -p 'test_decision_eval.py'`. Regenerate only the
claim ledger with `.venv/bin/python src/report.py --numbers-only`. See N1-13–15 in [`numbers.md`](numbers.md).

## The decision model
- **Encoder:** EmbeddingGemma-300m (Gemma-based embedding model), CPU, prompt `task: classification | query: `.
- **Head:** multinomial logistic regression on the 768-d embeddings; C picked by 3-fold CV on the train split.
- **Calibration:** one temperature fitted on the calibration split (NLL).
- **Abstain:** the lowest confidence threshold at which retained accuracy on the calibration split reaches 0.99.
- **Fallback:** abstained requests go to `gemini-3.5-flash-lite` (zero-shot, structured JSON output).
- No Gemma model is fine-tuned. "Gemma decision model" in this demo means EmbeddingGemma + a trained head. (The only tuned model is the Flash-Lite baseline, N1-10.)

## Compared systems (same held-out rows)
| System | Model ID (from `models.list`, 2026-11-07) | Setting |
|---|---|---|
| Gemma decision model | `google/embeddinggemma-300m` + head | local CPU, 2 torch threads |
| Gemma + fallback | above + `gemini-3.5-flash-lite` | abstain → Gemini |
| Flash-Lite zero-shot | `gemini-3.5-flash-lite` | thinkingLevel minimal, JSON schema |
| Flash-Lite few-shot | `gemini-3.5-flash-lite` | 50 examples (5 per queue) from train |
| Flash zero-shot | `gemini-3.8-flash` | thinkingLevel low (minimal is rejected) |
| Hosted Gemma zero-shot | `gemma-4-26b-a4b-it` | Gemini API, hosted, **not tuned** |
| Flash-Lite tuned | `gemini-3.5-flash-lite`, supervised tuning on Vertex AI | Vertex `us` endpoint, short prompt (team names only), 2 epochs on the train split |

API models run on a stratified 1,000-row subsample of the held-out set (seed 0), the same rows for every system
in the comparison table. The Gemma decision model is also reported on all 3,080 held-out rows.

## Data
- **Dataset:** BANKING77 (PolyAI; Casanueva et al. 2020, arXiv:2003.04807), licence **CC BY 4.0**
  ("Creative Commons Attribution 4.0 International", https://creativecommons.org/licenses/by/4.0/). Attribution: PolyAI.
  **Changes made:** the 77 intents are mapped to 10 routing queues and the official train split is re-split into
  train and calibration sets; derived copies are in `data/*.csv` and `results/tuning/*.jsonl`. See `data/NOTICE.md`.
- **Source:** https://huggingface.co/datasets/PolyAI/banking77, revision `1846984189f2bc0ac51c6fc3a600fa9e1714e0c6`,
  files `data/train-00000-of-00001.parquet` (293,553 bytes, 10,003 rows) and `data/test-00000-of-00001.parquet`
  (92,409 bytes, 3,080 rows). Raw files live in `data/raw/` (git-ignored); SHA-256 in `results/data_info.json`.
- **Labels:** the 77 intents are grouped into 10 routing queues (owning teams). The full mapping is `QUEUES` in
  `src/config.py`; every intent maps to exactly one queue. No class was small enough to need an "Other" queue.
- **Splits:** official test split = held-out (3,080). Official train split → train (8,002) + calibration (2,001),
  stratified by intent, seed 0. **There is no date-based split:** BANKING77 has no dates.
- **Personal data:** BANKING77 contains no personal data by design. The 5 live-demo requests are additionally
  screened by `src/select_demo.py` (no e-mails, URLs, digit runs, phone-like strings or name-like word pairs).

### Why not CFPB complaints
The talk was first planned on CFPB consumer complaint narratives. CFPB removed all consumer complaint narratives from
the Consumer Complaint Database in September 2026: "Release 24 – September 2026: Consumers' complaint narratives and
complaint data visualizations have been removed from the database."
(https://cfpb.github.io/api/ccdb/release-notes.html, fetched 2026-11-07). The live API and the bulk export
(`complaints.csv.zip`) contain no narrative text, and the Hugging Face mirror only re-downloads that export, so the
CFPB source cannot supply complaint text. CFPB describes its complaint data as "freely available for anyone to use,
analyze, and build on"; no CFPB data is used in this demo.

## What is real and what is estimated
| Item | Status |
|---|---|
| Accuracy, macro-F1, ECE, coverage curve | **Measured** on held-out by the scripts above |
| API cost per 1,000 decisions | **Measured** tokens (`usageMetadata`) × list price from https://ai.google.dev/gemini-api/docs/pricing (fetched 2026-11-07). Gemini 3.8 Flash price doubles on 2027-01-01; both are reported |
| Hosted Gemma 4 cost | USD 0: free tier only (paid tier "Not available"). Not a production price |
| API latency | **Measured** from a local workstation over the public internet with 2–4 concurrent workers; includes network time |
| Gemma decision model latency | **Measured** on a local workstation CPU with 2 torch threads, one request at a time. A separate hosted Cloud Run CPU rehearsal is recorded in `results/cloudrun-cpu-2026-12-01/` (N1-16 to N1-19) |
| Gemma decision model cost | **ESTIMATE**: Cloud Run request-based CPU list price (https://cloud.google.com/run/pricing, Tier 1, fetched 2026-11-07: USD 0.000024 / vCPU-s, 0.0000025 / GiB-s, 0.40 / 1M requests) × 2 vCPU, 2 GiB × measured local p50 latency, concurrency 1, free tier ignored. Excludes idle min-instances, image storage and egress |
| Cloud Run service | `deploy/Dockerfile`, `deploy/service.yaml` written. A rehearsal image was later deployed once on Cloud Run CPU for the benchmark in `results/cloudrun-cpu-2026-12-01/`; that service has been deleted. No GPU service ran (N1-21) |

## Spend
Historical calls are logged in `results/spend.jsonl` (model, input/output/thinking tokens, unit prices, USD, price
source). Cap for the historical client: USD 8 (`SPEND_CAP_USD` in `src/config.py`). See N1-8 in `numbers.md`; the
Decision 1 runner uses the separate journal and caps above.

## Findings and caveats (read before quoting a number)
- **The head wins on this task.** On the same 1,000 held-out requests the EmbeddingGemma-300m + trained head scores 0.978 vs 0.880–0.912 for zero/few-shot Gemini (N1-4). That is a supervised head trained on 8,002 labelled examples against prompted models.
- **A tuned Flash-Lite closes only a little of the gap.** `make tune` fine-tuned `gemini-3.5-flash-lite` with supervised tuning on Vertex AI (train split only, calibration split as validation, 2 epochs, one job). On the same 1,000 held-out requests it scores 0.914 (macro-F1 0.917), p50 / p95 622 / 1122 ms, USD 0.1342 per 1,000 decisions (measured tokens x tuned-endpoint list price) (N1-10). That matches few-shot Flash-Lite (0.912) at about a fifth of the few-shot cost (USD 0.6051), and stays well below the head (0.978 at an estimated USD 0.0093). One-time tuning cost (N1-11): logged USD 2.33 (778,219 billable tokens from `tuningDataStats`), pre-launch estimate up to USD 4.83 (1,608,338 tokens); not checked against Cloud Billing, so quote it as a range, not a bill. Caveats: the tuned model gets a short prompt (team names only), while the prompted runs get a longer prompt with queue descriptions; it is served from the Vertex `us` endpoint, while the prompted runs went through the Gemini API, so the latency network paths differ; it returns no confidence score, so it is not on the coverage curve. The tuned endpoint is not part of this repo.
- **The fallback does not add accuracy here.** On the 55 requests the head abstains on, Flash-Lite is right 0.545 of the time and the head 0.564 (N1-9). The abstain path is still useful as a hand-off point (to a person, or a stronger model), but this run does not show that Flash-Lite improves it.
- **Temperature calibration did not lower ECE.** The head was already well calibrated: ECE 0.008 calibrated vs 0.005 uncalibrated (N1-1). The threshold (0.65) is the useful part.
- **"Gemma decision model" = EmbeddingGemma embeddings + logistic-regression head**, not a generative Gemma. The head itself involved no model tuning and no GPU; the only tuning was the separate Flash-Lite job above.
