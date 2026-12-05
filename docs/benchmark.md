# Request routing benchmark

[Back to the README](../README.md)

## Matched results

Both systems map requests to the same queues and are scored on the same stratified 1,000-row sample of the public BANKING77 test split. Accuracy is the fraction assigned to the correct queue. This is a comparison of two ways to build the router, not a comparison with equal training data.

| System | What it was given | Measured accuracy |
|---|---|---:|
| Custom router, scored before abstention | EmbeddingGemma + a classifier head trained on 8,002 labeled examples | 97.8% |
| Gemini Decision 1, zero-shot | Request text, fixed instructions and the same queue descriptions; no labeled examples | 90.0% |

See the [claim ledger](../numbers.md) (N1-4 and N1-13), [comparison table](../results/comparison.md), and [metrics](../results/metrics.json). The comparison table's local CPU cost proxy is separate from the later hosted CPU rehearsal described below.

## Data and model

- **Data:** [BANKING77](https://huggingface.co/datasets/PolyAI/banking77), PolyAI / Casanueva et al. (2020), CC BY 4.0. See the [data notice](../data/NOTICE.md) for attribution and the [data manifest](../results/data_info.json) for the revision and checksums. No CFPB complaint narratives are used.
- **Labels and splits:** The [queue mapping](../src/config.py) groups 77 intents into 10 team queues. The official training split was stratified into training (8,002) and calibration (2,001). The official test split (3,080) is held out; the matched comparison uses its stratified 1,000-row sample (seed 0). There is no date-based split. These short queries do not represent production traffic.
- **Model:** EmbeddingGemma-300m encodes requests. A multinomial logistic-regression head is trained on the embeddings, with regularization selected by cross-validation on the training split. EmbeddingGemma itself is not fine-tuned. The [head metadata](../models/decision_model.json) records the configuration; the weights of the trained head are generated locally. EmbeddingGemma and derived model artifacts follow the [Gemma Terms of Use](https://ai.google.dev/gemma/terms).
- **Abstention:** Temperature scaling is fitted on the calibration split. The confidence threshold is chosen for retained accuracy on calibration data, not as a guarantee on new data. The router returns `queue`, `confidence`, and `abstain`. At the chosen threshold of 0.65, it routes 98.2% of the full holdout without fallback. Calibration did not lower held-out ECE (0.008 calibrated vs. 0.005 uncalibrated). See the [coverage curve](../results/coverage_curve.svg) and N1-1, N1-2 and N1-6 in the [claim ledger](../numbers.md).
- **What happens when it abstains:** The local demo pauses without assigning a final route and displays a human-review outcome. This is a handoff to a person watching the demo, not an integrated human ticket queue or a claim that a human corrected the result. The historical Flash-Lite fallback experiment did not improve accuracy on the abstained subset (N1-9) and is not invoked by the demo. The zero-shot Gemini Decision 1 comparison is also precomputed.

## Serving and cost

A one-off **Cloud Run CPU rehearsal was measured**, then the service was deleted. In the matched warm workload, p50/p95 were 238/328 ms end-to-end and 182/268 ms for server compute; queues and abstention flags matched the frozen local baseline. The first post-deploy request is separate and is not a verified scale-from-zero measurement. No GPU run produced results. Serving live for the talk is **planned**, not an ongoing deployment. See N1-16–N1-19 and N1-21 in the [claim ledger](../numbers.md).

The historical local-latency proxy and the hosted rehearsal's workload-window estimate use different configurations and billing models. Neither is billed cost. Managed costs use observed token usage and list prices; managed latency includes the client network path. Decision 1 was measured serially, while other API baselines may use concurrent workers. The tuned Flash-Lite baseline used a different endpoint and shorter prompt; it is not an available endpoint from this repo. See N1-3, N1-5, N1-10, N1-11 and N1-13 in the [claim ledger](../numbers.md).

For a build-versus-buy decision, account for labeling, engineering, maintenance, idle compute, and review costs as well as per-request rates. The ledger's break-even example (N1-14) models variable compute/API costs and a hypothetical fixed premium, not total cost of ownership.

### Cost switching guide

- Start with a managed zero-shot routing question and explicit queue criteria if your workload lacks a training set. Label independent evaluation examples before trusting a cutoff or switching models. Gemini Decision 1 uses the public [Gemini Decisions API](https://aistudio.google.com/docs/decisions-api), not a chat output parser; its [pricing](https://aistudio.google.com/docs/models/gemini-decision-1#pricing) bills shared input once per request, plus additional input tokens for the instructions and criteria of each question, with no output tokens. This is not a flat fee per request.
- One continuously warm 4 vCPU / 16 GiB instance at the nominal Tier 1 [Cloud Run instance prices](https://cloud.google.com/run/pricing) costs `(4 × $0.000018 + 16 × $0.000002) × 3,600 × 730 = $273.312` per 730-hour month. At the observed Decision 1 price of $0.0422911 per 1,000, the compute-only crossing is about 6.46 million decisions/month (about $270 / 6.4 million in the talk). Below the crossing the managed API costs less than **that always-warm instance alone**, holding token usage and list rates fixed. Discounted rates, actual traffic, error costs, reviewer work, storage, and labels can change the result.
- For intermittent traffic, [Cloud Run can scale to zero](https://docs.cloud.google.com/run/docs/about-instance-autoscaling) with minimum instances set to zero. Instance-based serving bills through the instance lifetime; it may retain idle capacity temporarily, and a new instance must initialize the model. The historical first request after deploy is not a measured scale-from-zero time. Scaling to zero does not eliminate storage, build or other service charges.
- Move a stable, labeled queue to an owned model only after testing throughput, held-out routing quality, cutoff and the cost of human review. This benchmark has no measured labor cost or production break-even guarantee.

### Audio triage — planned for April

The public Decisions API accepts audio directly. The separate [EmbeddingGemma 2 model family](https://developers.google.com/edge/mediapipe/solutions/retrieval/universal_embedder#models) includes text/vision/audio embeddings; the 740M variant is available under Apache 2.0. Neither approach has a measured call-triage result here. The planned experiment uses consented or synthetic support utterances, independent labeled train/calibration/test splits, and reports modality-specific quality, coverage, latency and costs. The text-only 300m benchmark is not evidence about audio or telephony.

## Run paths

The [README quickstart](../README.md#quickstart) uses `make verify` to recompute saved metrics from the tracked data and traces, with no model download or API call. `python3 src/decision_eval.py` is a separate offline workload preflight, not inference. For the recorded zero-shot comparison, the managed runner sent the request text, fixed instructions, and queue descriptions, but no row IDs, labels, or train/calibration examples. Only a complete managed run is scored. The checked-in `metrics.json` is the historical report snapshot; use `make report` to regenerate the report from the saved evidence when dependencies are installed.

For actual CPU inference, install the dependencies once with `make setup` (uses `uv`, Python 3.12, network package downloads). Accept the Gemma terms, then obtain the model through an authenticated model-provider client outside the demo and populate the local Hugging Face cache for `google/embeddinggemma-300m`. For reproduction pin the encoder revision documented in [`deploy/model-identity.json`](../deploy/model-identity.json) and check it against [`deploy/encoder.sha256`](../deploy/encoder.sha256). For instance, with the terms accepted and the model provider’s normal authentication already configured, run `.venv/bin/hf download google/embeddinggemma-300m --revision 57c266a740f537b4dc058e1b0cda161fd15afa75`. Never put provider tokens in commands or Git. `make offline-ready` checks the cached encoder. `make demo` loads the model offline and trains a missing classifier locally (this can take time), without changing the tracked historical benchmark evidence. Keep the resulting model separate from recorded benchmark artifacts; exact local timing depends on hardware. The explicitly metered targets below are historical tools, not part of the no-paid-calls replay.

| Task | Entry point | Outputs / notes |
|---|---|---|
| Data preparation and training | `make data`, `make train`; [`prepare_data.py`](../src/prepare_data.py), [`train.py`](../src/train.py) | CSV splits, local head, predictions and training metadata. See also the [spike notes](../results/spike.md). |
| Local latency | `make bench`; [`bench_latency.py`](../src/bench_latency.py) | Local CPU timings, not hosted timings. |
| Prompted and fallback runs | `make eval`, `make fallback`; [`api_eval.py`](../src/api_eval.py) | API results and usage records; can make metered calls. |
| Managed zero-shot evaluation | [`decision_eval.py`](../src/decision_eval.py) | Offline by default; metered mode is explicitly opt-in, capped and paced. It stops on the first failed or ambiguous call without retrying. |
| Historical tuned baseline | [`tune_flash_lite.py`](../src/tune_flash_lite.py) | Separate supervised tuning and evaluation, not part of training the custom router. |
| Report and claim ledger | [`report.py`](../src/report.py), `make verify` | `make report` reads saved artifacts only; `.venv/bin/python src/report.py --numbers-only` regenerates just the ledger. The standard-library `make verify` requires neither model nor paid calls. |
| Terminal demo and recording | `make demo`, `make record`; [`live_demo.py`](../src/live_demo.py) | The CPU model proposes queues; the terminal pauses for human review on abstention, no managed call. `make record` uses `script(1)` and produces a timing file for `scriptreplay`. |

`make clean` removes only the locally generated classifier pickle. It preserves the checked-in historical benchmark evidence. Full report regeneration can change report outputs; use a disposable clone when comparing regenerated and original results.
