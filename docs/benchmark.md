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
- **Model:** EmbeddingGemma-300m encodes requests. A multinomial logistic-regression head is trained on the embeddings, with regularization selected by cross-validation on the training split. EmbeddingGemma itself is not fine-tuned. The [exported head](../models/decision_model.json) is subject to the [Gemma Terms of Use](https://ai.google.dev/gemma/terms).
- **Abstention:** Temperature scaling is fitted on the calibration split. The confidence threshold is chosen for retained accuracy on calibration data, not as a guarantee on new data. The router returns `queue`, `confidence`, and `abstain`. At the chosen threshold of 0.65, it routes 98.2% of the full holdout without fallback. Calibration did not lower held-out ECE (0.008 calibrated vs. 0.005 uncalibrated). See the [coverage curve](../results/coverage_curve.svg) and N1-1, N1-2 and N1-6 in the [claim ledger](../numbers.md).
- **What happens when it abstains:** A human-review handoff is the proposed design; this repository has no integrated review workflow. The historical Flash-Lite fallback experiment did not improve accuracy on the abstained subset (N1-9). That fallback is different from the zero-shot Gemini Decision 1 comparison.

## Serving and cost

A one-off **Cloud Run CPU rehearsal was measured**, then the service was deleted. In the matched warm workload, p50/p95 were 238/328 ms end-to-end and 182/268 ms for server compute; queues and abstention flags matched the frozen local baseline. The first post-deploy request is separate and is not a verified scale-from-zero measurement. No GPU run produced results. Serving live for the talk is **planned**, not an ongoing deployment. See N1-16–N1-19 and N1-21 in the [claim ledger](../numbers.md).

The historical local-latency proxy and the hosted rehearsal's workload-window estimate use different configurations and billing models. Neither is billed cost. Managed costs use observed token usage and list prices; managed latency includes the client network path. Decision 1 was measured serially, while other API baselines may use concurrent workers. The tuned Flash-Lite baseline used a different endpoint and shorter prompt; it is not an available endpoint from this repo. See N1-3, N1-5, N1-10, N1-11 and N1-13 in the [claim ledger](../numbers.md).

For a build-versus-buy decision, account for labeling, engineering, maintenance, idle compute, and review costs as well as per-request rates. The ledger's break-even example (N1-14) models variable compute/API costs and a hypothetical fixed premium, not total cost of ownership.

## Run paths

The [README quickstart](../README.md#quickstart) only inspects committed results and runs the standard-library preflight. The preflight reads the held-out rows and local ledger, prints a workload estimate, and exits before credential loading or any network call. For the recorded zero-shot comparison, the managed runner sent the request text, fixed instructions, and queue descriptions, but no row IDs, labels, or train/calibration examples. Only a complete managed run is scored.

For training or regenerating results, start from the repository root. `make setup` uses `uv` and Python 3.12 to install dependencies. Model inference is CPU-only and loads EmbeddingGemma from a pre-populated local Hugging Face cache; accept the model terms before obtaining it. Training also checks available memory. The Make targets below are **not** the API-free quickstart; some can download dependencies, call paid endpoints, or change outputs.

| Task | Entry point | Outputs / notes |
|---|---|---|
| Data preparation and training | `make data`, `make train`; [`prepare_data.py`](../src/prepare_data.py), [`train.py`](../src/train.py) | CSV splits, local head, predictions and training metadata. See also the [spike notes](../results/spike.md). |
| Local latency | `make bench`; [`bench_latency.py`](../src/bench_latency.py) | Local CPU timings, not hosted timings. |
| Prompted and fallback runs | `make eval`, `make fallback`; [`api_eval.py`](../src/api_eval.py) | API results and usage records; can make metered calls. |
| Managed zero-shot evaluation | [`decision_eval.py`](../src/decision_eval.py) | Offline by default; metered mode is explicitly opt-in, capped and paced. It stops on the first failed or ambiguous call without retrying. |
| Historical tuned baseline | [`tune_flash_lite.py`](../src/tune_flash_lite.py) | Separate supervised tuning and evaluation, not part of training the custom router. |
| Report and claim ledger | [`report.py`](../src/report.py) | With dependencies installed, `.venv/bin/python src/report.py --numbers-only` regenerates the ledger from saved results. The `make report` path can run API evaluations. |
| Terminal demo and recording | `make demo`, `make record`; [`live_demo.py`](../src/live_demo.py) | The historical demo uses an API fallback, not a human queue. Both targets can trigger API evaluations. `make record` uses `script(1)` and produces a timing file for `scriptreplay`. |

`make clean` removes derived outputs (including checked-in copies of some of them) but retains raw data, cached embeddings, and API results.
