# Cut support triage costs with Gemini Decision and Gemma

Compare a zero-label managed decision API with an owned EmbeddingGemma classifier on CPU. Set an abstention cutoff for human review, and weigh the cost of serving your own stable queues against paying per decision.

*Proposed talk for Google Cloud Next '27 (not yet accepted).*

**Local demo preview · recorded December 5 (not Cloud Run):** a confident public request routes to a team; an unsure one remains unassigned for human review. The comparison panel is precomputed. Read the [actual terminal recording transcript](results/make_record.log).

![Actual local CPU presenter with a human-review-required decision and the recorded Cloud Run CPU comparison.](docs/images/local-demo.png)

## Cost per 1,000 decisions

| Routing approach | Estimated cost |
|---|---:|
| Gemini 3.5 Flash-Lite zero-shot chat prompt (previous-generation baseline, November 2026) | $0.17 |
| Gemini Decision 1, zero-shot | $0.042 |
| EmbeddingGemma on Cloud Run CPU (December 1, 2026 rehearsal) | About $0.026 |

These are list-price estimates from recorded token usage or the measured CPU workload window, not invoices. Start managed with Decision 1 when labels are scarce; chat prompting is the historical comparison, not the cheapest measured option. Graduate to an owned router when volume and labeled history justify it. One continuously warm 4 vCPU / 16 GiB Cloud Run instance costs about **$270/month**, equivalent to roughly **6.4 million decisions/month** at the measured managed rate. This is compute-only; intermittent traffic, labeling and human review change the choice. Scale-to-zero is possible, but its cold start was not benchmarked (rehearsal process startup was about 47 seconds). See the [cost switching guide](docs/benchmark.md#cost-switching-guide) and [checklist](docs/checklist.md).

**Human handoff:** at confidence cutoff 0.65, 55 of 3,080 held-out requests (1.8%) are left for review; accuracy rises from 97.5% across all requests before abstention to 98.2% on the auto-routed subset. See the [coverage curve](results/coverage_curve.svg).

**Demo availability:** the local CPU demo and saved benchmark evidence are available now. A December 1 Cloud Run CPU rehearsal was measured and torn down; a new private Cloud Run recording is planned. No live service is currently running.

![Two routing paths: zero-label Gemini Decisions API with input-only token billing, and an owned CPU classifier trained on labeled history with a confidence cutoff for routing or human review. Graduate when volume and labeled history justify it.](docs/images/routing-pipeline.svg)

## What the benchmark shows

![Measured routing accuracy on a 0 to 100 percent scale: 97.8% for the custom router before abstention versus 90.0% for Gemini Decision 1 zero-shot, on the same 1,000 held-out BANKING77 requests. The custom router learned from labeled examples; the managed API got only queue descriptions.](docs/images/matched-accuracy.svg)

## Quickstart

From a clean clone with Python 3, recompute the benchmark claims from the saved raw evidence without an API key, model download or cloud access:

```sh
make verify
```

For **actual local CPU routing**, run `make setup` and prepare the pinned EmbeddingGemma-300m cache (revision `57c266a740f537b4dc058e1b0cda161fd15afa75`) as described in the [run guide](docs/benchmark.md#run-paths). The first dependency/model download requires internet and acceptance of the model terms. Allow about 8 GiB of available RAM and, for context, the historical first training run took about 20 minutes for CPU embedding; actual time varies by machine. Then run:

```sh
make offline-ready
make demo
.venv/bin/python ui/server.py  # open http://localhost:8751
```

The web UI loads the locally trained head in its own process and shows routing, human review and a precomputed comparison panel. A fixture-only private Cloud Run presenter mode is implemented and tested offline; real hosted verification remains pending (see the [run guide](docs/benchmark.md#run-paths)).

The demo trains a local classifier if the head is missing, and routes confident examples or leaves them for human review. Neither the verification nor the routing demo issues a paid model call. Managed API and prior Cloud Run timing figures are recomputed from pre-recorded evidence, not newly measured offline. `make verify` re-checks committed BANKING77 traces and arithmetic; list prices and model documentation are external inputs, not dataset measurements. A fresh CPU retraining on December 5 reproduced all 3,080 held-out predictions and the abstention CSV byte-for-byte in the recorded environment ([receipt](results/reproduction-2026-12-05/manifest.json), N1-23). This is not a guarantee across hardware or dependencies. To rerun and retain fresh predictions separately, use `make reproduce-predictions` in the [run guide](docs/benchmark.md#run-paths).

## What runs today / what is planned for April

- **A narrow benchmark.** BANKING77 is a public 2020 dataset of short banking queries, grouped here into 10 team queues. This is not a production accuracy claim or a like-for-like training comparison.
- **Human handoff, not automated fallback.** An abstention leaves the final queue unassigned for a person to review. The local demo calls no managed model. There is no external human ticket-queue integration; the saved Flash-Lite fallback experiment is historical only.
- **A past CPU rehearsal, not a running service.** The December 1 Cloud Run CPU rehearsal was measured and torn down. Serving live for April is planned, no GPU result exists, and serving costs are estimates, not bills. The [rehearsal runbook](deploy/REHEARSAL.md) is the supported deployment path; the older 2 vCPU proxy configuration is legacy. For the April stage only, a warm instance may avoid startup delay; return to zero or delete immediately after.
- **Text today, voice planned for April.** No call-triage accuracy, latency or cost figures are claimed.

[Benchmark methods, run paths, and caveats](docs/benchmark.md) · [Claims and provenance](numbers.md)

## License

- **Code:** [Apache License 2.0](LICENSE).
- **Data:** the files derived from BANKING77 stay under CC BY 4.0, as [data/NOTICE.md](data/NOTICE.md) says.
- **Model:** [models/decision_model.json](models/decision_model.json) records the head's metadata. Locally generated classifier artifacts and the EmbeddingGemma v1 weights remain subject to the [Gemma Terms of Use](https://ai.google.dev/gemma/terms).
