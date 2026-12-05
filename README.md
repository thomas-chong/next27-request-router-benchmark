# Cut support triage costs with Gemini Decision and Gemma

Compare a zero-label managed decision API with an owned EmbeddingGemma classifier on CPU. Set an abstention cutoff for human review, and weigh the cost of serving your own stable queues against paying per decision.

*Proposed talk for Google Cloud Next '27 (not yet accepted).*

**Cost guide:** the recorded zero-shot Gemini Decision 1 run costs about **$0.0423 per 1,000 decisions** at list rates. One continuously warm 4 vCPU / 16 GiB Cloud Run instance costs about **$270/month**, equivalent to roughly **6.4 million decisions/month** at that managed rate (N1-13 and N1-22 in [numbers.md](numbers.md)). This is a compute-only comparison; intermittent traffic, labeling, and human review change the choice. The router can scale to zero with no minimum instance requirement.

**Demo video:** a new private Cloud Run recording is planned. The local CPU demo and saved benchmark evidence are available now; the earlier hosted CPU rehearsal was measured and torn down.

![Six steps: label requests, embed them with EmbeddingGemma, train a classifier head, calibrate confidence and set an abstention threshold, serve on Cloud Run (planned for the talk), then route confident requests to a team or present unsure ones for human review (local handoff; no external queue integration).](docs/images/routing-pipeline.svg)

## What the benchmark shows

![Measured routing accuracy on a 0 to 100 percent scale: 97.8% for the custom router before abstention versus 90.0% for Gemini Decision 1 zero-shot, on the same 1,000 held-out BANKING77 requests. The custom router learned from labeled examples; the managed API got only queue descriptions.](docs/images/matched-accuracy.svg)

## Quickstart

From a clean clone with Python 3, recompute the benchmark claims from the saved raw evidence without an API key, model download or cloud access:

```sh
make verify
```

For **actual local CPU routing**, prepare Python 3.12 dependencies and the EmbeddingGemma-300m cache as described in the [run guide](docs/benchmark.md#run-paths) (the first dependency/model download may require internet and acceptance of the model terms). Then run:

```sh
make offline-ready
make demo
```

The demo trains a local classifier if the head is missing, and routes confident examples or leaves them for human review. Neither the verification nor the routing demo issues a paid model call. Managed API and prior Cloud Run timing figures are recomputed from pre-recorded evidence, not newly measured offline.

## What runs today / what is planned for April

- **A narrow benchmark.** BANKING77 is a public 2020 dataset of short banking queries, grouped here into 10 team queues. This is not a production accuracy claim or a like-for-like training comparison.
- **Human handoff, not automated fallback.** An abstention leaves the final queue unassigned for a person to review. The local demo calls no managed model. There is no external human ticket-queue integration; the saved Flash-Lite fallback experiment is historical only.
- **A past CPU rehearsal, not a running service.** The Cloud Run CPU rehearsal was measured and torn down. Serving live for April is planned, no GPU result exists, and serving costs are estimates, not bills. See the [cost switching guide](docs/benchmark.md#cost-switching-guide).
- **Text today, voice planned for April.** No call-triage accuracy, latency or cost figures are claimed.

[Benchmark methods, run paths, and caveats](docs/benchmark.md) · [Claims and provenance](numbers.md)

## License

- **Code:** [Apache License 2.0](LICENSE).
- **Data:** the files derived from BANKING77 stay under CC BY 4.0, as [data/NOTICE.md](data/NOTICE.md) says.
- **Model:** [models/decision_model.json](models/decision_model.json) records the head's metadata. Locally generated classifier artifacts and the EmbeddingGemma v1 weights remain subject to the [Gemma Terms of Use](https://ai.google.dev/gemma/terms).
