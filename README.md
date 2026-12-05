# Own your decision model: train, calibrate and serve it

Train a request router with EmbeddingGemma and a small classifier, calibrate when it should ask a human, and learn when serving it on Cloud Run makes more sense than buying a managed decision API.

*Proposed talk for Google Cloud Next '27 (not yet accepted).*

![Six steps: label requests, embed them with EmbeddingGemma, train a classifier head, calibrate confidence and set an abstention threshold, serve on Cloud Run (planned for the talk), then route confident requests to a team or send unsure ones to human review (planned design, not integrated).](docs/images/routing-pipeline.svg)

## What the benchmark shows

![Measured routing accuracy on a 0 to 100 percent scale: 97.8% for the custom router before abstention versus 90.0% for Gemini Decision 1 zero-shot, on the same 1,000 held-out BANKING77 requests. The custom router learned from labeled examples; the managed API got only queue descriptions.](docs/images/matched-accuracy.svg)

## Quickstart

From the repo root with Python 3, inspect the saved results and run the offline benchmark preflight. Neither command needs an API key, a model download, or cloud access.

```sh
cat results/comparison.md
python3 -B src/decision_eval.py
```

The preflight sizes the managed-API workload; it does not rerun inference.

## What this is and isn't

- **A narrow benchmark.** BANKING77 is a public 2020 dataset of short banking queries, grouped here into 10 team queues. This is not a production accuracy claim or a like-for-like training comparison.
- **An abstention mechanism, not a review workflow.** The router can decline to route. In the talk design, unsure requests go to a person; this repo does not integrate a human queue. The separate Flash-Lite fallback experiment did not improve accuracy on the abstained requests.
- **A past CPU rehearsal, not a running service.** The Cloud Run CPU rehearsal was measured and torn down. Serving live in the proposed talk is planned, no GPU result exists, and serving costs are estimates, not bills.

[Benchmark methods, run paths, and caveats](docs/benchmark.md) · [Claims and provenance](numbers.md)

## License

- **Code:** [Apache License 2.0](LICENSE).
- **Data:** the files derived from BANKING77 stay under CC BY 4.0, as [data/NOTICE.md](data/NOTICE.md) says.
- **Exported classifier head:** [models/decision_model.json](models/decision_model.json) stays under the [Gemma Terms of Use](https://ai.google.dev/gemma/terms).
