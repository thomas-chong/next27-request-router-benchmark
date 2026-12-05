Same 1000 held-out requests (stratified subsample of the BANKING77 test split) for every row.

| System | Accuracy | Macro-F1 | p50 latency | p95 latency | Cost / 1,000 decisions |
|---|---:|---:|---:|---:|---:|
| Gemma router on Cloud Run CPU (2026-12-01 rehearsal; no abstain scoring) | 0.978 | 0.980 | 238 ms | 328 ms | $0.026 (est., workload window) |
| Gemma decision model (EmbeddingGemma-300m + head), CPU, no abstain (historical local proxy) | 0.978 | 0.980 | 168 ms | 242 ms | $0.0093 (est.) |
| Gemma decision model + abstain (conf < 0.65) -> Gemini 3.5 Flash-Lite (historical fallback experiment; not the live policy) | 0.978 | 0.979 | — | — | $0.0124 (modeled) |
| Gemini 3.5 Flash-Lite, zero-shot (November 2026 baseline) | 0.880 | 0.884 | 694 ms | 822 ms | $0.1716 |
| Gemini 3.5 Flash-Lite, few-shot (50 examples) (November 2026 baseline) | 0.912 | 0.918 | 710 ms | 848 ms | $0.6051 |
| Gemini 3.8 Flash, zero-shot (November 2026 baseline) | 0.907 | 0.918 | 2247 ms | 4221 ms | $0.6460 |
| Gemma 4 26B A4B (hosted, Gemini API), zero-shot (November 2026 baseline) | 0.871 | 0.885 | 938 ms | 1136 ms | $0.0000 (free tier) |
| Gemini 3.5 Flash-Lite, supervised fine-tuned on the train split (Gemini Enterprise Agent Platform) (November 2026 baseline) | 0.914 | 0.917 | 622 ms | 1122 ms | $0.1342 |
| Gemini Decision 1 (Gemini Developer API) | 0.900 | 0.910 | 262 ms | 410 ms | $0.0422911 (input tokens × list price) |

Hosted rehearsal latency is warm client end-to-end; server compute p50/p95 was 182/268 ms (N1-16). Macro-F1 follows from zero queue mismatches against the matched local baseline.

Cascade end-to-end p50/p95 were not measured. Modeled cost uses the Cloud Run CPU estimate plus the full held-out abstain rate times the mean token-priced Flash-Lite call over all 1,000 zero-shot rows, not only abstentions.

The historical local proxy uses local latency and request-based CPU pricing; the hosted estimate uses the observed workload window (N1-19), not the full lifecycle or an invoice. Chat baselines are previous-generation runs from November 2026. Decision 1 latency is serial, client-observed HTTPS excluding pacing; no Gemini Enterprise Agent Platform deployment was tested for Decision 1.

Decision 1 journal: 1000/1000 attempted; 0 recorded errors; $0.0422911 known token-priced input, $0 outstanding reserve. Known router API spend: $3.94650924 ($3.90421814 in the local API ledger plus Decision 1 input). The separate historical Cloud Run workload-window estimate is N1-19; run spend estimate is N1-20 in numbers.md. These are repo records, not a project-wide spend or Cloud Billing reconciliation.
