Same 1000 held-out requests (stratified subsample of the BANKING77 test split) for every row.

| System | Accuracy | Macro-F1 | p50 latency | p95 latency | Cost / 1,000 decisions |
|---|---:|---:|---:|---:|---:|
| Gemma decision model (EmbeddingGemma-300m + head), CPU, no abstain | 0.978 | 0.980 | 168 ms | 242 ms | $0.0093 (est.) |
| Gemma decision model + abstain (conf < 0.65) -> Gemini 3.5 Flash-Lite | 0.978 | 0.979 | — | — | $0.0124 (modeled) |
| Gemini 3.5 Flash-Lite, zero-shot | 0.880 | 0.884 | 694 ms | 822 ms | $0.1716 |
| Gemini 3.5 Flash-Lite, few-shot (50 examples) | 0.912 | 0.918 | 710 ms | 848 ms | $0.6051 |
| Gemini 3.8 Flash, zero-shot | 0.907 | 0.918 | 2247 ms | 4221 ms | $0.6460 |
| Gemma 4 26B A4B (hosted, Gemini API), zero-shot | 0.871 | 0.885 | 938 ms | 1136 ms | $0.0000 (free tier) |
| Gemini 3.5 Flash-Lite, supervised fine-tuned on the train split (Vertex AI) | 0.914 | 0.917 | 622 ms | 1122 ms | $0.1342 |
| Gemini Decision 1 (Gemini Developer API) | 0.900 | 0.910 | 262 ms | 410 ms | $0.0422911 (input tokens × list price) |

Cascade end-to-end p50/p95 were not measured. Modeled cost uses the Cloud Run CPU estimate plus the full held-out abstain rate times the mean token-priced Flash-Lite call over all 1,000 zero-shot rows, not only abstentions.

EmbeddingGemma latency was measured locally; its Cloud Run CPU cost is an estimate, not a hosted deployment. Decision 1 latency is serial, client-observed HTTPS excluding pacing; no Vertex AI deployment was tested for Decision 1.

Decision 1 journal: 1000/1000 attempted; 0 recorded errors; $0.0422911 known token-priced input, $0 outstanding reserve. Known CfP spend: $4.01178174 ($3.96949064 in prior project ledgers plus Decision 1 input), against the $20 cap. These are repo records, not a Cloud Billing reconciliation.
