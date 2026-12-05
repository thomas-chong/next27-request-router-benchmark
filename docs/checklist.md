# Build-or-buy routing checklist

Use this before moving a support queue from managed zero-shot routing to an owned model. The [benchmark and cost switching guide](benchmark.md) is an example, not a production guarantee.

- [ ] Define stable queue names, criteria, and an escalation owner. Start with a managed zero-shot question if labeled history is sparse.
- [ ] Collect representative labeled history and independently held-out evaluation data; keep calibration separate from training and testing.
- [ ] Compare managed and owned routes on the same held-out requests. Report accuracy, coverage and retained accuracy separately; check per-queue errors and drift.
- [ ] Select a confidence cutoff on calibration data, then validate it on independent data. Uncertain requests must remain unassigned until a reviewer resolves them; measure review capacity and delay.
- [ ] Estimate managed input-token costs (including each question's instructions and criteria), then measure CPU throughput and latency under realistic load. Separate workload-window costs, idle capacity, and cold-start latency; compare against actual bills when available.
- [ ] Include labeling, human review, engineering, maintenance, and other infrastructure costs before choosing a hosting configuration. Evaluate scale-to-zero versus warm capacity against the service latency objective.
- [ ] Rehearse authenticated serving, failure handling, human escalation and rollback before switching live traffic. Remove temporary warm capacity after rehearsal.
- [ ] Monitor mixed traffic after rollout and revisit the cutoff, cost assumptions and queue definitions when traffic or labels change.

For this repository, run `make verify` to re-check saved numerical evidence, follow the [run paths](benchmark.md#run-paths) for local inference, and use the [rehearsal runbook](../deploy/REHEARSAL.md) for the measured Cloud Run configuration.
