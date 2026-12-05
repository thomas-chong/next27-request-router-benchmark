"""Verify submitted text-routing measurements from frozen local evidence (stdlib only)."""
import csv
import hashlib
import json
import math
from decimal import Decimal
from pathlib import Path

from config import PRICE_SOURCE, PRICES
from decision_eval import MAX_INPUT, MAX_REQUEST_USD, RATE, parse_usage, payload, protocol_sha256

ROOT = Path(__file__).resolve().parent.parent


def require(condition, description):
    if not condition:
        raise ValueError(description)


def quantile(values, q):
    values = sorted(values)
    i = (len(values) - 1) * q
    a, b = math.floor(i), math.ceil(i)
    return values[a] + (values[b] - values[a]) * (i - a)


def ece(confidence, correct):
    bins = [[] for _ in range(10)]
    for p, c in zip(confidence, correct):
        require(math.isfinite(p) and 0 <= p <= 1, 'invalid confidence')
        bins[min(int(p * 10), 9)].append(c - p)
    return sum(abs(sum(bucket)) for bucket in bins) / len(confidence)


REPRODUCTION_RECEIPT = 'results/reproduction-2026-12-05'


def verify_reproduction(root):
    # The dated receipt is from a real fresh CPU retraining run. Its prediction
    # and abstention CSVs were identical to the frozen files, so the repo stores
    # only the receipt rather than duplicate copies of those two CSVs.
    from reproduce_predictions import INPUTS, HISTORICAL, OUTPUTS
    path = root / REPRODUCTION_RECEIPT
    manifest = json.loads((path / 'manifest.json').read_text())
    comparison = json.loads((path / 'comparison.json').read_text())
    require(set(manifest['input_sha256']) == {*INPUTS, HISTORICAL}, 'reproduction input set')
    require(set(manifest['output_sha256']) == {*OUTPUTS, 'comparison.json'}, 'reproduction output set')
    for name in (*INPUTS, HISTORICAL):
        require(hashlib.sha256((root / name).read_bytes()).hexdigest() == manifest['input_sha256'][name], 'reproduction input digest')
    for name in (*OUTPUTS, 'comparison.json'):
        artifact = root / 'results' / name if name in ('predictions_gemma.csv', 'abstained_ids.csv') else path / name
        require(hashlib.sha256(artifact.read_bytes()).hexdigest() == manifest['output_sha256'][name], 'reproduction output digest')
    require(manifest['encoder_revision'] == json.loads((root / 'deploy/model-identity.json').read_text())['encoder_revision'], 'reproduction revision')
    require(comparison == {'rows': 3080, 'mismatched_rows_by_field': {'pred_queue': 0, 'confidence': 0, 'abstain': 0}, 'max_absolute_confidence_delta': '0'}, 'reproduction parity')
    return comparison


def verify(root=ROOT):
    def rows(path):
        with (root / path).open() as f:
            return list(csv.DictReader(f))

    def journal(path):
        return [json.loads(line) for line in (root / path).read_text().splitlines()]

    def obj(path):
        return json.loads((root / path).read_text())

    def cohort(records, ids):
        by_id = {int(r['row_id']): r for r in records}
        require(len(by_id) == len(records) and set(by_id) == set(ids), 'cohort mismatch')
        return by_id

    train, calib, held = (rows(f'data/{name}.csv') for name in ('train', 'calib', 'heldout'))
    require(tuple(map(len, (train, calib, held))) == (8002, 2001, 3080), 'split sizes')
    queues = {r['queue'] for r in held}
    require(len(queues) == 10 and {r['queue'] for r in train} == queues == {r['queue'] for r in calib}, 'queue count')
    gold = {int(r['row_id']): r['queue'] for r in held}
    matched = {int(r['row_id']) for r in held if r['in_api_subsample'] == 'True'}
    require(len(gold) == 3080 and len(matched) == 1000, 'matched denominator')
    print('BANKING77: 10 queues; train=8002 calibration=2001 held-out=3080 matched=1000')

    info = obj('results/train_info.json')
    model = obj('models/decision_model.json')
    threshold = info['threshold']
    require(threshold == model['threshold'] == 0.65 and info['temperature'] == model['temperature'], 'threshold/temperature metadata')
    require(info['rows'] == {'train': 8002, 'calib': 2001, 'heldout': 3080}, 'training metadata counts')
    pred = cohort(rows('results/predictions_gemma.csv'), gold)
    conf, raw, correct, kept = [], [], [], []
    for i, r in pred.items():
        p = float(r['confidence'])
        probs = {q: float(r['p_' + q]) for q in queues}
        require(all(0 <= v <= 1 for v in probs.values()) and abs(sum(probs.values()) - 1) < 0.00001, 'invalid probability vector')
        require(r['true_queue'] == gold[i] and p == max(probs.values()) == probs[r['pred_queue']], 'top-label probability or label mismatch')
        require((p < threshold) == (r['abstain'] == 'True'), 'abstention mismatch')
        conf.append(p)
        raw.append(float(r['confidence_uncalibrated']))
        correct.append(r['pred_queue'] == gold[i])
        if p >= threshold:
            kept.append(correct[-1])
    abstained = set(gold) - {i for i, r in pred.items() if r['abstain'] == 'False'}
    require({int(r['row_id']) for r in rows('results/abstained_ids.csv')} == abstained, 'abstained IDs')
    require(len(abstained) == 55 and len(kept) == 3025, 'handoff denominator')
    require(round(sum(correct)/len(correct)*100, 1) == 97.5 and round(sum(kept)/len(kept)*100, 1) == 98.2, 'held-out accuracy')
    require(round(ece(conf, correct), 3) == .008 and round(ece(raw, correct), 3) == .005, 'held-out ECE')
    curve = [r for r in rows('results/coverage_curve.csv') if float(r['threshold']) == threshold]
    require(len(curve) == 1 and math.isclose(float(curve[0]['coverage']), len(kept)/len(gold)) and math.isclose(float(curve[0]['accuracy_kept']), sum(kept)/len(kept)), 'coverage curve mismatch')
    require(round(ece([float(pred[i]['confidence']) for i in matched], [pred[i]['pred_queue'] == gold[i] for i in matched]), 3) == .008, 'local matched ECE')
    print(f'Gemma threshold {threshold}: {len(abstained)}/3080 review ({len(abstained)/3080:.1%}); accuracy {sum(correct)/3080:.1%} -> {sum(kept)/len(kept):.1%}; ECE {ece(conf, correct):.3f} vs raw {ece(raw, correct):.3f} (not improved)')
    print('Calibration split: threshold and temperature from training metadata; calibration predictions not retained, so held-out ECE is independently recomputed, not calibration fitting.')

    events = journal('results/api/gemini_decision_1.jsonl')
    start, end = events[0], events[-1]
    require(start['event'] == 'start' and start['model'] == 'gemini-decision-1' and start['requests'] == 1000, 'Decision start')
    workload = [(int(r['row_id']), payload(r['text'])) for r in held if r['in_api_subsample'] == 'True']
    require(start['protocol_sha256'] == protocol_sha256(workload), 'Decision protocol hash')
    require([r['row_id'] for r in events[2:-1:2]] == [i for i, _ in workload], 'Decision serial order')
    require(end['event'] == 'complete' and end['completed'] == 1000 and len(events) == 2002, 'Decision completeness')
    decisions = cohort(events[2:-1:2], matched)
    for reserve, result in zip(events[1:-1:2], events[2:-1:2]):
        require(reserve['event'] == 'reserve' and result['event'] == 'result' and reserve['row_id'] == result['row_id'], 'Decision journal order')
        require(Decimal(reserve['usd']) == MAX_REQUEST_USD and type(result['input_tokens']) is int and 0 < result['input_tokens'] <= MAX_INPUT and result['pred_queue'] in queues, 'Decision invalid result')
        require(math.isfinite(result['latency_s']) and result['latency_s'] >= 0, 'Decision latency')
    ds = list(decisions.values())
    dc = [r['pred_queue'] == gold[r['row_id']] for r in ds]
    d_ece = ece([r['confidence'] for r in ds], dc)
    d_latency = [r['latency_s'] * 1000 for r in ds]
    tokens = sum(r['input_tokens'] for r in ds)
    decision_cost = tokens * RATE
    require(tokens == 422911 and decision_cost == Decimal(end['priced_input_usd']) == Decimal('.0422911'), 'Decision input price')
    require(sum(dc) == 900 and round(d_ece, 3) == .027 and [round(quantile(d_latency, q)) for q in (.5, .95)] == [262, 410], 'Decision accuracy/ECE/latency')
    # The writer validates zero output usage before recording a result; the journal does not retain that field.
    require(parse_usage({'usage': {'total_input_tokens': 1, 'total_output_tokens': 0, 'total_tokens': 1}}) == 1, 'zero output contract')
    print(f'Decision 1: {sum(dc)}/1000 correct; ECE {d_ece:.3f}; 262/410 ms serial; {tokens} input tokens x $0.10/M = ${decision_cost}/1000; zero output enforced at ingestion, not separately stored')

    flash = cohort(journal('results/api/flash_lite_zero.jsonl'), matched)
    price = PRICES['gemini-3.5-flash-lite']
    require(all(r['true_queue'] == gold[i] and r['model'] == 'gemini-3.5-flash-lite' for i, r in flash.items()), 'Flash labels/model')
    flash_cost = sum(Decimal(r['input_tokens']) * Decimal(str(price['input'])) + Decimal(r['output_tokens']) * Decimal(str(price['output'])) for r in flash.values()) / 1_000_000
    require(sum(r['pred_queue'] == gold[i] for i, r in flash.items()) == 880 and round(quantile([r['latency_s'] * 1000 for r in flash.values()], .5)) == 694 and round(flash_cost, 4) == Decimal('.1716'), 'Flash comparison')
    print(f'Historical Flash-Lite: 880/1000 correct; 694 ms median; ${flash_cost:.4f}/1000 ({PRICE_SOURCE}); not live handoff')

    base = 'results/cloudrun-cpu-2026-12-01/'
    trace, summary, cost = journal(base+'requests.jsonl'), obj(base+'summary.json'), obj(base+'cost-estimate.json')
    warm = cohort([r for r in trace if r['phase'] == 'warm'], matched)
    require(len(trace) == 1006 and sum(r['phase'] == 'warmup' for r in trace) == 5 and trace[0]['phase'] == 'cold', 'trace phases')
    require(summary['complete'] and summary['warm_completed'] == 1000 and summary['warmups'] == 5, 'trace completeness')
    for path, key in [('data/heldout.csv', 'heldout_sha256'), ('results/predictions_gemma.csv', 'baseline_sha256')]:
        require(hashlib.sha256((root/path).read_bytes()).hexdigest() == summary[key], 'frozen trace source hash')
    for i, r in warm.items():
        require(r['device'] == 'cpu' and r['accelerator'] is None and r['threads'] == 4 and r['gold_queue'] == gold[i], 'CPU trace provenance')
        require(r['queue'] == pred[i]['pred_queue'] == r['baseline_queue'] and r['abstain'] == (pred[i]['abstain'] == 'True') == r['baseline_abstain'], 'local parity')
    require(sum(r['queue'] == gold[i] for i, r in warm.items()) == 978, 'Cloud Run accuracy')
    warm_kept = [r for r in warm.values() if not r['abstain']]
    require(len(warm_kept) == 985 and round(sum(r['queue'] == r['gold_queue'] for r in warm_kept)/len(warm_kept), 3) == .984, 'Cloud Run coverage')
    require(summary['baseline_queue_mismatches'] == summary['baseline_abstain_mismatches'] == 0, 'trace summary mismatch')
    for field, expected in [('latency_ms', [182, 268]), ('e2e_ms', [238, 328])]:
        require([round(quantile([r[field] for r in warm.values()], q)) for q in (.5, .95)] == expected, 'Cloud Run latency')
    require((cost['vcpu'], cost['gib'], cost['billing_mode']) == (4, 16, 'instance-based'), 'instance configuration')
    rate = Decimal(cost['list_usd_per_instance_second_approx'])
    window = Decimal(str(summary['wall_elapsed_s'])) * rate
    month = rate * 730 * 3600
    equality = month / decision_cost * 1000
    require(round(window, 3) == Decimal('.026') and round(month, 2) == Decimal('273.31') and round(equality/1_000_000, 2) == Decimal('6.46'), 'Cloud Run cost calculation')
    print(f'Cloud Run 2026-12-01: 978/1000 correct, zero local queue/abstention mismatches; warm 182/268 ms compute, 238/328 ms e2e; ${window:.5f}/1000 list estimate (wall window from summary, not invoice)')
    print(f'Always-warm 4 vCPU/16 GiB: ${rate}/s x 730h = ${month:.2f}/month; price equality ~{equality/1_000_000:.2f}M/month before fixed/other costs; scale-to-zero removes idle instance spend but adds cold start.')
    replay = verify_reproduction(root)
    print(f'Fresh CPU retraining receipt: {replay["rows"]} rows, 0 queue/confidence/abstain differences; both prediction and abstention CSV hashes match frozen outputs (one environment).')
    print('PASS: checked-in submitted text measurements. Release date 2026-11-11 is documentation provenance, not a trace measurement; audio remains planned.')


if __name__ == '__main__':
    verify()
