#!/usr/bin/env python3
"""Every number about Nemotron 3.5 Decision on the 1,000 tickets, recomputed from runs/*.jsonl. Writes runs/summary.json.

    python3 bench/nd_report.py
"""
import json
import statistics as st
from pathlib import Path

HERE = Path(__file__).parent
RUNS = HERE.parent / 'runs'
OTHER = HERE.parent / 'runs' / 'other'   # copies of the earlier article's runs (see README), so this repository is self-contained
FIELDS = ['category', 'priority', 'language']
AMBIGUOUS = ['norway', 'norwegen', 'norwegii', 'e-mail', 'email']   # same rule as the small-language-models article (bench/report.py)
MAIN = {t['id']: t for t in (json.loads(l) for l in (HERE / 'tickets.jsonl').read_text().splitlines())}
HOLD = {t['id']: t for t in (json.loads(l) for l in (HERE / 'holdout.jsonl').read_text().splitlines())}
TICKETS = {**MAIN, **HOLD}
CLEAR = {i for i, t in MAIN.items() if not any(a in t['text'].lower() for a in AMBIGUOUS)}
pct = lambda a, b: round(100 * a / b, 1) if b else 0.0
q = lambda xs, p: sorted(xs)[max(0, int(p * len(xs)) - 1)]


def load(path):
    return [json.loads(l) for l in path.read_text().splitlines()]


def summarize(rows):
    ok = {f: 0 for f in FIELDS}
    all3 = clear3 = 0
    by_lang = {}
    traps = [0, 0]
    for r in rows:
        t = TICKETS[r['id']]
        hit = {f: r['answers'][f]['choice'] == t['expected'][f] for f in FIELDS}
        for f in FIELDS:
            ok[f] += hit[f]
        a = all(hit.values())
        all3 += a
        clear3 += a and r['id'] in CLEAR
        lang = by_lang.setdefault(t['expected']['language'], [0, 0])
        lang[0] += a
        lang[1] += 1
        if t['trap']:
            traps[0] += a
            traps[1] += 1
    n = len(rows)
    secs = [r['seconds'] * 1000 for r in rows]
    return {'tickets': n, 'field_pct': {f: pct(ok[f], n) for f in FIELDS}, 'all3_pct': pct(all3, n), 'all3_clear_pct': pct(clear3, len(CLEAR)),
            'clear_tickets': len(CLEAR), 'by_language_all3_pct': {k: pct(*v) for k, v in sorted(by_lang.items())}, 'traps_all3': f'{traps[0]}/{traps[1]}',
            'median_ms': round(st.median(secs), 1), 'p95_ms': round(q(secs, .95), 1), 'p99_ms': round(q(secs, .99), 1), 'max_ms': round(max(secs), 1)}


def calibration(rows, field, bins=10):
    """Reliability: share of correct answers per confidence bin, and the expected calibration error."""
    pts = [(r['answers'][field]['confidence'], r['answers'][field]['choice'] == TICKETS[r['id']]['expected'][field]) for r in rows]
    out = []
    ece = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        sel = [(c, ok) for c, ok in pts if lo <= c < hi or (b == bins - 1 and c == 1.0)]
        if sel:
            acc = sum(ok for _, ok in sel) / len(sel)
            conf = sum(c for c, _ in sel) / len(sel)
            ece += len(sel) / len(pts) * abs(acc - conf)
            out.append({'bin': f'{lo:.1f}-{hi:.1f}', 'n': len(sel), 'mean_confidence': round(conf, 3), 'accuracy': round(acc, 3)})
    return {'ece': round(ece, 4), 'bins': out}


def other_models():
    res = {}
    for label in ['cloud-haiku55', 'mac-llama3b-constrained', 'mac-llama1b-constrained', 'mac-qwen15b-constrained', 'mac-afm-constrained']:
        p = OTHER / f'{label}.jsonl'
        if not p.exists():
            continue
        rows = load(p)
        n = len(rows)
        res[label] = {'tickets': n, 'all3_pct': pct(sum(all(r['fields'][f] for f in FIELDS) for r in rows), n),
                      'field_pct': {f: pct(sum(r['fields'][f] for r in rows), n) for f in FIELDS}}
    return res


def main():
    out = {'runs': {}, 'calibration': {}, 'other_models': other_models()}
    for p in sorted(RUNS.glob('*.jsonl')):
        label = p.stem
        rows = load(p)
        out['runs'][label] = summarize(rows)
        meta = p.with_suffix('.meta.json')
        if meta.exists():
            out['runs'][label].update({k: v for k, v in json.load(open(meta)).items() if k in ('layout', 'concurrency', 'wall_s', 'tickets_per_s')})
    for label in ('nvfp4-default-c1', 'bf16-default-c1'):
        if (RUNS / f'{label}.jsonl').exists():
            rows = load(RUNS / f'{label}.jsonl')
            out['calibration'][label] = {f: calibration(rows, f) for f in FIELDS}
    # determinism: the same request twice
    a, b = RUNS / 'nvfp4-default-c1.jsonl', RUNS / 'nvfp4-default-c1-repeat.jsonl'
    if a.exists() and b.exists():
        ra, rb = load(a), load(b)
        same = sum(all(x['answers'][f]['choice'] == y['answers'][f]['choice'] for f in FIELDS) for x, y in zip(ra, rb))
        drift = max(abs(x['answers'][f]['probabilities'][k] - y['answers'][f]['probabilities'][k]) for x, y in zip(ra, rb) for f in FIELDS for k in x['answers'][f]['probabilities'])
        out['determinism_nvfp4_default'] = {'tickets': len(ra), 'same_choices': same, 'max_probability_drift': round(drift, 6)}
    # layouts: does throughput mode change the answers?
    c = RUNS / 'nvfp4-throughput-c1.jsonl'
    if a.exists() and c.exists():
        ra, rc = load(a), load(c)
        out['layout_diff_nvfp4'] = {'tickets': len(ra), 'tickets_with_a_different_choice': sum(any(x['answers'][f]['choice'] != y['answers'][f]['choice'] for f in FIELDS) for x, y in zip(ra, rc))}
    # checkpoint: BF16 against NVFP4
    d = RUNS / 'bf16-default-c1.jsonl'
    if a.exists() and d.exists():
        ra, rd = load(a), load(d)
        out['checkpoint_diff'] = {'tickets': len(ra), 'tickets_with_a_different_choice': sum(any(x['answers'][f]['choice'] != y['answers'][f]['choice'] for f in FIELDS) for x, y in zip(ra, rd))}
    out['escalation'] = {}
    for label in ('nvfp4-default-c1', 'bf16-default-c1'):
        rows = load(RUNS / f'{label}.jsonl')
        pts = [(min(r['answers'][f]['confidence'] for f in FIELDS), all(r['answers'][f]['choice'] == TICKETS[r['id']]['expected'][f] for f in FIELDS)) for r in rows]
        curve = []
        for t in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99):
            kept = [ok for c, ok in pts if c >= t]
            curve.append({'threshold': t, 'handled': len(kept), 'handled_pct': pct(len(kept), len(pts)), 'handled_correct_pct': pct(sum(kept), len(kept)), 'escalated': len(pts) - len(kept),
                          'escalated_wrong': sum(1 for c, ok in pts if c < t and not ok)})
        out['escalation'][label] = {'wrong_total': sum(1 for _, ok in pts if not ok), 'curve': curve}
    # threshold chosen on the first 500 tickets, applied to the other 500, and to the 60-ticket holdout
    out['escalation_split'] = {}
    for ck in ('nvfp4', 'bf16'):
        rows = load(RUNS / f'{ck}-default-c1.jsonl')
        pts = [(r['id'], min(r['answers'][f]['confidence'] for f in FIELDS), all(r['answers'][f]['choice'] == TICKETS[r['id']]['expected'][f] for f in FIELDS)) for r in rows]
        first, second = pts[:500], pts[500:]
        cands = [round(x / 100, 2) for x in range(50, 100)]
        # the lowest threshold at which everything the model keeps from the first half is right
        thr = next(t for t in cands if all(ok for _, c, ok in first if c >= t))
        k2 = [ok for _, c, ok in second if c >= thr]
        hold = load(RUNS / f'{ck}-holdout-default.jsonl')
        hp = [(min(r['answers'][f]['confidence'] for f in FIELDS), all(r['answers'][f]['choice'] == TICKETS[r['id']]['expected'][f] for f in FIELDS)) for r in hold]
        kh = [ok for c, ok in hp if c >= thr]
        out['escalation_split'][ck] = {'threshold_from_first_half': thr, 'second_half_handled': len(k2), 'second_half_handled_correct': sum(k2), 'second_half_wrong_total': sum(1 for _, _, ok in second if not ok),
                                       'holdout_handled': len(kh), 'holdout_handled_correct': sum(kh), 'holdout_wrong_total': sum(1 for _, ok in hp if not ok)}
    # latency probes
    out['latency'] = {ck: json.load(open(RUNS / f'latency-{ck}.json')) for ck in ('nvfp4', 'bf16') if (RUNS / f'latency-{ck}.json').exists()}
    out['weights_gb'] = {'nvfp4': 7.09, 'bf16': 17.0}   # from the model cards
    out['spark_bandwidth_gb_s'] = 273                    # NVIDIA DGX Spark hardware overview
    out['floor_ms'] = {'nvfp4': round(7.09 / 273 * 1000, 1), 'bf16': round(17.0 / 273 * 1000, 1), 'bandwidth_needed_for_18ms_gb_s': round(7.09 / 0.018)}
    h = other_models().get('cloud-haiku55')
    cost = sum(json.loads(l)['cost_usd'] for l in (OTHER / 'cloud-haiku55.jsonl').read_text().splitlines())
    out['haiku_cost_usd_per_1000'] = round(cost, 4)
    (RUNS / 'summary.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1)[:6000])


if __name__ == '__main__':
    main()
