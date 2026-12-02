"""Analyze the AdaScale head-to-head KAIST study (no fitting or selection).

Same conventions as analyze_long_kaist: sequence-macro causal person AP from
saved exact COCO scores, completion-weighted service, source-weighted drops,
two energy denominators, paired-sequence bootstrap (1,000 resamples).
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import numpy as np
from experiments.analyze_long_kaist import aggregate_cases, paired_bootstrap, sha, write_csv

POLICIES = ['fixed:576', 'fixed:640', 'guarded', 'adascale']
FAMILY = {'yolo26n_ms': 'YOLO26n', 'fasterrcnn': 'Faster R-CNN', 'retinanet': 'RetinaNet'}


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--raw', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--training', type=Path, nargs='*', default=[], help='training.json per family')
    p.add_argument('--overhead', type=Path, help='benchmark_adascale_overhead output')
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    root = a.raw / 'runs'
    plan = json.loads((a.raw / 'plan.json').read_text())
    complete = json.loads((root / 'COMPLETED.json').read_text())
    entries = json.loads((root / 'summary.json').read_text())
    if Counter(tuple(sorted(j.items())) for j in plan['jobs']) != Counter(tuple(sorted(e['job'].items())) for e in entries):
        raise ValueError('job matrix mismatch')
    inventory = {s['sequence']: s for s in plan['sequences']}
    engines = {}
    for model in plan['models']:
        config = json.loads(Path(model['engine']).read_text()); gate = json.loads(Path(model['validation']).read_text())
        gate_hash = gate.get('engine_sha256', gate.get('engine', {}).get('engine_sha256'))
        if not gate['passed'] or gate_hash != config['engine_sha256']:
            raise ValueError('engine/gate mismatch')
        engines[model['name']] = config['engine_sha256']
    from experiments.streaming import align_predictions
    records, groups, index = [], defaultdict(list), []
    for entry in entries:
        job = entry['job']; path = root / entry['result']; raw = json.loads(path.read_text())
        scored = json.loads((root / entry['scores_file']).read_text())
        s = inventory[job['sequence']]; manifest = json.loads(Path(s['manifest']).read_text()); frames = manifest['frames']
        rows = raw['rows']
        if sha(path) != scored['provenance']['result_sha256'] or raw['manifest_sha256'] != s['manifest_sha256']:
            raise ValueError('score/result/manifest mismatch')
        if raw['detector_metadata']['engine_sha256'] != engines[job['model']]:
            raise ValueError('measured engine mismatch')
        if raw['processed_frames'] + raw['dropped_frames'] != len(frames) or raw['power_errors']:
            raise ValueError('frame accounting or power error')
        aligned = align_predictions(frames, rows)
        ages = [r['output_age_ms'] for r in rows]; service = [r['service_ms'] for r in rows]
        causal = scored['causal_time_aligned']; family = job['model'].replace('_adascale', '')
        record = dict(model=family, policy=job['policy'], condition=job['condition'], sequence=job['sequence'],
                      environment=s['environment'], source_frames=len(frames), processed_frames=len(rows),
                      dropped_frames=raw['dropped_frames'], initial_unavailable_frames=len(frames) - len(aligned),
                      AP_causal=causal['AP'], AP50_causal=causal['AP50'], AP_small_causal=causal['AP_small'],
                      person_recall50_conf25=causal['person_recall_iou50_conf25'], AP_missing_empty=scored['overall']['AP'],
                      mean_service_ms=float(np.mean(service)), p95_service_ms=float(np.percentile(service, 95)),
                      mean_detector_ms=float(np.mean([r['detector_ms'] for r in rows])),
                      mean_controller_ms=raw['summary']['controller_ms']['mean'],
                      mean_completion_age_ms=float(np.mean(ages)), p95_completion_age_ms=float(np.percentile(ages, 95)),
                      budget_misses=sum(x > plan['budget_ms'] for x in service),
                      named_rail_J=raw['summary']['energy']['named_rail_sum_joules'],
                      mean_resolution=float(np.mean([r['resolution'] for r in rows])),
                      resolution_mix={str(k): v for k, v in sorted(Counter(r['resolution'] for r in rows).items())},
                      switches=sum(r['switched'] for r in rows))
        records.append(record)
        for env in ['all', s['environment']]:
            groups[(family, job['policy'], env)].append(record)
        index.append(dict(result=str(path), sha256=sha(path)))
    if complete['jobs'] != len(records):
        raise ValueError('completion mismatch')
    summary = []
    for (model, policy, env), cases in sorted(groups.items()):
        mix = Counter()
        for c in cases:
            mix.update({k: v for k, v in c['resolution_mix'].items()})
        total = sum(mix.values())
        summary.append(dict(model=model, policy=policy, environment=env, **aggregate_cases(cases),
                            mean_resolution=sum(int(k) * v for k, v in mix.items()) / total,
                            resolution_share={k: v / total for k, v in sorted(mix.items())},
                            mean_detector_ms=sum(c['mean_detector_ms'] * c['processed_frames'] for c in cases) / sum(c['processed_frames'] for c in cases)))
    paired = []
    for model in FAMILY:
        for policy, reference in [('adascale', 'fixed:576'), ('adascale', 'fixed:640'), ('adascale', 'guarded'),
                                  ('guarded', 'fixed:576'), ('fixed:640', 'fixed:576')]:
            paired.append(dict(model=model, policy=policy, reference=reference,
                               **paired_bootstrap(groups[(model, policy, 'all')], groups[(model, reference, 'all')])))
    write_csv(a.output / 'cases.csv', [{k: (json.dumps(v) if isinstance(v, dict) else v) for k, v in r.items()} for r in records])
    write_csv(a.output / 'summary.csv', [{k: (json.dumps(v) if isinstance(v, dict) else v) for k, v in r.items()} for r in summary])
    write_csv(a.output / 'paired.csv', paired)
    (a.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    (a.output / 'paired.json').write_text(json.dumps(paired, indent=2) + '\n')
    (a.output / 'raw_index.json').write_text(json.dumps(index, indent=2) + '\n')
    training = [json.loads(t.read_text()) for t in a.training]
    overhead = json.loads(a.overhead.read_text()) if a.overhead else None
    if training:
        (a.output / 'training.json').write_text(json.dumps([{k: t[k] for k in ['family', 'label_distribution', 'no_foreground_images', 'selected', 'weights_sha256', 'regressor_sha256', 'adaptations']} for t in training], indent=2) + '\n')
    if overhead:
        (a.output / 'overhead.json').write_text(json.dumps(overhead, indent=2) + '\n')
    (a.output / 'validation.json').write_text(json.dumps(dict(
        created_utc=datetime.now(timezone.utc).isoformat(), verified_cases=len(records), **complete,
        engine_gates_passed=True, bootstrap='1,000 paired-sequence resamples, seed 20261119',
        accuracy_aggregation='equal-weight sequence macro of exact pycocotools causal AP',
        kaist_fitting=False), indent=2) + '\n')
    report(a.output, summary, paired, training, overhead)
    print('Analysis complete:', a.output, flush=True)


def report(output, summary, paired, training, overhead):
    cell = {(r['model'], r['policy'], r['environment']): r for r in summary}
    lines = ['# AdaScale head-to-head on KAIST (Jetson AGX Orin)', '',
             'Re-implementation of AdaScale (Chin et al., SysML 2019) on the three frozen M3FD detectors, compared in one session '
             'with fixed 576, fixed 640 and the guarded controller on six full KAIST sequences (20 Hz replay, 100 ms budget, '
             'threads 4->1->4). One run per case. AP is the sequence-macro causal person AP.', '',
             '| Model | Policy | AP % | Day AP % | Night AP % | Mean px | Service ms | Detector ms | Drops % | J/source | J/completed | Switches |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for model in FAMILY:
        for policy in POLICIES:
            r = cell[(model, policy, 'all')]; d = cell[(model, policy, 'day')]; n = cell[(model, policy, 'night')]
            lines.append(f"| {FAMILY[model]} | {policy} | {100*r['macro_causal_AP']:.3f} | {100*d['macro_causal_AP']:.3f} | {100*n['macro_causal_AP']:.3f} | "
                         f"{r['mean_resolution']:.0f} | {r['mean_service_ms']:.1f} | {r['mean_detector_ms']:.1f} | {100*r['dropped_fraction']:.1f} | "
                         f"{r['J_per_source_frame']:.3f} | {r['J_per_completed_inference']:.3f} | {r['switches']} |")
    lines += ['', '## Paired comparisons (mean over six sequences [2.5, 97.5] bootstrap percentiles)', '',
              '| Model | Policy vs reference | AP change, points | Service change % | Energy/source change % | Drop change, points |',
              '|---|---|---:|---:|---:|---:|']
    for q in paired:
        f = [f"{q[k]:+.3f} [{q[k+'_lo']:+.3f}, {q[k+'_hi']:+.3f}]" for k in ['AP_change_points', 'service_change_percent', 'energy_per_source_change_percent', 'drop_change_points']]
        lines.append(f"| {FAMILY[q['model']]} | {q['policy']} vs {q['reference']} | " + ' | '.join(f) + ' |')
    if training:
        lines += ['', '## Regressor training (M3FD train labels, validation-selected epoch)', '',
                  '| Family | Train label share 480/544/576/640 | Selected epoch | Val MSE | Val exact-scale agreement |', '|---|---|---:|---:|---:|']
        for t in training:
            dist = t['label_distribution']['train']; n = sum(dist.values())
            lines.append(f"| {t['family']} | " + '/'.join(f"{100*dist[str(s)]/n:.0f}%" for s in (480, 544, 576, 640)) +
                         f" | {t['selected']['epoch']} | {t['selected']['val_mse']:.3f} | {100*t['selected']['val_exact_scale']:.1f}% |")
    if overhead:
        lines += ['', '## In-graph regressor overhead (isolated GPU execute, median ms)', '', '| Family | Resolution | Detector only | Detector + regressor | Added |', '|---|---:|---:|---:|---:|']
        for r in overhead['rows']:
            lines.append(f"| {r['family']} | {r['resolution']} | {r['baseline_ms']:.2f} | {r['adascale_ms']:.2f} | {r['adascale_ms']-r['baseline_ms']:+.2f} |")
    lines += ['', '## Limits', '',
              '- Re-implementation from the paper, not the authors\' MXNet/R-FCN code; adaptations are listed in training.json.',
              '- Six sequences, one run per case; intervals reflect sequence mix only. Frozen M3FD models; no KAIST fitting for any policy.',
              '- Energy is named-rail host energy including background services.']
    (output / 'REPORT.md').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
