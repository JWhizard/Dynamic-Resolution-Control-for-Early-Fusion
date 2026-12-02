"""Analyze the KAIST-fine-tuned Jetson study exactly as frozen in
configs/protocols/kaist_finetuned_protocol_20261202.json.

Per case: causal person AP (saved exact COCO scores), completion-weighted service,
drops, named-rail energy. Repeats are averaged within (model, policy, video) first;
comparisons are paired over the 16 videos with a 2,000-resample bootstrap (seed
20261202). H1 cost: one-sided 95% upper bound below 0. H2 equivalence: 90% interval
of the AP difference inside +/-1.0 points (two one-sided tests, alpha 0.05).
H3 hybrid vs AdaScale: two-sided 95% service and drop intervals below 0, plus H2's
equivalence rule for AP. Everything else is descriptive.
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

from experiments.analyze_long_kaist import aggregate_cases, sha, write_csv

FAMILY = {'yolo26n_ms_kaist': 'YOLO26n', 'fasterrcnn_kaist': 'Faster R-CNN', 'retinanet_kaist': 'RetinaNet'}
POLICIES = ['fixed:480', 'fixed:544', 'fixed:576', 'fixed:640', 'guarded', 'adascale', 'guarded-adascale']
MARGIN = 1.0
SEED, RESAMPLES = 20261202, 2000
METRICS = ['AP_causal', 'mean_service_ms', 'drop_fraction', 'J_per_source', 'p95_completion_age_ms', 'mean_resolution']


def case_record(root, entry, inventory, budget):
    from experiments.streaming import align_predictions
    job = entry['job']; path = root / entry['result']; raw = json.loads(path.read_text())
    scored = json.loads((root / entry['scores_file']).read_text())
    s = inventory[job['sequence']]; frames = json.loads(Path(s['manifest']).read_text())['frames']; rows = raw['rows']
    if sha(path) != scored['provenance']['result_sha256'] or raw['manifest_sha256'] != s['manifest_sha256']:
        raise ValueError('score/result/manifest mismatch')
    if raw['processed_frames'] + raw['dropped_frames'] != len(frames) or raw['power_errors']:
        raise ValueError('frame accounting or power error')
    aligned = align_predictions(frames, rows)
    service = [r['service_ms'] for r in rows]; ages = [r['output_age_ms'] for r in rows]; causal = scored['causal_time_aligned']
    return dict(model=job['model'], policy=job['policy'], sequence=job['sequence'], repeat=job.get('repeat', 0),
                environment=s['environment'], source_frames=len(frames), processed_frames=len(rows),
                dropped_frames=raw['dropped_frames'], initial_unavailable_frames=len(frames) - len(aligned),
                AP_causal=causal['AP'], AP50_causal=causal['AP50'], AP_small_causal=causal['AP_small'],
                person_recall50_conf25=causal['person_recall_iou50_conf25'], AP_missing_empty=scored['overall']['AP'],
                mean_service_ms=float(np.mean(service)), p95_service_ms=float(np.percentile(service, 95)),
                mean_controller_ms=raw['summary']['controller_ms']['mean'],
                mean_completion_age_ms=float(np.mean(ages)), p95_completion_age_ms=float(np.percentile(ages, 95)),
                budget_misses=sum(x > budget for x in service), named_rail_J=raw['summary']['energy']['named_rail_sum_joules'],
                mean_resolution=float(np.mean([r['resolution'] for r in rows])),
                resolution_mix={str(k): v for k, v in sorted(Counter(r['resolution'] for r in rows).items())},
                switches=sum(r['switched'] for r in rows), result_sha256=sha(path))


def video_means(cases):
    """Average repeats of one (model, policy, video)."""
    out = {}
    groups = defaultdict(list)
    for c in cases:
        groups[(c['model'], c['policy'], c['sequence'])].append(c)
    for key, g in groups.items():
        out[key] = dict(repeats=len(g), environment=g[0]['environment'],
                        AP_causal=float(np.mean([c['AP_causal'] for c in g])),
                        mean_service_ms=float(np.mean([c['mean_service_ms'] for c in g])),
                        drop_fraction=float(np.mean([c['dropped_frames'] / c['source_frames'] for c in g])),
                        J_per_source=float(np.mean([c['named_rail_J'] / c['source_frames'] for c in g])),
                        p95_completion_age_ms=float(np.mean([c['p95_completion_age_ms'] for c in g])),
                        mean_resolution=float(np.mean([c['mean_resolution'] for c in g])),
                        AP_repeat_sd=float(np.std([c['AP_causal'] for c in g], ddof=1)) if len(g) > 1 else None)
    return out


def compare(means, model, policy, reference, videos):
    a = [means[(model, policy, v)] for v in videos]; b = [means[(model, reference, v)] for v in videos]
    values = dict(AP_change_points=np.array([100 * (x['AP_causal'] - y['AP_causal']) for x, y in zip(a, b)]),
                  service_change_percent=np.array([100 * (x['mean_service_ms'] / y['mean_service_ms'] - 1) for x, y in zip(a, b)]),
                  energy_per_source_change_percent=np.array([100 * (x['J_per_source'] / y['J_per_source'] - 1) for x, y in zip(a, b)]),
                  drop_change_points=np.array([100 * (x['drop_fraction'] - y['drop_fraction']) for x, y in zip(a, b)]))
    idx = np.random.default_rng(SEED).integers(0, len(videos), (RESAMPLES, len(videos)))
    row = dict(model=model, policy=policy, reference=reference, videos=len(videos))
    for k, v in values.items():
        boot = v[idx].mean(axis=1)
        row[k] = float(v.mean())
        row[k + '_lo95'], row[k + '_hi95'] = [float(x) for x in np.percentile(boot, [2.5, 97.5])]
        row[k + '_lo90'], row[k + '_hi90'] = [float(x) for x in np.percentile(boot, [5, 95])]
    return row


def verdicts(row):
    equivalent = -MARGIN < row['AP_change_points_lo90'] and row['AP_change_points_hi90'] < MARGIN
    return dict(cost_lower_service=row['service_change_percent_hi90'] < 0,
                cost_lower_energy=row['energy_per_source_change_percent_hi90'] < 0,
                AP_equivalent_within_1pt=equivalent,
                AP_outcome='equivalent' if equivalent else ('worse' if row['AP_change_points_hi90'] < -MARGIN
                                                            else 'better' if row['AP_change_points_lo90'] > MARGIN else 'inconclusive'),
                AP_non_inferior_descriptive=row['AP_change_points_lo90'] > -MARGIN,
                service_lower_95=row['service_change_percent_hi95'] < 0, drops_lower_95=row['drop_change_points_hi95'] < 0)


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--raw', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    root = a.raw / 'runs'; plan = json.loads((root / 'plan.json').read_text())
    complete = json.loads((root / 'COMPLETED.json').read_text()); entries = json.loads((root / 'summary.json').read_text())
    if Counter(json.dumps(j, sort_keys=True) for j in plan['jobs']) != Counter(json.dumps(e['job'], sort_keys=True) for e in entries):
        raise ValueError('job matrix mismatch')
    inventory = {s['sequence']: s for s in plan['sequences']}
    for model in plan['models']:
        config = json.loads(Path(model['engine']).read_text()); gate = json.loads(Path(model['validation']).read_text())
        if not gate['passed'] or gate.get('engine_sha256', gate.get('engine', {}).get('engine_sha256')) != config['engine_sha256']:
            raise ValueError('engine/gate mismatch')
    cases = [case_record(root, e, inventory, plan['budget_ms']) for e in entries]
    if complete['jobs'] != len(cases):
        raise ValueError('completion mismatch')
    videos = sorted(inventory)
    summary = []
    for model in FAMILY:
        for policy in POLICIES:
            for env in ['all', 'day', 'night']:
                sel = [c for c in cases if c['model'] == model and c['policy'] == policy and (env == 'all' or c['environment'] == env)]
                if not sel:
                    continue
                # Sequence-macro AP over videos (repeats averaged first); costs pooled over all cases.
                per_video = defaultdict(list)
                for c in sel:
                    per_video[c['sequence']].append(c['AP_causal'])
                mix = Counter()
                for c in sel:
                    mix.update(c['resolution_mix'])
                total = sum(mix.values())
                agg = aggregate_cases(sel)
                agg['macro_causal_AP'] = float(np.mean([np.mean(v) for v in per_video.values()]))
                summary.append(dict(model=model, policy=policy, environment=env, cases=len(sel), videos=len(per_video), **agg,
                                    mean_resolution=sum(int(k) * v for k, v in mix.items()) / total,
                                    resolution_share={k: v / total for k, v in sorted(mix.items())}))
    means = video_means(cases)
    pairs = [('guarded', 'fixed:576', 'H1+H2'), ('guarded-adascale', 'fixed:576', 'H1+H2'), ('guarded-adascale', 'adascale', 'H3'),
             ('adascale', 'fixed:576', 'descriptive'), ('guarded', 'adascale', 'descriptive'), ('guarded-adascale', 'guarded', 'descriptive')]
    pairs += [(f'fixed:{r}', 'fixed:576', 'descriptive') for r in (480, 544, 640)]
    paired = []
    for model in FAMILY:
        for policy, reference, role in pairs:
            row = compare(means, model, policy, reference, videos)
            paired.append(dict(row, role=role, **verdicts(row)))
    repeat_sd = {f"{m}|{p}": float(np.nanmean([v['AP_repeat_sd'] for (mm, pp, _), v in means.items() if mm == m and pp == p and v['AP_repeat_sd'] is not None]))
                 for m in FAMILY for p in POLICIES if any(v['repeats'] > 1 for (mm, pp, _), v in means.items() if mm == m and pp == p)}
    js = lambda r: {k: (json.dumps(v) if isinstance(v, dict) else v) for k, v in r.items()}
    write_csv(a.output / 'cases.csv', [js(c) for c in cases])
    write_csv(a.output / 'summary.csv', [js(r) for r in summary])
    write_csv(a.output / 'paired.csv', paired)
    for name, value in [('summary', summary), ('paired', paired), ('repeat_sd', repeat_sd)]:
        (a.output / f'{name}.json').write_text(json.dumps(value, indent=2) + '\n')
    (a.output / 'validation.json').write_text(json.dumps(dict(
        created_utc=datetime.now(timezone.utc).isoformat(), verified_cases=len(cases), **complete,
        protocol_sha256=plan.get('protocol_sha256'), bootstrap=f'{RESAMPLES} paired-video resamples, seed {SEED}',
        equivalence_margin_AP_points=MARGIN, kaist_test_fitting=False), indent=2) + '\n')
    report(a.output, summary, paired)
    print('Analysis complete:', a.output, flush=True)


def report(output, summary, paired):
    cell = {(r['model'], r['policy'], r['environment']): r for r in summary}
    lines = ['# KAIST-fine-tuned detectors on the Jetson AGX Orin: 16 test videos', '',
             '| Model | Policy | AP % | Day | Night | Mean px | Service ms | Drops % | J/source | J/completed |', '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for m in FAMILY:
        for pol in POLICIES:
            r = cell.get((m, pol, 'all'))
            if not r:
                continue
            d, n = cell.get((m, pol, 'day')), cell.get((m, pol, 'night'))
            lines.append(f"| {FAMILY[m]} | {pol} | {100*r['macro_causal_AP']:.2f} | {100*d['macro_causal_AP']:.2f} | {100*n['macro_causal_AP']:.2f} | "
                         f"{r['mean_resolution']:.0f} | {r['mean_service_ms']:.1f} | {100*r['dropped_fraction']:.1f} | {r['J_per_source_frame']:.3f} | {r['J_per_completed_inference']:.3f} |")
    lines += ['', f'## Paired comparisons (16 videos; mean [95% interval]; AP equivalence uses the 90% interval vs +/-{MARGIN})', '',
              '| Model | Comparison | Role | AP pts | AP 90% | AP outcome | Service % | Energy/source % | Drops pts |', '|---|---|---|---:|---|---|---:|---:|---:|']
    for q in paired:
        f = lambda k: f"{q[k]:+.2f} [{q[k+'_lo95']:+.2f}, {q[k+'_hi95']:+.2f}]"
        lines.append(f"| {FAMILY[q['model']]} | {q['policy']} vs {q['reference']} | {q['role']} | {q['AP_change_points']:+.2f} | "
                     f"[{q['AP_change_points_lo90']:+.2f}, {q['AP_change_points_hi90']:+.2f}] | {q['AP_outcome']} | {f('service_change_percent')} | "
                     f"{f('energy_per_source_change_percent')} | {f('drop_change_points')} |")
    (output / 'REPORT.md').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
