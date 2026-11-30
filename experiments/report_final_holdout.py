"""Audit final outputs and report preregistered paired capture-group uncertainty."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
from experiments.final_holdout import digest,read,create,verify_frames,validate_trace
from experiments.evaluate_families import score


def main():
    p=argparse.ArgumentParser(__doc__)
    for name in ['frozen','manifest','annotations','output']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();run=a.frozen/'final';protocol=read(a.frozen/'FINAL_PROTOCOL.json');complete=read(run/'COMPLETED.json')
    if (a.output/'summary.json').exists() or (a.output/'validation.json').exists():raise ValueError('Preserve existing final report')
    if complete['protocol_sha256']!=digest(a.frozen/'FINAL_PROTOCOL.json') or complete['split']!='holdout':raise ValueError('Protocol mismatch')
    for filename,expected in complete['outputs'].items():
        if digest(run/filename)!=expected:raise ValueError('Output hash mismatch: '+filename)
    frames=read(a.manifest)['frames'];verify_frames(frames,4294,10);gt=read(a.annotations)
    # Compare relocated raw inputs to the preregistered original split hashes.
    for local,suffix in [(a.manifest,'holdout_manifest.json'),(a.annotations,'holdout_annotations.json')]:
        if digest(local)!=protocol['hashes'][str(Path(protocol['study'])/suffix)]:raise ValueError('Split hash mismatch')
    results=read(run/'summary.json')
    if len(results)!=6 or {r['policy'] for r in results}!=set(protocol['cases']):raise ValueError('Case mismatch')
    groups=sorted({f['group'] for f in frames});group_ids={g:{f['image_id'] for f in frames if f['group']==g} for g in groups}
    group_gt={g:dict(gt,images=[i for i in gt['images'] if i['id'] in group_ids[g]],annotations=[b for b in gt['annotations'] if b['image_id'] in group_ids[g]]) for g in groups}
    by_id={f['image_id']:f['group'] for f in frames};group_rows={}
    for r in results:
        name=r['policy'];tag=name.replace(':','-');trace=read(run/(tag+'_trace.json'));validate_trace(trace,frames)
        predictions=read(run/(tag+'_predictions.json'))
        if any(b['image_id'] not in by_id or b['category_id'] not in range(7) or not np.isfinite(b['bbox']+[b['score']]).all() for b in predictions):raise ValueError('Invalid predictions')
        if r['frames']!=4294:raise ValueError('Summary frame mismatch')
        by_group=defaultdict(list)
        for b in predictions:by_group[by_id[b['image_id']]].append(b)
        values=[]
        for g in groups:
            costs=[t['service_ms'] for t in trace if by_id[t['image_id']]==g]
            values.append(dict(group=g,AP=score(group_gt[g],by_group[g])['AP'],mean_ms=float(np.mean(costs)),p95_ms=float(np.percentile(costs,95))))
        group_rows[name]=values
        print('Audited and group-scored',name,flush=True)
    reference=protocol['strongest_fixed'];comparisons=[]
    rng=np.random.default_rng(20261129);indices=rng.integers(0,10,size=(1000,10))
    for name,values in group_rows.items():
        if name==reference:continue
        row=dict(policy=name,reference=reference)
        for key in ['AP','mean_ms','p95_ms']:
            delta=np.array([v[key]-b[key] for v,b in zip(values,group_rows[reference])]);delta*=100 if key=='AP' else 1
            distribution=delta[indices].mean(axis=1)
            row[key+'_delta']=dict(mean=float(delta.mean()),low=float(np.percentile(distribution,2.5)),high=float(np.percentile(distribution,97.5)))
        comparisons.append(row)
    a.output.mkdir(parents=True,exist_ok=True)
    create(a.output/'summary.json',results);create(a.output/'group_metrics.json',group_rows);create(a.output/'paired_group_bootstrap.json',dict(groups=groups,repetitions=1000,seed=20261129,comparisons=comparisons))
    create(a.output/'validation.json',dict(passed=True,cases=6,frames_per_case=4294,groups=10,outputs_hash_verified=True,protocol_sha256=digest(a.frozen/'FINAL_PROTOCOL.json')))
    lines=['# Frozen one-time fresh holdout results','',f"Six predeclared cases each evaluated all **4,294 pairs in ten capture groups**. Detector: **{protocol['detector']}**; probing candidate: **{protocol['probe']}**. The strongest fixed reference **{reference}** was selected on validation before holdout access. All comparisons use the same frozen checkpoint. No policy or setting was selected from holdout scores.",'','| Policy | AP % | AP-small % | Pedestrian AP % | Pedestrian recall % | Mean ms | p95 ms | GPU J/frame |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in sorted(results,key=lambda r:r['policy']):
        lines.append(f"| {r['policy']} | {100*r['metrics']['AP']:.3f} | {100*r['metrics']['AP_small']:.3f} | {100*r['metrics']['AP_per_class']['pedestrian']:.3f} | {100*r['metrics']['person_recall50_conf25']:.3f} | {r['mean_ms']:.2f} | {r['p95_ms']:.2f} | {r['J_per_frame']:.3f} |")
    selected=next(r for r in results if r['policy']==protocol['probe']);fixed=next(r for r in results if r['policy']==reference)
    lines+=['',f"The frozen probe candidate changes pooled seven-class AP by **{100*(selected['metrics']['AP']-fixed['metrics']['AP']):+.3f} percentage points** and mean service by **{100*(selected['mean_ms']/fixed['mean_ms']-1):+.2f}%** relative to {reference}. All seven per-class AP values and small-person recall remain in summary.json.",'','## Paired capture-group uncertainty','','| Policy vs validation reference | Macro group AP delta pp [95% interval] | Mean service delta ms [95% interval] | Group p95 delta ms [95% interval] |','|---|---:|---:|---:|']
    for r in comparisons:
        cells=[f"{r[k+'_delta']['mean']:+.3f} [{r[k+'_delta']['low']:+.3f}, {r[k+'_delta']['high']:+.3f}]" for k in ['AP','mean_ms','p95_ms']]
        lines.append('| '+r['policy']+' | '+' | '.join(cells)+' |')
    lines+=['','Intervals use 1,000 paired resamples of the same ten conservative capture groups with replacement (seed 20261129), treating groups as exchangeable units. Each group is equally weighted; within each group COCO AP averages only categories with ground truth. Thus macro group AP and its difference/interval are different estimands from pooled seven-class AP above. Intervals are descriptive group-mix sensitivity, without multiplicity correction; ten groups do not establish geographic/weather independence. Group p95 differences are means of group-specific p95 differences, not a CI for pooled p95. They omit training-seed and repeated-timing variability.','','Service includes decode, novelty, transfers, inference, synchronization and policy updates. Ten warmups/action use a training frame, with profiling wall cost separately recorded. NVML GPU-device energy excludes host/CPU power; no cross-platform energy ratio is supported. Single-run timing does not establish stable tails or streaming drops/age. Random seed42 action probabilities come from validation and are not guaranteed cost matching. Negative outcomes are retained; no further tuning follows these results.','','All output hashes, ordered input IDs, six complete summaries, finite predictions and frozen split hashes passed integrity checks. Raw evidence stays outside Git under `'+str(a.frozen)+'`. The create-only final run and exclusive launcher/evaluation locks forbid routine duplicate runs.','','Remaining physical/external requirements: staged varied camera sessions, joint pair sampling with supervised acquisition, exposure/landmark verification, reviewed labels and optional external power meter; original ApproxDet case data, trained published policy assets/comparable reprofiling; instructor template/rubric/date clarification, venue/authorship/presenter/video and submission decisions. No camera accuracy or full published-system reproduction is established.']
    (a.output/'REPORT.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':main()
