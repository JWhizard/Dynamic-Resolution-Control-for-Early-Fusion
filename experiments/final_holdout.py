"""Separate, create-only final evaluation. Freeze uses development evidence only.

The original development queues never invoke this module. A failed final run
requires a documented mechanical recovery; ordinary scheduled checks cannot
resume or duplicate it.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import time


GPU = 'GPU-c1ac767b-2eb6-6a70-6409-44664d62ef58'


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def create(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())


def verify_hashes(hashes):
    for path, expected in hashes.items():
        if digest(path) != expected:
            raise ValueError('Frozen hash mismatch: ' + path)


def verify_frames(frames, expected_count, expected_groups):
    if len(frames) != expected_count or len({f['image_id'] for f in frames}) != expected_count:
        raise ValueError('Frame count/identity mismatch')
    if len({f['group'] for f in frames}) != expected_groups:
        raise ValueError('Capture-group count mismatch')


def validate_trace(rows, frames):
    if [r['image_id'] for r in rows] != [f['image_id'] for f in frames]:
        raise ValueError('Trace missing, duplicated or reordered inputs')
    import math
    if any(not math.isfinite(r['service_ms']) or r['service_ms'] <= 0 for r in rows):
        raise ValueError('Invalid service measurements')


def freeze(study, development, refinements, output):
    """Only manifest metadata and file hashes reference holdout before freeze."""
    from experiments.evaluate_reliability import select_detector
    source = Path(__file__).resolve().parents[1]
    candidate = read(development/'DEVELOPMENT_CANDIDATE.json')
    plan = read(development/'plan.json')
    rows = read(development/'summary.json')
    expected = {'fixed:480', 'fixed:640', 'fixed:960', 'probe:4', 'probe:8', 'probe:16', 'no-probe', 'validation-mix-random'}
    if len(rows) != 8 or {r['policy'] for r in rows} != expected or not (development/'COMPLETED.json').exists():
        raise ValueError('Development block incomplete')
    if candidate['plan_sha256'] != digest(development/'plan.json') or candidate['holdout_evaluated']:
        raise ValueError('Candidate mismatch')
    if candidate['source_sha256'] != plan['source_sha256'] or candidate['policy_sha256'] != plan['policy_sha256']:
        raise ValueError('Candidate source mismatch')
    for key, path in [('source_sha256', 'experiments/evaluate_reliability.py'), ('policy_sha256', 'experiments/reliability_policy.py'), ('engine_sha256', 'fusion/high_detail.py')]:
        if plan[key] != digest(source/path):
            raise ValueError('Development source changed: ' + path)
    chosen, detectors = select_detector(study, refinements)
    if chosen != plan['chosen_detector'] or chosen['model'] != candidate['checkpoint']:
        raise ValueError('Detector selection mismatch')
    splits = {s: read(study/(s+'_manifest.json'))['frames'] for s in ['train', 'val', 'holdout']}
    for s, count, groups in [('train',20218,46), ('val',4419,10), ('holdout',4294,10)]:
        verify_frames(splits[s], count, groups)
    for field in ['image_id', 'group', 'pixel_pair_sha256']:
        sets = [{f[field] for f in splits[s]} for s in splits]
        if any(sets[i] & sets[j] for i in range(3) for j in range(i)):
            raise ValueError('Split overlap: '+field)
    if digest(study/'val_manifest.json') != plan['validation_manifest_sha256'] or digest(study/'val_annotations.json') != plan['annotation_sha256']:
        raise ValueError('Development split changed')
    if digest(study/'plan.json') != read(study/'PREPARED.json')['plan_sha256']:
        raise ValueError('Original split protocol changed')
    for arm in ['stock','p2']:
        arm_plan=read(refinements/(arm+'_evaluation')/'plan.json')
        best=read(refinements/arm/'BEST_MODEL.json')
        if best != arm_plan['checkpoint'] or digest(refinements/arm/'plan.json') != best['plan_sha256']:
            raise ValueError('Refinement checkpoint/protocol mismatch')
        if arm_plan['val_manifest_sha256'] != plan['validation_manifest_sha256'] or arm_plan['gt_sha256'] != plan['annotation_sha256']:
            raise ValueError('Refinement evaluation split mismatch')
        if arm_plan['source_sha256'] != digest(source/'experiments/evaluate_rgbt_detail.py') or arm_plan['engine_sha256'] != digest(source/'fusion/high_detail.py'):
            raise ValueError('Refinement scoring source mismatch')
        trace=read(refinements/(arm+'_evaluation')/'fixed-640_costs.json')
        validate_trace(trace,splits['val'])
    for row in rows:
        trace = read(development/(row['policy'].replace(':','-')+'_trace.json'))
        validate_trace(trace, splits['val'])
        if row['frames'] != 4419 or dict(Counter(t['action'] for t in trace)) != row['action_mix']:
            raise ValueError('Development trace/count mismatch')
    probes = [r for r in rows if r['policy'].startswith('probe:')]
    feasible = [r for r in probes if r['p95_ms'] <= 25]
    selected = max(feasible,key=lambda r:(r['metrics']['AP'],-r['mean_ms'])) if feasible else min(probes,key=lambda r:r['p95_ms'])
    if selected != candidate['development_result'] or selected['policy'] != candidate['policy']:
        raise ValueError('Probe selection mismatch')
    actions = ['fixed:480','fixed:640','fixed:960']
    probabilities = {a:selected['action_mix'].get(a,0)/4419 for a in actions}
    if probabilities != candidate['random_probabilities']:
        raise ValueError('Random mix mismatch')
    fixed = [r for r in rows if r['policy'].startswith('fixed:')]
    reference = max(fixed,key=lambda r:(r['metrics']['AP'],-r['mean_ms']))
    budget_fixed = [r for r in fixed if r['p95_ms'] <= 25]
    budget_reference = max(budget_fixed,key=lambda r:(r['metrics']['AP'],-r['mean_ms'])) if budget_fixed else min(fixed,key=lambda r:r['p95_ms'])
    import torch
    from ultralytics import YOLO
    preflights = {}
    for detector in detectors:
        entry = detector['model']
        if digest(entry['checkpoint']) != entry['sha256']:
            raise ValueError('Checkpoint mismatch')
        model = YOLO(entry['checkpoint']).model
        strides = model.stride.tolist()
        if model.model[0].conv.weight.shape[1] != 4 or list(model.names.values()) != read(study/'plan.json')['classes'] or strides != ([4.,8.,16.,32.] if detector['name']=='p2' else [8.,16.,32.]):
            raise ValueError('Model preflight failed')
        preflights[detector['name']] = dict(channels=4,classes=model.names,strides=strides,sha256=entry['sha256'])
    cases = actions + [selected['policy'],'no-probe','validation-mix-random']
    random.Random(42).shuffle(cases)
    paths = list(source.glob('experiments/*.py')) + list(source.glob('fusion/*.py')) + list(source.glob('common/*.py'))
    paths += list(source.glob('*.py')) + list(source.glob('configs/*.yaml'))
    paths += [source/'scripts/run_final_holdout.py']
    paths += [study/'plan.json', study/'PREPARED.json', development/'plan.json', development/'summary.json', development/'DEVELOPMENT_CANDIDATE.json']
    paths += [study/(s+suffix+'.json') for s in splits for suffix in ['_manifest','_annotations']]
    paths += [Path(d['model']['checkpoint']) for d in detectors]
    paths += [refinements/arm/name for arm in ['stock','p2'] for name in ['BEST_MODEL.json','plan.json','PREFLIGHT.json']]
    paths += [refinements/(arm+'_evaluation')/name for arm in ['stock','p2'] for name in ['plan.json','summary.json','COMPLETED.json']]
    hashes = {str(p):digest(p) for p in sorted(set(paths))}
    protocol = dict(created_utc=datetime.now(timezone.utc).isoformat(),study=str(study),development=str(development),source=str(source),
        checkpoint=chosen['model'],detector=chosen['name'],detectors=detectors,preflight=preflights,
        classes=read(study/'plan.json')['classes'],channel_order='B,G,R,IR',cases=cases,probe=selected['policy'],
        strongest_fixed=reference['policy'],budget_fixed=budget_reference['policy'],budget_feasible=bool(budget_fixed),
        detector_rule=plan['detector_selection'],probe_rule=plan['selection'],
        reference_rule='Highest validation AP among fixed480/640/960; tie lower mean. Also retain budget-feasible reference (fallback fastest p95).',
        random_probabilities=probabilities,seed=42,budget_ms=25,gpu_uuid=GPU,nvml_index=3,
        policy_settings=dict(base='fixed:640',detail='fixed:960',low='fixed:480',novelty_threshold=.12,empty_guard=4,dwell=4,reserve=.10,features=[64,48],person_class=3),
        profiling='10 warmups per action on first TRAIN frame; median last5 initializes costs; profile anew once, separate wall cost',
        scoring='Existing exact native-coordinate pycocotools seven-class IoU .50:.95 AP, AP-small, per-class AP; pedestrian recall IoU.5/conf.25/maxDets100; detection conf>.001; native clipping; no additional NMS',
        timing='One offline serial run/case: decode + novelty + transfer + inference + D2H + synchronization + policy update; output/score writes excluded; no drops/age claims',
        energy='NVML total GPU-device counter delta over inference loop including Python inter-frame overhead, excludes CPU/host/loading/warmup/scoring; not isolated model energy',
        uncertainty='1000 paired capture-group bootstrap resamples, seed20261129; ten conservative groups; macro group AP and within-group mean/p95 differences; not pooled AP CI, independent scenes or repeated timing uncertainty',
        failure_policy='Create-only RUN_STARTED; exclusive lock; no automatic retry. Preserve partials; document mechanical recovery before any missing-work resume. No method tuning after test.',
        scope='Seed42 exploratory training; single-run timing; random probabilities are not measured cost matching; holdout scores never select methods.',
        hashes=hashes)
    output.mkdir(parents=True,exist_ok=False)
    create(output/'FINAL_PROTOCOL.json',protocol)
    create(output/'FREEZE.json',dict(protocol_sha256=digest(output/'FINAL_PROTOCOL.json'),hashes=hashes))
    return protocol


def evaluate(frozen, split='holdout'):
    import cv2
    import numpy as np
    import torch
    from experiments.evaluate_families import score
    from experiments.evaluate_rgbt_development import person_recall
    from experiments.matched_platform_cost import GPUCounter
    from experiments.reliability_policy import ReliabilityPolicy
    from fusion.high_detail import infer
    from fusion.preprocess import load_model
    freeze_record = read(frozen/'FREEZE.json')
    if digest(frozen/'FINAL_PROTOCOL.json') != freeze_record['protocol_sha256']:
        raise ValueError('Protocol changed')
    protocol = read(frozen/'FINAL_PROTOCOL.json')
    verify_hashes(freeze_record['hashes'])
    if os.environ.get('CUDA_VISIBLE_DEVICES') != GPU:
        raise ValueError('Reserved GPU UUID required')
    lock = (frozen/'evaluation.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    run = frozen/('final' if split=='holdout' else 'validation_smoke')
    run.mkdir(exist_ok=False)
    create(run/'RUN_STARTED.json',dict(utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),split=split,protocol_sha256=freeze_record['protocol_sha256']))
    def status(stage, **fields):
        value = dict(stage=stage,utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),**fields)
        temporary=run/'status.tmp';temporary.write_text(json.dumps(value,indent=2));temporary.replace(run/'status.json')
        print(json.dumps(value),flush=True)
    try:
        study=Path(protocol['study'])
        frames=read(study/(split+'_manifest.json'))['frames']
        gt=read(study/(split+'_annotations.json'))
        verify_frames(frames,4294 if split=='holdout' else 4419,10)
        if {f['image_id'] for f in frames} != {i['id'] for i in gt['images']}:
            raise ValueError('GT frame mismatch')
        if split=='val':
            frames=frames[:24]
            ids={f['image_id'] for f in frames}
            gt=dict(gt,images=[i for i in gt['images'] if i['id'] in ids],annotations=[a for a in gt['annotations'] if a['image_id'] in ids])
        os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[-4:])
        torch.set_num_threads(4);torch.set_num_interop_threads(1);cv2.setNumThreads(1)
        torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        model=load_model(protocol['checkpoint']['checkpoint'],'cuda:0');counter=GPUCounter(3)
        if list(model.names.values()) != protocol['classes'] or model.model[0].conv.weight.shape[1] != 4:
            raise ValueError('Runtime model preflight failed')
        def pixels(frame):
            rgb=cv2.imread(frame['rgb']);ir=cv2.imread(frame['thermal'],0)
            if rgb is None or ir is None or rgb.shape[:2] != ir.shape:
                raise ValueError('Invalid pair')
            return np.ascontiguousarray(np.dstack([rgb,ir]))
        train=read(study/'train_manifest.json')['frames'][0]
        first=torch.from_numpy(pixels(train)).to('cuda:0')
        actions=list(protocol['random_probabilities']);profile={};before=time.monotonic()
        for action in actions:
            durations=[]
            for _ in range(10):
                start=time.monotonic();infer(model,first,action).cpu();torch.cuda.synchronize();durations.append((time.monotonic()-start)*1000)
            profile[action]=float(np.median(durations[-5:]))
        create(run/'profile.json',dict(cost_ms=profile,seconds=time.monotonic()-before))
        results=[]
        for name in protocol['cases']:
            policy=ReliabilityPolicy(profile,probe_period=int(protocol['probe'].split(':')[1]),enable_probes=name!='no-probe')
            rng=np.random.default_rng(protocol['seed']);rows=[];predictions=[]
            probabilities=[protocol['random_probabilities'][a] for a in actions]
            e0=counter.energy();start=time.monotonic()
            for index,frame in enumerate(frames,1):
                before=time.monotonic();image=pixels(frame)
                if name.startswith('fixed:'):action=name;decision={}
                elif name=='validation-mix-random':action=str(rng.choice(actions,p=probabilities));decision={}
                else:action=policy.choose(image,frame['sequence']);decision=dict(policy.last_decision)
                inference_start=time.monotonic()
                det=infer(model,torch.from_numpy(image).to('cuda:0'),action).cpu().numpy();torch.cuda.synchronize();inferred=time.monotonic()
                if not name.startswith('fixed:') and name!='validation-mix-random':policy.update(det,action,(inferred-before)*1000)
                end=time.monotonic()
                if not np.isfinite(det).all():raise ValueError('Nonfinite predictions')
                rows.append(dict(image_id=frame['image_id'],sequence=frame['sequence'],group=frame['group'],action=action,service_ms=(end-before)*1000,detector_ms=(inferred-inference_start)*1000,post_update_ms=(end-inferred)*1000,decision=decision))
                for x1,y1,x2,y2,confidence,cls in det:
                    predictions.append(dict(image_id=frame['image_id'],category_id=int(cls),bbox=[float(x1),float(y1),float(x2-x1),float(y2-y1)],score=float(confidence)))
                if index%500==0:status('inference',policy=name,frames=index,total=len(frames),completed=len(results))
            joules=counter.energy()-e0;seconds=time.monotonic()-start
            validate_trace(rows,frames)
            if joules<0:raise ValueError('Invalid energy delta')
            tag=name.replace(':','-')
            create(run/(tag+'_predictions.json'),predictions);create(run/(tag+'_trace.json'),rows)
            status('scoring',policy=name)
            metrics=score(gt,predictions);metrics.update(person_recall(gt,predictions));costs=np.array([r['service_ms'] for r in rows])
            row=dict(policy=name,metrics=metrics,frames=len(frames),mean_ms=float(costs.mean()),p95_ms=float(np.percentile(costs,95)),p99_ms=float(np.percentile(costs,99)),over_budget_fraction=float(np.mean(costs>25)),J_per_frame=joules/len(frames),seconds=seconds,action_mix=dict(Counter(r['action'] for r in rows)),requested_probes=sum(r['decision'].get('probe_requested',False) for r in rows),unserved_probes=sum(r['decision'].get('probe_unserved',False) for r in rows))
            results.append(row);create(run/(tag+'_result.json'),row)
        if len(results)!=6 or {r['policy'] for r in results}!=set(protocol['cases']):raise ValueError('Final case mismatch')
        create(run/'summary.json',results)
        outputs={p.name:digest(p) for p in sorted(run.glob('*.json')) if p.name!='status.json'}
        create(run/'COMPLETED.json',dict(utc=datetime.now(timezone.utc).isoformat(),split=split,cases=6,frames_per_case=len(frames),groups=len({f['group'] for f in frames}),protocol_sha256=freeze_record['protocol_sha256'],outputs=outputs))
        status('completed',cases=6,split=split)
    except BaseException as error:
        status('failed',error=repr(error));raise


def main():
    p=argparse.ArgumentParser(__doc__);sub=p.add_subparsers(dest='command',required=True)
    f=sub.add_parser('freeze')
    for name in ['study','development','refinements','output']:f.add_argument('--'+name,type=Path,required=True)
    e=sub.add_parser('evaluate');e.add_argument('--frozen',type=Path,required=True);e.add_argument('--split',choices=['val','holdout'],required=True)
    a=p.parse_args()
    if a.command=='freeze':freeze(a.study,a.development,a.refinements,a.output)
    else:evaluate(a.frozen,a.split)


if __name__=='__main__':main()
