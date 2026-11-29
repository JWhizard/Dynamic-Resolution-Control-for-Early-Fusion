"""Validate the causal probing prototype after both detector refinement arms.

Uses development data only. Produces a candidate record for review and final
preregistration, never reads or unlocks the fresh holdout.
"""
import argparse
from collections import Counter
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import random
import time

import cv2
import numpy as np
import torch

from experiments.evaluate_families import score,sha256
from experiments.evaluate_rgbt_development import person_recall
from experiments.matched_platform_cost import GPUCounter
from experiments.reliability_policy import ReliabilityPolicy
from fusion.high_detail import infer
from fusion.preprocess import load_model


def select_detector(source_study,refinements):
    original=json.loads((source_study/'BEST_MODEL.json').read_text())
    old=json.loads((source_study/'development/summary.json').read_text())
    candidates=[dict(name='original',model=original,AP=next(r['metrics']['AP'] for r in old if r['policy']=='fixed:640'))]
    for arm in ['stock','p2']:
        model=json.loads((refinements/arm/'BEST_MODEL.json').read_text())
        rows=json.loads((refinements/(arm+'_evaluation')/'summary.json').read_text())
        candidates.append(dict(name=arm,model=model,AP=next(r['metrics']['AP'] for r in rows if r['action']=='fixed:640')))
    # Preserve original/stock priority on exact ties; no test data participates.
    chosen=max(candidates,key=lambda x:x['AP'])
    return chosen,candidates


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--source-study',type=Path,required=True)
    p.add_argument('--refinements',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--nvml-index',type=int,default=3);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    chosen,candidates=select_detector(a.source_study,a.refinements);best=chosen['model']
    if sha256(best['checkpoint'])!=best['sha256']:raise ValueError('Selected checkpoint changed')
    source_plan=json.loads((a.source_study/'plan.json').read_text())
    if source_plan['holdout_unlocked']:raise ValueError('Requires a sealed holdout')
    frames=json.loads((a.source_study/'val_manifest.json').read_text())['frames'];gt=json.loads((a.source_study/'val_annotations.json').read_text())
    policies=['fixed:480','fixed:640','fixed:960','probe:4','probe:8','probe:16','no-probe'];random.Random(42).shuffle(policies)
    root=Path(__file__).parents[1]
    plan=dict(created_utc=datetime.now(timezone.utc).isoformat(),detector_selection='Highest fixed640 validation seven-class AP; original priority on exact ties',
        chosen_detector=chosen,candidates=candidates,policies=policies,budget_ms=25,seed=42,holdout_evaluated=False,
        source_sha256=sha256(__file__),policy_sha256=sha256(root/'experiments/reliability_policy.py'),engine_sha256=sha256(root/'fusion/high_detail.py'),
        validation_manifest_sha256=sha256(a.source_study/'val_manifest.json'),annotation_sha256=sha256(a.source_study/'val_annotations.json'),
        selection='Among probe periods4/8/16, highest validation AP with p95<=25ms; ties lower mean; if none feasible choose lowestp95 and retain infeasibility',
        random_control='Seed42 random action probabilities frozen from validation-selected probe action mix. This is distribution matching, not a guaranteed energy/service cost match.',
        profiling='10 warmups per action on the first training frame; separate wall cost; no labels supplied to policy',
        timing='Offline serial decode, current-frame 64x48 novelty features, H2D, inference, D2H, policy updates. NVML GPU energy excludes CPU energy.',
        scope='Prototype development only, one run per policy. No accuracy improvement, novelty, streaming or robustness claim is implied.')
    (a.output/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    def status(stage,**fields):
        row=dict(stage=stage,utc=datetime.now(timezone.utc).isoformat(),**fields)
        tmp=a.output/'status.tmp';tmp.write_text(json.dumps(row,indent=2));tmp.replace(a.output/'status.json');print(json.dumps(row),flush=True)
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[-4:]);torch.set_num_threads(4);torch.set_num_interop_threads(1);cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    model=load_model(best['checkpoint'],'cuda:0');counter=GPUCounter(a.nvml_index)
    if list(model.names.values())!=source_plan['classes']:raise ValueError('Target class order differs')
    def pixels(frame):
        rgb=cv2.imread(frame['rgb']);ir=cv2.imread(frame['thermal'],0)
        if rgb is None or ir is None or rgb.shape[:2]!=ir.shape:raise ValueError('Invalid paired input')
        return np.ascontiguousarray(np.dstack([rgb,ir]))
    profile_frame=json.loads((a.source_study/'train_manifest.json').read_text())['frames'][0];first=torch.from_numpy(pixels(profile_frame)).to('cuda:0')
    profile={};before=time.monotonic()
    for action in ['fixed:480','fixed:640','fixed:960']:
        values=[]
        for _ in range(10):
            start=time.monotonic();infer(model,first,action).cpu();torch.cuda.synchronize();values.append((time.monotonic()-start)*1000)
        profile[action]=float(np.median(values[-5:]))
    (a.output/'profile.json').write_text(json.dumps(dict(cost_ms=profile,wall_seconds=time.monotonic()-before),indent=2))
    results=[]
    def run(name,probabilities=None):
        policy=ReliabilityPolicy(profile,probe_period=int(name.split(':')[1]) if name.startswith('probe:') else 8,enable_probes=name!='no-probe')
        rng=np.random.default_rng(42);rows=[];predictions=[];energy=counter.energy();start=time.monotonic()
        actions=list(profile)
        for i,frame in enumerate(frames,1):
            before=time.monotonic();image=pixels(frame)
            if name.startswith('fixed:'):action=name;decision={}
            elif name=='validation-mix-random':action=str(rng.choice(actions,p=probabilities));decision={}
            else:action=policy.choose(image,frame['sequence']);decision=dict(policy.last_decision)
            inferred_start=time.monotonic();detections=infer(model,torch.from_numpy(image).to('cuda:0'),action).cpu().numpy();torch.cuda.synchronize();inferred=time.monotonic()
            if not name.startswith('fixed:') and name!='validation-mix-random':policy.update(detections,action,(inferred-before)*1000)
            end=time.monotonic();rows.append(dict(image_id=frame['image_id'],sequence=frame['sequence'],action=action,
                service_ms=(end-before)*1000,detector_ms=(inferred-inferred_start)*1000,post_update_ms=(end-inferred)*1000,decision=decision))
            for x1,y1,x2,y2,confidence,cls in detections:
                predictions.append(dict(image_id=frame['image_id'],category_id=int(cls),bbox=[float(x1),float(y1),float(x2-x1),float(y2-y1)],score=float(confidence)))
            if i%500==0:status('inference',policy=name,frames=i,total=len(frames),completed=len(results))
        joules=counter.energy()-energy;seconds=time.monotonic()-start;tag=name.replace(':','-')
        (a.output/(tag+'_predictions.json')).write_text(json.dumps(predictions));(a.output/(tag+'_trace.json')).write_text(json.dumps(rows))
        status('scoring',policy=name);metrics=score(gt,predictions);metrics.update(person_recall(gt,predictions));costs=np.array([r['service_ms'] for r in rows])
        result=dict(policy=name,metrics=metrics,mean_ms=float(costs.mean()),p95_ms=float(np.percentile(costs,95)),p99_ms=float(np.percentile(costs,99)),
            over_budget_fraction=float(np.mean(costs>25)),J_per_frame=joules/len(frames),seconds=seconds,frames=len(frames),action_mix=dict(Counter(r['action'] for r in rows)),
            requested_probes=sum(r['decision'].get('probe_requested',False) for r in rows),unserved_probes=sum(r['decision'].get('probe_unserved',False) for r in rows))
        results.append(result);(a.output/'summary.json').write_text(json.dumps(results,indent=2)+'\n');return result
    try:
        for name in policies:run(name)
        probes=[r for r in results if r['policy'].startswith('probe:')];feasible=[r for r in probes if r['p95_ms']<=25]
        selected=max(feasible,key=lambda r:(r['metrics']['AP'],-r['mean_ms'])) if feasible else min(probes,key=lambda r:r['p95_ms'])
        probabilities=[selected['action_mix'].get(action,0)/len(frames) for action in profile]
        run('validation-mix-random',probabilities)
        candidate=dict(checkpoint=best,policy=selected['policy'],development_result=selected,random_probabilities=dict(zip(profile,probabilities)),
            plan_sha256=sha256(a.output/'plan.json'),source_sha256=plan['source_sha256'],policy_sha256=plan['policy_sha256'],holdout_evaluated=False,
            next_step='Review development tradeoffs, freeze the final protocol/source/baselines, then run fresh holdout once. No automatic holdout access.')
        (a.output/'DEVELOPMENT_CANDIDATE.json').write_text(json.dumps(candidate,indent=2)+'\n')
        status('completed',cases=len(results),holdout_evaluated=False)
        (a.output/'COMPLETED.json').write_text(json.dumps(dict(cases=len(results),holdout_evaluated=False)))
    except BaseException as error:status('failed',error=repr(error));raise


if __name__=='__main__':main()
