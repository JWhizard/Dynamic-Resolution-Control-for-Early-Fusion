"""Fresh-process repeated labeled M3FD validation tests under actual contention."""
import argparse
from collections import Counter
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import random
import select
import subprocess
import sys
import time

import cv2
import numpy as np
import torch

from experiments.detector_families import Detector,NAMES
from experiments.evaluate_families import annotations,score,sha256
from experiments.matched_platform_cost import GPUCounter
from experiments.policies import ACTIONS,Policy
from experiments.resources import stop_workers
from fusion.preprocess import load_model,detect


def telemetry(index):
    data=subprocess.check_output(['nvidia-smi',f'--id={index}','--query-gpu=uuid,utilization.gpu,memory.used,temperature.gpu,power.draw','--format=csv,noheader'],text=True).strip()
    return dict(nvidia_smi=data,utc=datetime.now(timezone.utc).isoformat())


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--model-plan',type=Path);p.add_argument('--splits',type=Path);p.add_argument('--data-root',type=Path)
    p.add_argument('--controller',type=Path);p.add_argument('--nvml-index',type=int,default=3);p.add_argument('--job',type=int)
    a=p.parse_args()
    if a.job is not None:return run_job(a.output,a.job)
    a.output.mkdir(parents=True,exist_ok=False)
    spec=json.loads(a.splits.read_text());ids=spec['splits']['val'];frames=[];images=[];gtrows=[]
    for i,stem in enumerate(sorted(ids,key=lambda k:(str(spec['groups'][k]),k)),1):
        rgb=a.data_root/'Vis'/(stem+'.png');ir=a.data_root/'Ir'/(stem+'.png')
        image=cv2.imread(str(rgb));h,w=image.shape[:2]
        frames.append(dict(id=i,stem=stem,group=str(spec['groups'][stem]),rgb=str(rgb),thermal=str(ir)))
        images.append(dict(id=i,width=w,height=h));gtrows+=annotations((a.data_root/'labels_yolo'/(stem+'.txt')).read_text(),i,w,h,len(gtrows)+1)
    gt=dict(info={},images=images,annotations=gtrows,categories=[dict(id=i+1,name=n) for i,n in enumerate(NAMES)])
    models=json.loads(a.model_plan.read_text())['models']
    jobs=[dict(model=m,policy=p,condition=c,repetition=r) for m in models for p in ['fixed:576','guarded'] for c in ['quiet','cpu','gpu'] for r in range(3)]
    random.Random(20261129).shuffle(jobs)
    plan=dict(created_utc=datetime.now(timezone.utc).isoformat(),jobs=jobs,frames=frames,split='M3FD validation only',
        split_sha256=sha256(a.splits),controller=str(a.controller),controller_sha256=sha256(a.controller),
        budget_ms=25,nvml_index=a.nvml_index,source_sha256=sha256(__file__),worker_sha256=sha256(Path(__file__).with_name('controlled_load.py')),
        repetitions=3,cpu_threads=4,seed=20261129,holdout_evaluated=False,
        intervention='quiet/active/quiet frame thirds, two CPU workers on inference cores or one GPU matmul worker on the same UUID; quiet controls have no workers',
        measurement='Offline serial JPEG/PNG decoding, transfer, inference, policy update. Intervention setup separate. Device energy includes contender. No streaming/drop claims.',
        independent_units='Original grouped still-image validation pairs; repetitions reuse these inputs and do not add independent scenes.')
    (a.output/'plan.json').write_text(json.dumps(plan,indent=2)+'\n');(a.output/'ground_truth.json').write_text(json.dumps(gt))
    results=[]
    for index,job in enumerate(jobs):
        with (a.output/f'job_{index:03d}.log').open('x') as log:
            subprocess.run([sys.executable,'-u','-m','experiments.contention_study','--output',str(a.output),'--job',str(index)],stdout=log,stderr=subprocess.STDOUT,check=True)
        record=json.loads((a.output/f'job_{index:03d}.json').read_text());results.append({k:v for k,v in record.items() if k not in ['rows','predictions']})
        (a.output/'summary.json').write_text(json.dumps(results,indent=2)+'\n')
        (a.output/'status.json').write_text(json.dumps(dict(stage='running',completed=index+1,total=len(jobs),latest=job),indent=2))
        print('Completed',index+1,'/',len(jobs),flush=True)
    (a.output/'COMPLETED.json').write_text(json.dumps(dict(jobs=len(results),holdout_evaluated=False)))
    (a.output/'status.json').write_text(json.dumps(dict(stage='completed',completed=len(results),total=len(jobs))))


def run_job(output,index):
    plan=json.loads((output/'plan.json').read_text());job=plan['jobs'][index];entry=job['model'];frames=plan['frames']
    if sha256(entry['checkpoint'])!=entry['checkpoint_sha256'] or sha256(plan['controller'])!=plan['controller_sha256']:raise ValueError('Frozen artifact mismatch')
    cores=sorted(os.sched_getaffinity(0));inference_cores=cores[-4:];worker_core=cores[-5]
    os.sched_setaffinity(0,inference_cores);torch.set_num_threads(4);torch.set_num_interop_threads(1);cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    if entry['family']=='yolo':
        model=load_model(entry['checkpoint'],'cuda:0');infer=lambda image,r:detect(model,torch.from_numpy(image).to('cuda:0'),r,conf=.001).cpu().numpy()
    else:
        model=Detector(entry['checkpoint'],'cuda:0');infer=model.infer
    def pixels(frame):
        rgb=cv2.imread(frame['rgb']);ir=cv2.imread(frame['thermal'],0)
        if rgb is None or ir is None or rgb.shape[:2]!=ir.shape:raise ValueError('Invalid input pair')
        return np.ascontiguousarray(np.dstack([rgb,ir]))
    first=pixels(frames[0]);profile={};profile_start=time.monotonic()
    for res in ACTIONS:
        values=[]
        for _ in range(10):
            start=time.monotonic();infer(first,res);torch.cuda.synchronize();values.append((time.monotonic()-start)*1000)
        profile[res]=float(np.median(values[-5:]))
    profile_ms=(time.monotonic()-profile_start)*1000
    policy=Policy(job['policy'],budget_ms=25,controller=Path(plan['controller']))
    if policy.guarded:policy.cost.update(profile)
    if policy.sequence:policy.sequence.groups={str(f['id']):f['group'] for f in frames}
    rows=[];predictions=[];workers=[];previous_phase=None;states=[];counter=GPUCounter(plan['nvml_index']);start=time.monotonic();energy_start=counter.energy()
    try:
        for i,frame in enumerate(frames):
            phase=min(2,i*3//len(frames));setup=time.monotonic()
            if phase!=previous_phase:
                stop_workers(workers);workers=[]
                if phase==1 and job['condition']!='quiet':
                    cores_for_workers=inference_cores[:2] if job['condition']=='cpu' else [worker_core]
                    for core in cores_for_workers:
                        cmd=[sys.executable,'-u','-m','experiments.controlled_load','--kind',job['condition'],'--core',str(core),'--seconds','1200']
                        # subprocesses inherit a restricted affinity; widen just their
                        # affinity through taskset's explicit argument before exec.
                        child=subprocess.Popen(['taskset','-c',str(core),*cmd],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
                        workers.append(child);ready,_,_=select.select([child.stdout],[],[],30)
                        if not ready or child.stdout.readline().strip()!='ready':raise RuntimeError('Contention worker did not become ready')
                states.append(dict(phase=phase,worker_pids=[w.pid for w in workers],telemetry=telemetry(plan['nvml_index'])))
            setup_ms=(time.monotonic()-setup)*1000;previous_phase=phase
            before=time.monotonic();image=pixels(frame);res=policy.choose(str(frame['id']))
            detections=infer(image,res);torch.cuda.synchronize();inferred=time.monotonic()
            policy.update(str(frame['id']),detections,res,(inferred-before)*1000);service_ms=(time.monotonic()-before)*1000
            rows.append(dict(image_id=frame['id'],group=frame['group'],phase=phase,resolution=res,service_ms=service_ms,
                controller_update_ms=(time.monotonic()-inferred)*1000,intervention_setup_ms=setup_ms))
            for x1,y1,x2,y2,confidence,cls in detections:
                predictions.append(dict(image_id=frame['id'],category_id=int(cls)+1,bbox=[float(x1),float(y1),float(x2-x1),float(y2-y1)],score=float(confidence)))
    finally:stop_workers(workers)
    joules=counter.energy()-energy_start;seconds=time.monotonic()-start
    gt=json.loads((output/'ground_truth.json').read_text());metrics=score(gt,predictions);phase_results={}
    for phase in range(3):
        chosen=[r for r in rows if r['phase']==phase];ids={r['image_id'] for r in chosen};values=[r['service_ms'] for r in chosen]
        tiny=dict(gt,images=[im for im in gt['images'] if im['id'] in ids],annotations=[b for b in gt['annotations'] if b['image_id'] in ids])
        phase_results[phase]=dict(frames=len(chosen),mean_ms=float(np.mean(values)),p95_ms=float(np.percentile(values,95)),
            over_budget_fraction=float(np.mean(np.array(values)>25)),metrics=score(tiny,[p for p in predictions if p['image_id'] in ids]))
    record=dict(job=job,metrics=metrics,phases=phase_results,profile_ms=profile_ms,profile=profile,phase_states=states,
        seconds=seconds,J_per_frame=joules/len(frames),energy_scope='NVML GPU device including owned GPU contender',
        cpu_affinity=inference_cores,resolution_mix=dict(Counter(r['resolution'] for r in rows)),rows=rows,predictions=predictions)
    (output/f'job_{index:03d}.json').write_text(json.dumps(record))


if __name__=='__main__':main()
