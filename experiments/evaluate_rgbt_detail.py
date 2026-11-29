"""Predeclared higher-detail development comparison; no holdout access or fitting."""
import argparse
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
from fusion.high_detail import ACTIONS,infer
from fusion.preprocess import load_model


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--study',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--nvml-index',type=int,default=3)
    p.add_argument('--actions',nargs='+',choices=ACTIONS,default=list(ACTIONS))
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    best=json.loads((a.study/'BEST_MODEL.json').read_text())
    if sha256(best['checkpoint'])!=best['sha256']:raise ValueError('Checkpoint changed')
    prepared=json.loads((a.study/'plan.json').read_text())
    if prepared['holdout_unlocked']:raise ValueError('Requires a sealed holdout')
    frames=json.loads((a.study/'val_manifest.json').read_text())['frames']
    gt=json.loads((a.study/'val_annotations.json').read_text())
    actions=list(a.actions);random.Random(42).shuffle(actions)
    plan=dict(created_utc=datetime.now(timezone.utc).isoformat(),actions=actions,seed=42,checkpoint=best,
        val_manifest_sha256=sha256(a.study/'val_manifest.json'),gt_sha256=sha256(a.study/'val_annotations.json'),
        source_sha256=sha256(__file__),engine_sha256=sha256(Path(__file__).parents[1]/'fusion/high_detail.py'),
        fitting=False,holdout_evaluated=False,classes=prepared['classes'],budget_ms=25,
        purpose='Development detector action comparison before controller design; no new test claims',
        tile_contract='2x2 overlapping 384x320 crops for native640x512; each served at640; reject internal32px edge centers; class-aware NMS IoU.5; global top300',
        selection='Keep all outcomes. Rank validation AP and pedestrian recall with measured costs; no automatic holdout unlock.',
        warmup_per_action=10,device=str(torch.cuda.get_device_name()),repetitions=1,
        timing='Offline serial decode, H2D, detector/crop/merge, D2H, synchronization. NVML device energy; not real-time drops.')
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[-4:]);torch.set_num_threads(4);torch.set_num_interop_threads(1);cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    plan['cpu_affinity']=sorted(os.sched_getaffinity(0))
    (a.output/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    def status(stage,**fields):
        row=dict(stage=stage,utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),**fields)
        tmp=a.output/'status.tmp';tmp.write_text(json.dumps(row,indent=2));tmp.replace(a.output/'status.json');print(json.dumps(row),flush=True)
    def pixels(frame):
        rgb=cv2.imread(frame['rgb']);ir=cv2.imread(frame['thermal'],0)
        if rgb is None or ir is None or rgb.shape[:2]!=ir.shape:raise ValueError('Invalid development pair')
        return np.ascontiguousarray(np.dstack([rgb,ir]))
    status('loading_model');model=load_model(best['checkpoint'],'cuda:0');counter=GPUCounter(a.nvml_index)
    profile_frame=json.loads((a.study/'train_manifest.json').read_text())['frames'][0]
    first=torch.from_numpy(pixels(profile_frame)).to('cuda:0');warmup={}
    for action in actions:
        start=time.monotonic()
        for _ in range(10):infer(model,first,action).cpu();torch.cuda.synchronize()
        warmup[action]=time.monotonic()-start
    (a.output/'warmup.json').write_text(json.dumps(warmup,indent=2))
    results=[]
    try:
        for action in actions:
            predictions=[];costs=[];e0=counter.energy();start=time.monotonic()
            for i,frame in enumerate(frames,1):
                before=time.monotonic();image=pixels(frame)
                det=infer(model,torch.from_numpy(image).to('cuda:0'),action).cpu().numpy();torch.cuda.synchronize()
                elapsed=(time.monotonic()-before)*1000
                if not np.isfinite(det).all():raise ValueError('Nonfinite detection')
                costs.append(dict(image_id=frame['image_id'],sequence=frame['sequence'],service_ms=elapsed))
                for x1,y1,x2,y2,confidence,cls in det:
                    predictions.append(dict(image_id=frame['image_id'],category_id=int(cls),bbox=[float(x1),float(y1),float(x2-x1),float(y2-y1)],score=float(confidence)))
                if i%250==0:status('inference',action=action,frames=i,total=len(frames),completed=len(results))
            seconds=time.monotonic()-start;joules=counter.energy()-e0;tag=action.replace(':','-')
            (a.output/(tag+'_predictions.json')).write_text(json.dumps(predictions))
            (a.output/(tag+'_costs.json')).write_text(json.dumps(costs))
            status('scoring',action=action,completed=len(results));metrics=score(gt,predictions);metrics.update(person_recall(gt,predictions))
            values=[x['service_ms'] for x in costs]
            row=dict(action=action,metrics=metrics,mean_ms=float(np.mean(values)),p95_ms=float(np.percentile(values,95)),
                p99_ms=float(np.percentile(values,99)),over_budget_fraction=float(np.mean(np.array(values)>25)),J_per_frame=joules/len(frames),frames=len(frames),seconds=seconds)
            results.append(row);(a.output/'summary.json').write_text(json.dumps(results,indent=2)+'\n')
        status('completed',actions=len(results),holdout_evaluated=False)
        (a.output/'COMPLETED.json').write_text(json.dumps(dict(actions=len(results),holdout_evaluated=False)))
    except BaseException as error:
        status('failed',error=repr(error));raise


if __name__=='__main__':main()
