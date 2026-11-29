"""Two bounded, development-only refinement arms with a shared warm start."""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import shutil
import time

import torch
from ultralytics import YOLO,settings

from common.repro import set_global_seed
from experiments.evaluate_families import sha256
from fusion.paired_dataset import PairedFusionTrainer


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--source-study',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--arm',choices=['stock','p2'],required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    if not torch.cuda.is_available():raise RuntimeError('CUDA training required')
    source_plan=json.loads((a.source_study/'plan.json').read_text());initial=json.loads((a.source_study/'BEST_MODEL.json').read_text())
    if source_plan['holdout_unlocked'] or sha256(initial['checkpoint'])!=initial['sha256']:raise ValueError('Source protocol/checkpoint mismatch')
    for key in ['wandb','comet','mlflow','clearml','neptune','hub','sync']:
        if key in settings:settings.update({key:False})
    for name in ['dataset.yaml','train_manifest.json','val_manifest.json','val_annotations.json']:
        shutil.copy2(a.source_study/name,a.output/name)
    plan=dict(source_plan,created_utc=datetime.now(timezone.utc).isoformat(),refinement_arm=a.arm,
        initial_weights=initial['checkpoint'],initial_weights_sha256=initial['sha256'],holdout_unlocked=False,
        training=dict(epochs=12,max_hours=.75,batch=16,workers=4,patience=6,lr0=.0001,
            lrf=.01,optimizer='AdamW',weight_decay=.0005,warmup_epochs=3,multi_scale_sizes=[480,544,576,640],imgsz=640),
        scope='Exploratory equal-budget stock continuation versus P2 warm start; no test access. Architecture and transfer structure differ; this is not a single-factor causal proof.')
    (a.output/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    set_global_seed(42);torch.set_num_threads(4);os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[-8:])
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    source=YOLO(initial['checkpoint']).model.float();source_stem=source.model[0].conv.weight.detach().cpu().clone()
    if a.arm=='p2':
        import yaml
        architecture=Path(__file__).parents[1]/'configs/models/yolo26n-p2-4ch.yaml'
        spec=yaml.safe_load(architecture.read_text());spec.update(nc=7,scale='n',channels=4)
        config=a.output/'yolo26n-p2-target.yaml';config.write_text(yaml.safe_dump(spec,sort_keys=False))
        model=YOLO(config)
    else:model=YOLO(initial['checkpoint'])
    trainer=type('PairedRefinementTrainer',(PairedFusionTrainer,),dict(ms_sizes=(480,544,576,640),warm_start=initial['checkpoint'] if a.arm=='p2' else None))
    started=[None]
    def status(stage,**fields):
        row=dict(stage=stage,utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),arm=a.arm,**fields)
        tmp=a.output/'status.tmp';tmp.write_text(json.dumps(row,indent=2));tmp.replace(a.output/'status.json');print(json.dumps(row),flush=True)
    def verify(t):
        stem=t.model.model[0].conv.weight.detach().cpu()
        if not torch.equal(stem,source_stem):raise ValueError('Pretrained four-channel stem was not preserved')
        if t.model.model[-1].nc!=7 or len(t.model.stride)!=(4 if a.arm=='p2' else 3):raise ValueError('Class/stride mismatch')
        for split,loader in [('train',t.train_loader),('val',t.test_loader)]:
            frames=json.loads((a.output/(split+'_manifest.json')).read_text())['frames']
            expected={f['sequence']+'__'+Path(f['rgb']).stem for f in frames}
            if {Path(f).stem for f in loader.dataset.im_files}!=expected:raise ValueError('Unexpected loader split')
        if t.train_loader.dataset[0]['img'].shape[0]!=4:raise ValueError('Not a paired four-channel loader')
        (a.output/'PREFLIGHT.json').write_text(json.dumps(dict(stem_preserved=True,strides=t.model.stride.tolist(),classes=t.data['names'],holdout_loaded=False),indent=2))
    def begin(t):started[0]=time.monotonic();status('training',epoch=0)
    def batch(t):
        if time.monotonic()-started[0]>.75*3600:t.stop=True
    def epoch(t):
        row=dict(epoch=t.epoch+1,fitness=float(t.fitness),best_fitness=float(t.best_fitness),elapsed_hours=(time.monotonic()-started[0])/3600)
        with (a.output/'epochs.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        status('epoch_completed',**row)
    model.add_callback('on_pretrain_routine_end',verify);model.add_callback('on_train_start',begin)
    model.add_callback('on_train_batch_end',batch);model.add_callback('on_fit_epoch_end',epoch)
    status('initializing');model.train(data=str(a.output/'dataset.yaml'),trainer=trainer,
        project=str(a.output),name='training',exist_ok=False,resume=False,device='0',seed=42,deterministic=True,
        epochs=12,batch=16,imgsz=640,workers=4,optimizer='AdamW',lr0=.0001,lrf=.01,cos_lr=True,weight_decay=.0005,
        warmup_epochs=3,patience=6,mosaic=0.,mixup=0.,scale=.2,amp=True,cache=False,plots=True,
        hsv_h=.015,hsv_s=.7,hsv_v=.4,fliplr=.5,flipud=0,copy_paste=0,translate=.1)
    checkpoint=a.output/'best_frozen.pt';shutil.copy2(model.trainer.best,checkpoint)
    best=dict(checkpoint=str(checkpoint),sha256=sha256(checkpoint),classes=source_plan['classes'],channels=4,
        plan_sha256=sha256(a.output/'plan.json'),selection='Validation mAP50–95 at640; development only',arm=a.arm)
    (a.output/'BEST_MODEL.json').write_text(json.dumps(best,indent=2)+'\n');status('completed',**best)


if __name__=='__main__':main()
