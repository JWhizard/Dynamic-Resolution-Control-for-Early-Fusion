"""Fine-tune the M3FD four-channel YOLO26n on the KAIST training split (workstation GPU only).

Recipe is the frozen RGBT-Tiny target recipe (AdamW, lr0 1e-3, cosine, multi-scale
480-640, no mosaic/mixup) with a shorter epoch budget because KAIST has ~20k frames.
The six-class head is kept; KAIST person is trained as M3FD 'People'. The epoch is
selected by Ultralytics validation fitness on whole held-out training videos; the
official test sets are never loaded.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil

import torch
import ultralytics
from ultralytics import YOLO, settings

from common.repro import set_global_seed
from experiments.evaluate_families import sha256
from fusion.paired_dataset import make_paired_trainer

RECIPE = dict(epochs=30, patience=10, batch=16, workers=6, optimizer='AdamW', lr0=.001, lrf=.01, weight_decay=.0005,
              warmup_epochs=2, imgsz=640, multi_scale_sizes=[480, 544, 576, 640], mosaic=0.0, mixup=0.0, scale=.2, amp=True)


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--prepared', type=Path, required=True)
    p.add_argument('--init', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--seed', type=int, default=42)
    a = p.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('Training requires workstation CUDA')
    if ultralytics.__version__ != '8.4.14':
        raise ValueError('Use the frozen Ultralytics 8.4.14 environment')
    a.output.mkdir(parents=True, exist_ok=False)
    for key in ['wandb', 'comet', 'mlflow', 'clearml', 'neptune', 'hub', 'sync']:
        if key in settings:
            settings.update({key: False})
    set_global_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    model = YOLO(str(a.init))
    names = [model.names[i] for i in range(len(model.names))]
    plan = json.loads((a.prepared / 'plan.json').read_text())
    if names != plan['class_names']:
        raise ValueError(f'class order differs: {names}')
    meta = dict(created_utc=datetime.now(timezone.utc).isoformat(), recipe=RECIPE, seed=a.seed, init=str(a.init),
                init_sha256=sha256(a.init), prepared_plan_sha256=sha256(a.prepared / 'plan.json'),
                source_sha256=sha256(__file__), gpu=torch.cuda.get_device_name(), test_data_loaded=False)
    (a.output / 'metadata.json').write_text(json.dumps(meta, indent=2) + '\n')

    def epoch_end(trainer):
        row = dict(epoch=trainer.epoch + 1, fitness=float(trainer.fitness or 0), metrics={k: float(v) for k, v in trainer.metrics.items()},
                   utc=datetime.now(timezone.utc).isoformat())
        with (a.output / 'epochs.jsonl').open('a') as f:
            f.write(json.dumps(row) + '\n')
        print(json.dumps(row), flush=True)
    model.add_callback('on_fit_epoch_end', epoch_end)
    r = RECIPE
    model.train(data=str(a.prepared / 'dataset.yaml'), trainer=make_paired_trainer(r['multi_scale_sizes']),
                project=str(a.output), name='train', exist_ok=False, resume=False, device='0', seed=a.seed,
                deterministic=True, epochs=r['epochs'], batch=r['batch'], imgsz=r['imgsz'], workers=r['workers'],
                optimizer=r['optimizer'], lr0=r['lr0'], lrf=r['lrf'], weight_decay=r['weight_decay'],
                warmup_epochs=r['warmup_epochs'], cos_lr=True, patience=r['patience'], mosaic=r['mosaic'],
                mixup=r['mixup'], scale=r['scale'], amp=r['amp'], cache=False, plots=False, save=True, val=True,
                hsv_h=.015, hsv_s=.7, hsv_v=.4, fliplr=.5, flipud=0, copy_paste=0, translate=.1)
    best = Path(model.trainer.best)
    if not best.is_file():
        raise ValueError('no validation-selected checkpoint')
    shutil.copy2(best, a.output / 'best.pt')
    (a.output / 'BEST.json').write_text(json.dumps(dict(checkpoint=str(a.output / 'best.pt'), sha256=sha256(a.output / 'best.pt'),
                                                        selection='Ultralytics validation fitness (0.1 mAP50 + 0.9 mAP50-95) on held-out training videos'), indent=2) + '\n')
    print('done', flush=True)


if __name__ == '__main__':
    main()
