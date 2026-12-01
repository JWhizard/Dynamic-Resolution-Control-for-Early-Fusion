"""Durable one-time launcher; validation smoke must pass before holdout access."""
import argparse
from datetime import datetime,timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

UUID='GPU-c1ac767b-2eb6-6a70-6409-44664d62ef58'


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--frozen',type=Path,required=True);a=p.parse_args()
    root=a.frozen
    lock=(root/'launcher.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    with (root/'LAUNCH_STARTED.json').open('x') as f:
        json.dump(dict(pid=os.getpid(),utc=datetime.now(timezone.utc).isoformat()),f)
    def status(stage,**fields):
        value=dict(stage=stage,pid=os.getpid(),utc=datetime.now(timezone.utc).isoformat(),**fields)
        temporary=root/'launcher_status.tmp';temporary.write_text(json.dumps(value,indent=2));temporary.replace(root/'launcher_status.json')
        print(json.dumps(value),flush=True)
    base=Path('/mnt/12TB_Drive/whisenaj/EMCH585_training')
    for queue in ['research_followup_20261129','controller_followup_20261129']:
        if json.loads((base/queue/'queue_status.json').read_text())['stage']!='completed':
            raise ValueError('Prior queue incomplete')
    observations=0
    while observations<3:
        apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'],text=True).splitlines()
        observations=observations+1 if UUID not in {s.strip() for s in apps} else 0
        status('waiting_for_idle_gpu',observations=observations)
        if observations<3:time.sleep(20)
    settings=root/'settings';settings.mkdir(exist_ok=False)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=UUID,CUDA_DEVICE_ORDER='PCI_BUS_ID',YOLO_CONFIG_DIR=str(settings),PYTHONHASHSEED='42',CUBLAS_WORKSPACE_CONFIG=':4096:8',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',WANDB_MODE='disabled',COMET_MODE='DISABLED')
    source=json.loads((root/'FINAL_PROTOCOL.json').read_text())['source']
    for split in ['val','holdout']:
        status('running',split=split)
        with (root/(split+'.log')).open('x') as log:
            result=subprocess.run([sys.executable,'-u','-m','experiments.final_holdout','evaluate','--frozen',str(root),'--split',split],cwd=source,env=env,stdout=log,stderr=subprocess.STDOUT)
        if result.returncode:
            status('failed',split=split,returncode=result.returncode);return
        directory=root/('validation_smoke' if split=='val' else 'final')
        if not (directory/'COMPLETED.json').exists():raise ValueError('Missing completion record')
    status('completed',holdout_evaluated=True)


if __name__=='__main__':main()
