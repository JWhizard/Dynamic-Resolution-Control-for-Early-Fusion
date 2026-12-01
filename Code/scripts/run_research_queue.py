"""Execute frozen research jobs serially after the prior GPU task finishes."""
import argparse
from datetime import datetime,timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--plan',type=Path,required=True);a=p.parse_args()
    plan=json.loads(a.plan.read_text());root=a.plan.parent
    lock=(root/'queue.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    def status(stage,**fields):
        record=dict(stage=stage,utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),**fields)
        tmp=root/'queue_status.tmp';tmp.write_text(json.dumps(record,indent=2));tmp.replace(root/'queue_status.json');print(json.dumps(record),flush=True)
    while True:
        dependency=Path(plan['wait_for'])
        ready=dependency.is_file()
        if ready and plan.get('wait_for_stage'):
            state=json.loads(dependency.read_text())
            if state.get('stage')=='failed':
                status('dependency_failed',dependency=str(dependency));return
            ready=state.get('stage')==plan['wait_for_stage']
        if ready:break
        status('waiting_for_dependency',dependency=str(dependency));time.sleep(20)
    uuid=plan['gpu_uuid'];observations=0
    while observations<3:
        apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'],text=True).splitlines()
        observations=observations+1 if uuid not in {s.strip() for s in apps} else 0
        status('waiting_for_idle_gpu',observations=observations)
        if observations<3:time.sleep(20)
    settings=root/'settings';settings.mkdir(exist_ok=True)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid,CUDA_DEVICE_ORDER='PCI_BUS_ID',YOLO_CONFIG_DIR=str(settings),
        PYTHONHASHSEED='42',CUBLAS_WORKSPACE_CONFIG=':4096:8',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',WANDB_MODE='disabled',COMET_MODE='DISABLED')
    results=[]
    for index,job in enumerate(plan['jobs']):
        status('running',job=job['name'],index=index,total=len(plan['jobs']))
        with (root/(job['name']+'.log')).open('x') as log:
            result=subprocess.run([sys.executable,'-u','-m',job['module'],*job['args']],cwd=plan['source'],env=env,stdout=log,stderr=subprocess.STDOUT)
        results.append(dict(name=job['name'],returncode=result.returncode))
        (root/'queue_results.json').write_text(json.dumps(results,indent=2)+'\n')
        if result.returncode:
            status('failed',job=job['name'],returncode=result.returncode,results=results);return
    status('completed',results=results,holdout_evaluated=False,
        next_step='Review validation-only candidates, finalize the probing policy and preregister final holdout scoring. No automatic holdout unlock.')


if __name__=='__main__':main()
