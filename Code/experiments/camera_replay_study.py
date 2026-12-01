"""Repeated replay of the new ten-minute camera capture; no accuracy scoring."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import random
import subprocess
import urllib.request


def api(payload=None):
    request=urllib.request.Request('http://127.0.0.1:5000/api/'+('control' if payload is not None else 'status'),
        data=json.dumps(payload).encode() if payload is not None else None,headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(request,timeout=10) as response:return json.load(response)


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--models',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False);manifest=json.loads(a.manifest.read_text());models=json.loads(a.models.read_text())['models']
    jobs=[dict(model=m,repetition=r,mode='offline') for m in models for r in range(3)]
    jobs += [dict(model=next(m for m in models if m['family']=='yolo'),repetition=r,mode='realtime') for r in range(3)]
    random.Random(20261129).shuffle(jobs)
    plan=dict(created_utc=datetime.now(timezone.utc).isoformat(),manifest=str(a.manifest),manifest_sha256=hashlib.sha256(a.manifest.read_bytes()).hexdigest(),
        jobs=jobs,budget_ms=50,cpu_threads=4,seed=20261129,source_frames=len(manifest['frames']),source_span_s=manifest['frames'][-1]['timestamp_s'],
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),source='New M364C ten-minute current-view capture, paired within50ms',
        scope='Nine full offline replays (three families×three fresh processes) and three ten-minute wall-clock YOLO replays using retained pair arrival times.',
        limitations=['No human labels or accuracy claim','Sparse retained pair arrivals; not full camera-frame-rate throughput',
            'Same scene and frames reused, not independent environmental coverage','Offline wall time differs from source duration',
            'Realtime runs use recorded paired arrivals, not a live camera delivery test','Three repeats do not establish universally stable p99',
            'Whole-host named-rail energy includes C++ acquisition and other shared services'])
    (a.output/'plan.json').write_text(json.dumps(plan,indent=2)+'\n');original=api();results=[]
    try:
        if original['running']:api(dict(running=False))
        for index,job in enumerate(jobs):
            model=job['model'];tag=f"{model['name']}_{job['mode']}_rep{job['repetition']}"
            (a.output/'status.json').write_text(json.dumps(dict(stage='running',completed=index,total=len(jobs),job=tag),indent=2))
            path=a.output/(tag+'.json')
            command=['bash','scripts/gpu_python.sh','-m','experiments.run','--manifest',str(a.manifest),'--output',str(path),
                '--weights',model['engine'],'--adapter',model['adapter'],'--device','tensorrt','--policy','fixed:576',
                '--thread-trace','4,4,4','--mode',job['mode'],'--budget-ms','50','--seed',str(job['repetition'])]
            with (a.output/(tag+'.log')).open('x') as log:subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
            record=json.loads(path.read_text());results.append(dict(job=job,summary=record['summary'],
                dropped_frames=record['dropped_frames'],processed_frames=record['processed_frames'],input_frames=record['input_frames'],
                warmup_and_profile_ms=record['warmup_and_profile_ms']))
            (a.output/'summary.json').write_text(json.dumps(results,indent=2)+'\n')
        (a.output/'COMPLETED.json').write_text(json.dumps(dict(jobs=len(results),labeled=False)))
        (a.output/'status.json').write_text(json.dumps(dict(stage='completed',completed=len(results),total=len(jobs))))
    except BaseException as error:
        (a.output/'status.json').write_text(json.dumps(dict(stage='failed',error=repr(error),completed=len(results)),indent=2));raise
    finally:
        if original['running'] and not api()['running']:api(dict(running=True))


if __name__=='__main__':main()
