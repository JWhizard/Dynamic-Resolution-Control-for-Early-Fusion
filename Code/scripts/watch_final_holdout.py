"""Monitor the existing final job, then archive after timed work finishes."""
import argparse
import json
from pathlib import Path
import subprocess
import time

HOST='whisenaj@10.173.92.11'
REMOTE='/mnt/12TB_Drive/whisenaj/EMCH585_training/final_holdout_20261129'
STUDY='/mnt/12TB_Drive/whisenaj/EMCH585_training/rgbt_tiny_yolo_20261123/study'


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    while True:
        status=json.loads(subprocess.check_output(['ssh','-o','BatchMode=yes',HOST,'cat '+REMOTE+'/frozen/launcher_status.json'],text=True,timeout=30))
        temp=a.output/'status.tmp';temp.write_text(json.dumps(status,indent=2));temp.replace(a.output/'status.json')
        if status['stage']=='failed':
            print('Final job failed; preserve evidence and require mechanical review. No relaunch.',flush=True);return
        if status['stage']=='completed':break
        time.sleep(30)
    subprocess.run(['rsync','-a','--exclude=__pycache__','-e','ssh -o BatchMode=yes',HOST+':'+REMOTE+'/',str(a.output)+'/'],check=True)
    splits=a.output/'split_references';splits.mkdir(exist_ok=True)
    for filename in ['holdout_manifest.json','holdout_annotations.json']:
        subprocess.run(['scp',HOST+':'+STUDY+'/'+filename,str(splits/filename)],check=True)
    (a.output/'ARCHIVED.json').write_text(json.dumps(dict(stage='archived_after_final_timing',remote=REMOTE),indent=2)+'\n')
    print('Final raw archive complete:',a.output,flush=True)


if __name__=='__main__':main()
