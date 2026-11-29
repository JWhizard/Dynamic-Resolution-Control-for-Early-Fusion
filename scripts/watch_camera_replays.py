"""Summarize the bounded camera replay block after its process exits."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--input',type=Path,required=True);p.add_argument('--repo',type=Path,required=True);a=p.parse_args()
    while True:
        try:state=json.loads((a.input/'status.json').read_text())
        except (OSError,json.JSONDecodeError):time.sleep(10);continue
        if state.get('stage')=='completed':break
        if state.get('stage')=='failed':print('Replay failure retained:',state,flush=True);return
        time.sleep(30)
    output=a.repo/'results/processed/camera_replays_20261129'
    subprocess.run([sys.executable,'-m','experiments.report_camera_replays','--input',str(a.input),'--output',str(output)],cwd=a.repo,check=True)
    checklist=a.repo/'docs/EMCH585_PROJECT_TODO.txt';original=checklist.read_text()
    updated=original.replace('[~] Complete repeated camera replay trials with explicit source/wall-clock duration.',
        '[x] Complete repeated camera replay trials with explicit source/wall-clock duration.')
    if checklist.read_text()==original:
        checklist.write_text(updated);(a.repo.parent/'TODO/EMCH585_PROJECT_TODO.txt').write_text(updated)
    print('Camera replay report complete; sparse single-scene/label limitations retained.',flush=True)


if __name__=='__main__':main()
