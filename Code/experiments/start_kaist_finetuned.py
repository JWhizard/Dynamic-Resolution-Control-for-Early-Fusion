"""KAIST-fine-tuned Jetson study (configs/protocols/kaist_finetuned_protocol_20261202.json).

All 16 official KAIST test videos, 20 Hz latest-due replay, 100 ms budget, threads
4->1->4 on cores 8-11. Three KAIST-fine-tuned detectors (seed 42), each deployed as one
gated engine that outputs detections and the AdaScale scale value; every policy runs
that same engine (fixed and guarded ignore the scale output). Policies and repeats are
read from the frozen protocol; jobs run in one seeded, shuffled session.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import shutil
import subprocess
import sys

PREVIOUS = Path('/media/imsel/4TBSSD/EMCH585_Artifacts/kaist_long_video_20261118/plan.json')
CODE = Path(__file__).resolve().parents[1]
PROTOCOL = CODE / 'configs/protocols/kaist_finetuned_protocol_20261202.json'
PROTOCOL_SHA256 = '507df39b9272fa791a3fe1d0852cbdf0bc29c4bcf17e396fbeda386c7eae4f0e'
NAMES = {'yolo': 'yolo26n_ms_kaist', 'fasterrcnn': 'fasterrcnn_kaist', 'retinanet': 'retinanet_kaist'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--engines', type=Path, required=True, help='directory with <family>/engine.json and <family>_gate.json')
    p.add_argument('--inventory', type=Path, required=True, help='prepare_kaist_video inventory.json for all 16 videos')
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args()
    if sha(PROTOCOL) != PROTOCOL_SHA256:
        raise ValueError('frozen protocol changed')
    protocol = json.loads(PROTOCOL.read_text())['jetson_study']
    previous = json.loads(PREVIOUS.read_text())
    controller = previous['controller'].replace('/home/imsel/EMCH585_Workspace/Dynamic-Resolution-Control-for-Early-Fusion/', str(CODE) + '/')
    if sha(controller) != previous['controller_sha256']:
        raise ValueError('controller changed')
    sequences = json.loads(a.inventory.read_text())['sequences']
    if len(sequences) != 16 or sum(s['frames'] for s in sequences) != 45140:
        raise ValueError('expected all 16 official test videos (45,140 frames)')
    models = [dict(name=NAMES[f], engine=str((a.engines / f / 'engine.json').resolve()),
                   adapter='experiments.adascale_backend:create', validation=str((a.engines / f'{f}_gate.json').resolve()))
              for f in ['yolo', 'fasterrcnn', 'retinanet']]
    jobs = [dict(model=m['name'], sequence=s['sequence'], policy=policy, condition='thread_reduction', repeat=r)
            for m in models for s in sequences for policy in protocol['policies'] for r in range(protocol['repeats'][policy])]
    random.Random(20261202).shuffle(jobs)
    plan = dict(previous, created_utc=datetime.now(timezone.utc).isoformat(), models=models, sequences=sequences, jobs=jobs,
                controller=controller, dataset='KAIST, all 16 official test videos (set06-set11), full length',
                protocol_file=str(PROTOCOL), protocol_sha256=PROTOCOL_SHA256, policy_names=protocol['policies'],
                long_video_protocol=dict(protocol, seed=20261202, unique_pairs=45140, budget_ms=previous['budget_ms']))
    for k in ['frames_per_sequence', 'unique_pairs', 'limitations', 'protocol']:
        plan.pop(k, None)
    hours = sum(next(s['frames'] for s in sequences if s['sequence'] == j['sequence']) for j in jobs) / 20 / 3600
    print(json.dumps(dict(jobs=len(jobs), replay_hours=round(hours, 1), output=str(a.output)), indent=2), flush=True)
    if a.dry_run:
        return
    root = a.output.resolve(); root.mkdir(parents=True, exist_ok=False)
    (root / 'plan.json').write_text(json.dumps(plan, indent=2))
    shutil.copytree(CODE / 'experiments', root / 'source' / 'experiments', ignore=shutil.ignore_patterns('__pycache__'))
    subprocess.run([sys.executable, '-m', 'experiments.run_kaist_video', '--plan', str(root / 'plan.json'),
                    '--output', str(root / 'runs')], check=True, cwd=CODE)


if __name__ == '__main__':
    main()
