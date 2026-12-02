"""Head-to-head KAIST study: AdaScale re-implementation vs. fixed and guarded policies.

Same frozen protocol as the November 18 long-video study: six full KAIST test
sequences, 20 Hz arrival replay with latest-due input, 100 ms service budget,
CPU preprocessing threads 4->1->4, four allowed cores, causal scoring. Baselines
use the original gated detector-only engines; AdaScale uses the gated
detector+regressor engine, so its regressor cost is charged. All policies run in
this one session, in a seeded random order, so they share thermal/background state.
No KAIST data is used for fitting or selection.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import shutil
import subprocess
import sys
from experiments.evaluate_families import sha256

PREVIOUS = Path('/media/imsel/4TBSSD/EMCH585_Artifacts/kaist_long_video_20261118/plan.json')
CODE = Path(__file__).resolve().parents[1]
POLICIES = ['fixed:576', 'fixed:640', 'guarded', 'adascale']


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--engines', type=Path, required=True, help='directory with <family>/engine.json and <family>_gate.json')
    a = p.parse_args()
    root = a.output.resolve(); root.mkdir(parents=True, exist_ok=False)
    plan = json.loads(PREVIOUS.read_text())
    rename = {'/home/imsel/EMCH585_Workspace/Dynamic-Resolution-Control-for-Early-Fusion/': str(CODE) + '/'}
    fix = lambda s: next((s.replace(k, v) for k, v in rename.items() if s.startswith(k)), s)
    models = []
    for model in plan['models']:
        models.append({k: fix(v) if isinstance(v, str) else v for k, v in model.items()})
    family = {'yolo26n_ms': 'yolo', 'fasterrcnn': 'fasterrcnn', 'retinanet': 'retinanet'}
    for model in list(models):
        f = family[model['name']]
        models.append(dict(name=model['name'] + '_adascale', engine=str(a.engines / f / 'engine.json'),
                           adapter='experiments.adascale_backend:create', validation=str(a.engines / (f + '_gate.json'))))
    plan['models'] = models
    plan['controller'] = fix(plan['controller'])
    if sha256(plan['controller']) != plan['controller_sha256']:
        raise ValueError('controller changed')
    jobs = []
    for model in [m for m in models if not m['name'].endswith('_adascale')]:
        for sequence in plan['sequences']:
            for policy in POLICIES:
                name = model['name'] + ('_adascale' if policy == 'adascale' else '')
                jobs.append(dict(model=name, sequence=sequence['sequence'], policy=policy, condition='thread_reduction'))
    protocol = dict(plan['long_video_protocol'], primary_policies=POLICIES, control_policies=[], seed=20261201,
                    comparison='AdaScale re-implementation head-to-head; same session, same arrivals, budget and thread trace.',
                    adascale_training='M3FD grouped train split labels/regressor; epoch selected on grouped validation split; no KAIST fitting.')
    random.Random(protocol['seed']).shuffle(jobs)
    plan.update(created_utc=datetime.now(timezone.utc).isoformat(), jobs=jobs, long_video_protocol=protocol,
                dataset='KAIST full versions of six previously selected official test sequences (same as 20261118 study)')
    (root / 'plan.json').write_text(json.dumps(plan, indent=2))
    shutil.copytree(CODE / 'experiments', root / 'source' / 'experiments', ignore=shutil.ignore_patterns('__pycache__'))
    print(json.dumps(dict(jobs=len(jobs), output=str(root)), indent=2), flush=True)
    subprocess.run([sys.executable, '-m', 'experiments.run_kaist_video', '--plan', str(root / 'plan.json'),
                    '--output', str(root / 'runs')], check=True, cwd=CODE)


if __name__ == '__main__':
    main()
