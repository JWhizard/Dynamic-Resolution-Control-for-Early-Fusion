"""A systemd timer checks live queues and resumes authorized research work."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shlex
import subprocess


HOST = 'whisenaj@10.173.92.11'
BASE = '/mnt/12TB_Drive/whisenaj/EMCH585_training'
REMOTE_ROOTS = {
    'research': BASE + '/research_followup_20261129',
    'controller': BASE + '/controller_followup_20261129',
}


def next_action(snapshot):
    """Never start finalization while either queue could still be active."""
    if snapshot.get('final_started'):
        final=snapshot.get('final',{})
        if final.get('stage')=='completed':return 'finish_deliverables'
        if final.get('stage')=='failed' or not snapshot.get('final_alive'):return 'investigate_final'
        return 'wait'
    for name in ['research', 'controller']:
        queue = snapshot.get(name, {})
        if not queue or queue.get('stage') in {'failed', 'dependency_failed'}:
            return 'investigate'
        if queue.get('stage') != 'completed' and not snapshot.get(name + '_alive'):
            return 'investigate'
    if all(snapshot[n]['stage'] == 'completed' for n in ['research', 'controller']):
        return 'finalize'
    return 'wait'


def atomic_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--state-dir', type=Path, required=True)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    args.state_dir.mkdir(parents=True, exist_ok=True)
    lock = (args.state_dir / 'check.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print('Previous follow-up is active; no overlapping run.', flush=True)
        return
    if (args.state_dir / 'SOFTWARE_COMPLETE.json').exists():
        print('Authorized software stages complete; physical work remains separate.', flush=True)
        return
    code = '''import json,pathlib,sys
out={}
for name,root in json.loads(sys.argv[1]).items():
 p=pathlib.Path(root)/'queue_status.json'
 if not p.exists():continue
 state=json.loads(p.read_text());out[name]=state
 pid=state.get('pid');cmd=pathlib.Path('/proc')/str(pid)/'cmdline'
 out[name+'_alive']=bool(pid and cmd.exists() and b'run_research_queue' in cmd.read_bytes())
root=pathlib.Path('/mnt/12TB_Drive/whisenaj/EMCH585_training/final_holdout_20261129/frozen')
out['final_started']=(root/'LAUNCH_STARTED.json').exists() or (root/'final/RUN_STARTED.json').exists()
if (root/'launcher_status.json').exists():
 state=json.loads((root/'launcher_status.json').read_text());out['final']=state
 pid=state.get('pid');cmd=pathlib.Path('/proc')/str(pid)/'cmdline'
 out['final_alive']=bool(pid and cmd.exists() and b'run_final_holdout' in cmd.read_bytes())
if (root/'final/status.json').exists():out['final_evaluation']=json.loads((root/'final/status.json').read_text())
print(json.dumps(out))
'''
    command = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', HOST,
               'python3 -c ' + shlex.quote(code) + ' ' + shlex.quote(json.dumps(REMOTE_ROOTS))]
    now = datetime.now(timezone.utc).isoformat()
    try:
        snapshot = json.loads(subprocess.run(command, check=True, capture_output=True,
                                            text=True, timeout=45).stdout)
    except (subprocess.SubprocessError, OSError, json.JSONDecodeError) as error:
        atomic_json(args.state_dir / 'status.json', {
            'checked_utc': now, 'action': 'retry_connection_next_check', 'error': str(error)})
        print('Remote check failed; preserved jobs and will retry next interval.', flush=True)
        return
    action = next_action(snapshot)
    record = {'checked_utc': now, 'action': action, 'queues': snapshot}
    atomic_json(args.state_dir / 'status.json', record)
    with (args.state_dir / 'checks.jsonl').open('a') as log:
        log.write(json.dumps(record) + '\n')
    print(json.dumps(record), flush=True)
    if args.check_only or action == 'wait':
        return
    prompt = (args.repo / 'docs/RESEARCH_AUTOMATION_INSTRUCTIONS.md').read_text()
    prompt += '\n\nLive queue check:\n' + json.dumps(record, indent=2)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    events = args.state_dir / (stamp + '.events.jsonl')
    answer = args.state_dir / (stamp + '.md')
    # The systemd service and this file lock serialize agent turns. No model
    # override or changes to the user's stored Codex configuration are needed.
    command = [str(Path.home() / '.local/bin/codex'), 'exec',
               '--sandbox', 'danger-full-access', '-c', 'approval_policy="never"',
               '--color', 'never', '--json', '-C', str(args.repo),
               '-o', str(answer), '-']
    with events.open('x') as log:
        result = subprocess.run(command, input=prompt, text=True,
                                stdout=log, stderr=subprocess.STDOUT,
                                env=dict(os.environ, OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2'))
    record.update(agent_returncode=result.returncode, answer=str(answer), events=str(events),
                  finished_utc=datetime.now(timezone.utc).isoformat())
    atomic_json(args.state_dir / 'status.json', record)
    if result.returncode:
        raise SystemExit(result.returncode)


if __name__ == '__main__':
    main()
