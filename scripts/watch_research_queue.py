"""Persist research status, archive completed stages, and summarize contention."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--host',required=True);p.add_argument('--remote-root',required=True)
    p.add_argument('--controller-root',required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--repo',type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    inventory={'queue':('research','queue_status.json'),'detail':('research','detail/status.json'),
        'contention':('research','contention/status.json'),'stock':('research','stock/status.json'),'p2':('research','p2/status.json'),
        'stock_evaluation':('research','stock_evaluation/status.json'),'p2_evaluation':('research','p2_evaluation/status.json'),
        'controller_queue':('controller','queue_status.json'),'controller':('controller','development/status.json'),
        'approxdet':('research','approxdet_compatibility/status.json')}
    code='''import json,pathlib,sys
roots={'research':pathlib.Path(sys.argv[1]),'controller':pathlib.Path(sys.argv[2])};out={}
for name,(root,path) in json.loads(sys.argv[3]).items():
 p=roots[root]/path
 if p.exists():
  try:out[name]=json.loads(p.read_text())
  except json.JSONDecodeError:pass
print(json.dumps(out))
'''
    command=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10',a.host,
        'python3 -c '+shlex.quote(code)+' '+shlex.quote(a.remote_root)+' '+shlex.quote(a.controller_root)+' '+shlex.quote(json.dumps(inventory))]
    archived=set(json.loads((a.output/'archived.json').read_text())) if (a.output/'archived.json').exists() else set()
    stages={'detail':'detail','contention':'contention','stock':'stock','p2':'p2','stock_evaluation':'stock_evaluation','p2_evaluation':'p2_evaluation','approxdet':'approxdet_compatibility','controller':'development'}
    while True:
        try:
            state=json.loads(subprocess.run(command,check=True,capture_output=True,text=True,timeout=30).stdout)
            tmp=a.output/'status.tmp';tmp.write_text(json.dumps(state,indent=2));tmp.replace(a.output/'status.json')
            live=a.repo.parent/'TODO/RESEARCH_QUEUE_STATUS.json';tmp=live.with_suffix('.tmp');tmp.write_text(json.dumps(state,indent=2));tmp.replace(live)
            # Large archive reads must not add our own disk/network contention
            # while any timed GPU stage is still running.
            safe_to_archive=(state.get('controller_queue',{}).get('stage') in ['completed','failed','dependency_failed']
                             or state.get('queue',{}).get('stage') in ['failed','dependency_failed'])
            for name,path in stages.items():
                if not safe_to_archive:continue
                if name in archived or state.get(name,{}).get('stage') not in ['completed','compatibility_passed']:continue
                remote=a.controller_root if name=='controller' else a.remote_root
                destination=a.output/name
                subprocess.run(['rsync','-a','--exclude=data','--exclude=*.cache','-e','ssh -o BatchMode=yes',
                    a.host+':'+remote+'/'+path+'/',str(destination)+'/'],check=True)
                archived.add(name);(a.output/'archived.json').write_text(json.dumps(sorted(archived),indent=2)+'\n')
                print('Archived',name,flush=True)
            report=a.repo/'results/processed/contention_20261129'
            if 'contention' in archived and not report.exists():
                subprocess.run([sys.executable,'-m','experiments.report_contention','--input',str(a.output/'contention'),'--output',str(report)],cwd=a.repo,check=True)
            controller_report=a.repo/'results/processed/reliability_development_20261129'
            if 'controller' in archived and not controller_report.exists():
                subprocess.run([sys.executable,'-m','experiments.report_reliability','--input',str(a.output/'controller'),'--output',str(controller_report)],cwd=a.repo,check=True)
            if safe_to_archive:
                checklist=a.repo/'docs/EMCH585_PROJECT_TODO.txt';original=checklist.read_text();updated=original
                if report.exists() and (report/'validation.json').exists():
                    updated=updated.replace('[~] Complete actual CPU/GPU contention tests across all three detector families.',
                        '[x] Complete actual CPU/GPU contention tests across all three detector families.')
                if {'stock','p2','stock_evaluation','p2_evaluation'}.issubset(archived):
                    updated=updated.replace('[~] Complete bounded stock/P2 detector-refinement comparisons on train/validation.',
                        '[x] Complete bounded stock/P2 detector-refinement comparisons on train/validation.')
                if 'controller' in archived:
                    updated=updated.replace('[~] Validate the experimental probing controller and its no-probe/random controls.\n    Prototype and targeted tests ready; eight development cases run after refinements.',
                        '[x] Complete development validation of the probing controller and its controls.\n    Eight cases completed; inspect the candidate/tradeoffs in the local archive.\n    Final protocol freeze and fresh holdout evaluation remain open.')
                if updated!=original and checklist.read_text()==original:
                    checklist.write_text(updated);(a.repo.parent/'TODO/EMCH585_PROJECT_TODO.txt').write_text(updated)
            if state.get('controller_queue',{}).get('stage')=='completed' and 'controller' in archived:
                print('All queued software stages completed; holdout remains sealed.',flush=True);break
            if state.get('queue',{}).get('stage') in ['failed','dependency_failed']:
                print('Queue failed; evidence retained for follow-up.',flush=True);break
        except (subprocess.SubprocessError,OSError,json.JSONDecodeError) as error:
            (a.output/'watch_error.txt').write_text(repr(error));print('Retry',repr(error),flush=True)
        time.sleep(30)


if __name__=='__main__':main()
