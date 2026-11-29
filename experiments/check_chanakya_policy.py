"""Check the upstream policy API with synthetic states and random initialization.

This is not an original-case evaluation or a trained Chanakya baseline. Optional
Captum dependencies are installed in a separate target directory, not the active
project environment.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--upstream',type=Path,required=True)
    p.add_argument('--deps',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False);os.environ['MPLBACKEND']='Agg';sys.path[:0]=[str(a.deps),str(a.upstream/'scale')]
    import numpy as np
    import torch
    from RL_gpu import MultiOutputMAB
    from rl_configs import mab_configs
    torch.manual_seed(42);np.random.seed(42);torch.set_num_threads(2)
    config=mab_configs['frcnn_esp_256'];policy=MultiOutputMAB(config,device='cpu');actions=[]
    for state in [np.zeros(16),np.ones(16),np.linspace(-1,1,16)]:
        action=policy.act(state,test_phase=True)
        if not all(0<=value<len(config['actions'][i][1]) for i,value in enumerate(action)):raise ValueError('Invalid upstream action')
        actions.append([int(value) for value in action])
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    result=dict(stage='policy_api_compatibility_passed',source_sha256=sha(Path(__file__)),
        upstream_policy_sha256=sha(a.upstream/'scale/RL_gpu.py'),upstream_config_sha256=sha(a.upstream/'scale/rl_configs.py'),
        python=sys.version,torch=torch.__version__,numpy=np.__version__,seed=42,device='CPU',
        state_size=16,action_dimensions=[len(choices) for _,choices in config['actions']],fixture_actions=actions,
        trained_policy_loaded=False,original_case_executed=False,
        bundled_policy_checkpoint_count=len(list(a.upstream.rglob('*.qmodel.pth'))),
        scope='Upstream constructor/action API only on three synthetic states. Random network, no training, reward, camera or detection performance claim.')
    (a.output/'status.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
