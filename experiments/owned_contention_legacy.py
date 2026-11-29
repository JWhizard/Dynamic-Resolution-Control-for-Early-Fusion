"""Drop-in ApproxDet contention launcher with cleanup restricted to owned children.

Install only into an isolated upstream copy's utils_approxdet directory. This
changes process ownership and CPU placement, not the scheduler/model assets.
Python3.7 compatible. No process-pattern kill commands are used.
"""
import argparse
import atexit
import os
from pathlib import Path
import subprocess
import sys


_owned=[]
_WORKER_ROOT=Path(__file__).resolve().parent


def contention_generator_kill():
    while _owned:
        child=_owned.pop()
        if child.poll() is None:child.terminate()
        try:child.wait(timeout=5)
        except subprocess.TimeoutExpired:child.kill();child.wait(timeout=5)


def contention_generator_launch(cpu_level,memory_bandwidth_level,gpu_level):
    if cpu_level not in range(7) or not 0<=memory_bandwidth_level<=18000 or gpu_level not in [0,1,10,20,30,40,50,60,70,80,90,99]:
        raise ValueError('Invalid upstream contention level')
    if gpu_level and not os.environ.get('CUDA_VISIBLE_DEVICES','').startswith('GPU-'):
        raise ValueError('GPU contention requires an explicitly assigned GPU UUID')
    contention_generator_kill();cores=sorted(os.sched_getaffinity(0))
    if len(cores)<max(1,cpu_level):raise ValueError('Not enough allowed CPU cores for this original case')
    try:
        occupied=0
        if gpu_level:
            _owned.append(subprocess.Popen(['taskset','-c',str(cores[0]),sys.executable,
                str(_WORKER_ROOT/'contention_module_gpu.py'),'--GPU',str(gpu_level)]));occupied=1
        count=max(1,cpu_level-occupied) if memory_bandwidth_level else max(0,cpu_level-occupied)
        binary=_WORKER_ROOT/'contention_module_memory_bandwidth.o'
        if count and not binary.is_file():raise ValueError('Compile the original memory worker in this isolated copy first')
        for i in range(count):
            bandwidth=max(1,int(memory_bandwidth_level/count))
            _owned.append(subprocess.Popen(['taskset','-c',str(cores[(i+occupied)%len(cores)]),str(binary),str(bandwidth)]))
    except BaseException:
        contention_generator_kill();raise


atexit.register(contention_generator_kill)


if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('--CPU',type=int,default=0);p.add_argument('--GPU',type=int,default=0);p.add_argument('--Memory',type=int,default=0)
    a=p.parse_args();contention_generator_launch(a.CPU,a.Memory,a.GPU)
    try:
        for child in _owned:child.wait()
    finally:contention_generator_kill()
