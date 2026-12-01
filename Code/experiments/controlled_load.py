"""Bounded owned CPU/GPU workers for intervention experiments."""
import argparse
import os
import time


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--kind',choices=['cpu','gpu'],required=True)
    p.add_argument('--core',type=int,required=True);p.add_argument('--seconds',type=float,default=1200)
    a=p.parse_args();os.sched_setaffinity(0,{a.core});end=time.monotonic()+a.seconds
    if a.kind=='cpu':
        print('ready',flush=True)
        while time.monotonic()<end:pass
    else:
        import torch
        torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
        x=torch.randn((2048,2048),device='cuda:0');y=torch.empty_like(x)
        torch.mm(x,x,out=y);torch.cuda.synchronize();print('ready',flush=True)
        while time.monotonic()<end:
            start=time.monotonic()
            # Approximately 90% active duty; report observations, not a promise
            # about the utilization the driver ultimately measures.
            while time.monotonic()-start<.018:
                torch.mm(x,x,out=y);torch.cuda.synchronize()
            time.sleep(max(0,.020-(time.monotonic()-start)))


if __name__=='__main__':main()
