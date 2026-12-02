"""Isolated GPU-execute cost of the in-graph AdaScale regressor on the Jetson.

Interleaves the gated detector-only engine and the detector+regressor engine on
one KAIST frame at each resolution (warmup, then alternating timed calls) and
reports median TensorRT event time per call.
"""
import argparse
import importlib
import json
from pathlib import Path
import cv2
import numpy as np
from experiments.adascale import SCALES
from experiments.adascale_backend import Detector
from live_dashboard import fuse_frames


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--pairs', nargs='+', required=True, help='family=baseline_engine.json,adapter,adascale_engine.json')
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--repeats', type=int, default=200)
    a = p.parse_args()
    first = json.loads(a.manifest.read_text())['frames'][0]
    frame = fuse_frames(*[cv2.imread(str(a.manifest.parent / first[k])) for k in ['rgb', 'thermal']])[0]
    rows = []
    for spec in a.pairs:
        family, rest = spec.split('='); base_path, adapter, ada_path = rest.split(',')
        module, factory = adapter.split(':')
        base = getattr(importlib.import_module(module), factory)(Path(base_path), 'tensorrt'); ada = Detector(Path(ada_path))
        gpu = lambda d: d.last_stage_ms.get('gpu_execute_ms')
        for scale in SCALES:
            for _ in range(20):
                base.infer(frame, scale); ada.infer(frame, scale)
            b, s = [], []
            for _ in range(a.repeats):
                base.infer(frame, scale); b.append(gpu(base)); ada.infer(frame, scale); s.append(gpu(ada))
            rows.append(dict(family=family, resolution=scale, repeats=a.repeats, baseline_ms=float(np.median(b)),
                             adascale_ms=float(np.median(s)), baseline_p90_ms=float(np.percentile(b, 90)),
                             adascale_p90_ms=float(np.percentile(s, 90))))
            print(json.dumps(rows[-1]), flush=True)
        ada.close()
        if hasattr(base, 'close'):
            base.close()
    a.output.write_text(json.dumps(dict(rows=rows, frame=first['id'], manifest=str(a.manifest),
                                        note='Median TensorRT event time of execute only; excludes CPU pre/post-processing.'), indent=2))


if __name__ == '__main__':
    main()
