"""Gate a detector+AdaScale engine before timing.

1. Detections must match the previously gated detector-only engine on the same
   inputs (class-aware count equality at confidence .10, IoU >= .90, score error
   <= .02; degenerate-aware for the Torchvision families, as in their gates).
2. The in-graph regressor value must match a PyTorch CPU reference of the same
   frozen backbone and regressor within .02, with the same decoded scale.
Inputs: the 17 saved M3FD gate inputs plus the first frame of each KAIST sequence.
"""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from experiments.adascale import SCALES, ScaleRegressor, decode
from experiments.adascale_backend import Detector
from experiments.evaluate_families import sha256
from experiments.validate_family_trt import match_degenerate
from experiments.validate_tensorrt import match
from experiments.train_adascale import Frozen
from live_dashboard import fuse_frames


def main():
    p = argparse.ArgumentParser(__doc__)
    for key in ['engine', 'inputs', 'output']:
        p.add_argument('--' + key, type=Path, required=True)
    p.add_argument('--baseline-engine', type=Path)
    p.add_argument('--baseline-adapter')
    p.add_argument('--reference', choices=['engine', 'pytorch'], default='engine',
                   help='pytorch: compare detections with the PyTorch CPU checkpoint (no earlier engine exists)')
    p.add_argument('--manifests', type=Path, nargs='+', required=True)
    a = p.parse_args()
    if a.output.exists():
        p.error('preserve previous validation')
    torch.set_num_threads(4)
    config = json.loads(a.engine.read_text()); family = config['family']
    reference = Frozen(family, config['checkpoint'], 'cpu')
    if a.reference == 'engine':
        baseline_config = json.loads(a.baseline_engine.read_text())
        if baseline_config['checkpoint_sha256'] != config['checkpoint_sha256']:
            raise ValueError('baseline and AdaScale engines use different checkpoints')
        import importlib
        module, factory = a.baseline_adapter.split(':')
        baseline = getattr(importlib.import_module(module), factory)(a.baseline_engine, 'tensorrt')
        expect = lambda frame, scale: np.asarray(baseline.infer(frame, scale)).reshape(-1, 6)
    else:
        baseline_config = dict(engine_sha256=None)
        expect = lambda frame, scale: np.asarray(reference.detect(np.ascontiguousarray(frame), scale)[0]).reshape(-1, 6)
    candidate = Detector(a.engine)
    saved = torch.load(config['regressor'], map_location='cpu', weights_only=True)
    head = ScaleRegressor(saved['channels']); head.load_state_dict(saved['state']); head.eval()
    frames = []
    stored = np.load(a.inputs, allow_pickle=False)
    frames += [(k, stored[k]) for k in stored.keys()]
    for manifest in a.manifests:
        first = json.loads(manifest.read_text())['frames'][0]
        rgb, ir = [cv2.imread(str(manifest.parent / first[s])) for s in ['rgb', 'thermal']]
        frames.append((f"kaist:{manifest.parent.name}:{first['id']}", fuse_frames(rgb, ir)[0]))
    matcher = match if family == 'yolo' else match_degenerate
    rows = []
    for key, frame in frames:
        for scale in SCALES:
            expected = expect(frame, scale)
            actual = candidate.infer(frame, scale)
            with torch.no_grad():
                cpu = float(head(reference.features([np.ascontiguousarray(frame)], scale))[0])
            gpu = candidate.last_scale_signal
            row = dict(key=key, resolution=scale, detections=matcher(expected, actual, .1),
                       scale_cpu=cpu, scale_gpu=gpu, scale_abs_error=abs(cpu - gpu),
                       decoded_cpu=decode(cpu, scale), decoded_gpu=decode(gpu, scale))
            row['passed'] = row['detections']['passed'] and row['scale_abs_error'] <= .02 and row['decoded_cpu'] == row['decoded_gpu']
            rows.append(row)
            print(key, scale, row['passed'], round(row['scale_abs_error'], 5), flush=True)
    passed = all(r['passed'] for r in rows)
    result = dict(passed=passed, family=family, engine_sha256=config['engine_sha256'],
                  baseline_engine_sha256=baseline_config['engine_sha256'], checkpoint_sha256=config['checkpoint_sha256'],
                  regressor_sha256=config['regressor_sha256'], inputs_sha256=sha256(a.inputs),
                  validator_source_sha256=sha256(__file__),
                  gate=dict(confidence=.1, minimum_iou=.9, maximum_score_error=.02, equal_detection_counts=True,
                            degenerate_aware=family != 'yolo', maximum_scale_abs_error=.02, same_decoded_scale=True),
                  max_scale_abs_error=max(r['scale_abs_error'] for r in rows), comparisons=len(rows), rows=rows,
                  detection_reference=a.reference,
                  limitations=['Agreement with the previously gated detector-only engine on sampled inputs; that engine passed the PyTorch/AP gate.'
                               if a.reference == 'engine' else 'Agreement with the PyTorch CPU checkpoint on sampled inputs.'])
    a.output.write_text(json.dumps(result, indent=2))
    candidate.close()
    print('PASSED', passed, flush=True)
    if not passed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
