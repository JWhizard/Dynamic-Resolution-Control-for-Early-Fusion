"""Offline KAIST MR^-2 for one checkpoint on the standard test-all-20 frames (GPU workstation).

Runs the PyTorch detector on all 2,252 improved-annotation test frames at each input
size, keeps 'People' detections (score >= 0.001) as KAIST 'person', writes the result
files in the reference COCO-results format, and scores them with experiments.kaist_mr.
No fitting or selection uses these frames.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np

from experiments.kaist_mr import evaluate, image_names

PEOPLE = 4


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--family', required=True, choices=['yolo', 'fasterrcnn', 'retinanet'])
    p.add_argument('--weights', type=Path, required=True)
    p.add_argument('--kaist-root', type=Path, required=True)
    p.add_argument('--annotations', type=Path, required=True, help='KAIST_annotation.json (improved test-all-20)')
    p.add_argument('--scales', type=int, nargs='+', default=[480, 544, 576, 640])
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', default='cuda:0')
    a = p.parse_args()
    from experiments.train_adascale import Frozen
    a.output.mkdir(parents=True, exist_ok=False)
    detector = Frozen(a.family, a.weights, a.device)
    names = image_names(a.annotations)
    results = {s: [] for s in a.scales}
    started = time.monotonic()
    for image_id, name in enumerate(names):
        s_, v_, i_ = name.split('/')
        rgb = cv2.imread(str(a.kaist_root / 'images' / s_ / v_ / 'visible' / f'{i_}.jpg'))
        ir = cv2.imread(str(a.kaist_root / 'images' / s_ / v_ / 'lwir' / f'{i_}.jpg'), cv2.IMREAD_GRAYSCALE)
        if rgb is None or ir is None or rgb.shape[:2] != ir.shape:
            raise ValueError('missing pair ' + name)
        frame = np.ascontiguousarray(np.dstack([rgb, ir]))
        for s in a.scales:
            dets = detector.detect(frame, s)[0]
            for x1, y1, x2, y2, score, cls in dets:
                if int(cls) == PEOPLE and score >= .001:
                    results[s].append(dict(image_id=image_id, category_id=1, bbox=[float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                                           score=float(score)))
        if image_id % 500 == 0:
            print(json.dumps(dict(done=image_id, total=len(names), seconds=time.monotonic() - started)), flush=True)
    summary = dict(family=a.family, weights=str(a.weights), weights_sha256=hashlib.sha256(a.weights.read_bytes()).hexdigest(),
                   annotations_sha256=hashlib.sha256(a.annotations.read_bytes()).hexdigest(), frames=len(names), scores={})
    for s, rows in results.items():
        path = a.output / f'detections_{s}.json'
        path.write_text(json.dumps(rows))
        for i, r in enumerate(rows):
            r['id'] = i + 1
        summary['scores'][str(s)] = evaluate(a.annotations, rows)
        print(s, summary['scores'][str(s)], flush=True)
    (a.output / 'mr.json').write_text(json.dumps(summary, indent=2) + '\n')


if __name__ == '__main__':
    main()
