"""Offline per-frame scale oracle on KAIST test videos (GPU workstation).

For every frame of every selected test video, run the detector at each of the four
input sizes, compute the AdaScale label loss (Eqs. 1-2, experiments.adascale) against
the ground truth, and keep the detections of the scale with the lowest loss (ties go
to the smaller scale; frames without people therefore take 480 px). Offline COCO
person AP (crowd-ignore conventions of prepare_kaist_video) is then computed per
video for the oracle and for each fixed size, and macro-averaged over videos.
The oracle uses test labels and is an upper bound, never a deployable policy.
"""
import argparse
import contextlib
import hashlib
import io
import json
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import cv2
import numpy as np

from experiments.adascale import SCALES, foreground_losses, optimal_scale

PEOPLE = 4


def ground_truth(xml_path):
    """Person boxes (x1,y1,x2,y2) valid unless difficult; people/person?/cyclist/difficult are crowd-ignore."""
    tree = ET.fromstring(xml_path.read_bytes())
    w, h = int(tree.findtext('size/width')), int(tree.findtext('size/height'))
    valid, ignore = [], []
    for obj in tree.findall('object'):
        name = obj.findtext('name'); b = obj.find('bndbox')
        x, y, bw, bh = [float(b.findtext(k)) for k in ['x', 'y', 'w', 'h']]
        x1, y1, x2, y2 = max(0, x), max(0, y), min(w, x + bw), min(h, y + bh)
        if x2 <= x1 or y2 <= y1:
            continue
        (valid if name == 'person' and obj.findtext('difficult', '0') != '1' else ignore).append([x1, y1, x2, y2])
    return np.array(valid).reshape(-1, 4), np.array(ignore).reshape(-1, 4)


def coco_ap(frames):
    """frames: list of (valid, ignore, detections[N,6]) -> COCO AP (IoU .50:.95) for person."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    images, anns, dets = [], [], []
    for i, (valid, ignore, d) in enumerate(frames):
        images.append(dict(id=i, width=640, height=512))
        for crowd, boxes in [(0, valid), (1, ignore)]:
            for x1, y1, x2, y2 in boxes:
                anns.append(dict(id=len(anns) + 1, image_id=i, category_id=1, bbox=[x1, y1, x2 - x1, y2 - y1],
                                 area=(x2 - x1) * (y2 - y1), iscrowd=crowd))
        for x1, y1, x2, y2, s, c in d:
            if int(c) == PEOPLE:
                dets.append(dict(image_id=i, category_id=1, bbox=[float(x1), float(y1), float(x2 - x1), float(y2 - y1)], score=float(s)))
    if not any(a['iscrowd'] == 0 for a in anns):
        return float('nan')
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(); gt.dataset = dict(info={}, images=images, annotations=anns, categories=[dict(id=1, name='person')]); gt.createIndex()
        if not dets:
            return 0.0
        e = COCOeval(gt, gt.loadRes(dets), 'bbox'); e.evaluate(); e.accumulate(); e.summarize()
    return float(e.stats[0])


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--family', required=True, choices=['yolo', 'fasterrcnn', 'retinanet'])
    p.add_argument('--weights', type=Path, required=True)
    p.add_argument('--kaist-root', type=Path, required=True)
    p.add_argument('--selection', type=Path, required=True, help='kaist_selection output (all test videos)')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', default='cuda:0')
    a = p.parse_args()
    from experiments.train_adascale import Frozen
    a.output.mkdir(parents=True, exist_ok=False)
    detector = Frozen(a.family, a.weights, a.device)
    selection = json.loads(a.selection.read_text())
    started = time.monotonic(); rows = []
    for seq in selection['sequences']:
        per = {s: [] for s in SCALES}; oracle = []; choice = []
        for name in seq['frames']:
            path = Path(name); s_, v_ = path.parts[:2]
            rgb = cv2.imread(str(a.kaist_root / 'images' / s_ / v_ / 'visible' / f'{path.name}.jpg'))
            ir = cv2.imread(str(a.kaist_root / 'images' / s_ / v_ / 'lwir' / f'{path.name}.jpg'), cv2.IMREAD_GRAYSCALE)
            frame = np.ascontiguousarray(np.dstack([rgb, ir]))
            valid, ignore = ground_truth(a.kaist_root / 'annotations-xml-new-sanitized' / s_ / v_ / f'{path.name}.xml')
            dets = {s: detector.detect(frame, s)[0] for s in SCALES}
            dets = {s: d[d[:, 5] == PEOPLE] for s, d in dets.items()}
            losses = {s: foreground_losses(d, valid, np.full(len(valid), PEOPLE)) for s, d in dets.items()}
            best = optimal_scale(losses)[0]
            for s in SCALES:
                per[s].append((valid, ignore, dets[s]))
            oracle.append((valid, ignore, dets[best])); choice.append(best)
        row = dict(sequence=seq['sequence'], environment=seq['environment'], frames=len(seq['frames']),
                   oracle_AP=coco_ap(oracle), **{f'fixed_{s}_AP': coco_ap(per[s]) for s in SCALES},
                   oracle_share={str(s): choice.count(s) / len(choice) for s in SCALES},
                   oracle_mean_px=float(np.mean(choice)), seconds=time.monotonic() - started)
        rows.append(row); print(json.dumps(row), flush=True)
        with (a.output / 'sequences.jsonl').open('a') as f:
            f.write(json.dumps(row) + '\n')
    keys = ['oracle_AP'] + [f'fixed_{s}_AP' for s in SCALES]
    summary = dict(family=a.family, weights=str(a.weights), weights_sha256=hashlib.sha256(a.weights.read_bytes()).hexdigest(),
                   selection_sha256=hashlib.sha256(a.selection.read_bytes()).hexdigest(), sequences=len(rows),
                   frames=sum(r['frames'] for r in rows),
                   macro={k: float(np.nanmean([r[k] for r in rows])) for k in keys},
                   oracle_mean_px=float(np.average([r['oracle_mean_px'] for r in rows], weights=[r['frames'] for r in rows])),
                   rule=__doc__)
    (a.output / 'oracle.json').write_text(json.dumps(summary, indent=2) + '\n')
    print('DONE', json.dumps(summary['macro']), flush=True)


if __name__ == '__main__':
    main()
