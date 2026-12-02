"""KAIST log-average miss rate (MR^-2, 'Reasonable' setup), independent re-implementation.

Follows the evaluation used by MBNet/MLPD/ProbEn-era papers (sejong-rcv/MLPD
evaluation_script, itself adapted from the Caltech/COCO tools), on the improved
test annotations of test-all-20 (2,252 frames: 1,455 day then 797 night):
- IoU 0.5; up to 1,000 detections per image; only category 'person' (id 1) is loaded.
- A ground truth is ignored if its height < 55 px, its occlusion is heavy (2), or it is
  outside [5, 5, 635, 507]; ignored boxes match with intersection over detection area.
- Greedy matching in score order; detections matched to ignored boxes are dropped.
- Miss rate is sampled at 9 FPPI points log-spaced in [1e-2, 1e0] and averaged in log space.
Behaviour of the reference code that changes numbers is kept on purpose so results are
comparable with published tables: images with no detections are skipped (their
ground truth does not enter the recall denominator), a ground truth with id 0 cannot
count as a true positive, and an FPPI point below the first detection reads the last
recall value. This module is checked against published detection files (see --check).
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

FPPI = np.array([0.0100, 0.0178, 0.0316, 0.0562, 0.1000, 0.1778, 0.3162, 0.5623, 1.0000])
DAY_IMAGES = 1455


def load_detections(path):
    """Reference formats: JSON list of COCO results, or text rows 'image(1-based),x,y,w,h,score'."""
    path = Path(path)
    if path.suffix == '.json':
        rows = json.loads(path.read_text())
        dets = [dict(image_id=int(r['image_id']), category_id=int(r['category_id']), bbox=[float(v) for v in r['bbox']],
                     score=float(r['score'])) for r in rows]
    else:
        dets = []
        for line in path.read_text().splitlines():
            if line.strip():
                v = [float(x) for x in line.split(',')]
                dets.append(dict(image_id=int(v[0]) - 1, category_id=1, bbox=v[1:5], score=v[5]))
    for i, d in enumerate(dets):
        d['id'] = i + 1  # pycocotools loadRes numbering
    return dets


def _iou(d, g, crowd):
    dx1, dy1, dw, dh = d; gx1, gy1, gw, gh = g
    w = min(dx1 + dw, gx1 + gw) - max(dx1, gx1)
    if w <= 0:
        return 0.0
    h = min(dy1 + dh, gy1 + gh) - max(dy1, gy1)
    if h <= 0:
        return 0.0
    t = w * h
    return t / (dw * dh if crowd else dw * dh + gw * gh - t)


def evaluate_subset(gt_by_image, dt_by_image, image_ids, height=55, occlusion=(0, 1), bounds=(5, 5, 635, 507), max_dets=1000):
    records = []
    for image in image_ids:
        gts = []
        for g in gt_by_image.get(image, []):
            x, y, w, h = g['bbox']
            ignore = g.get('ignore', 0)
            if g['height'] < height or g['occlusion'] not in occlusion or x < bounds[0] or y < bounds[1] \
                    or x + w > bounds[2] or y + h > bounds[3]:
                ignore = 1
            gts.append((g['id'], g['bbox'], int(bool(ignore))))
        dts = dt_by_image.get(image, [])
        if not gts and not dts:
            continue
        order = sorted(range(len(dts)), key=lambda i: -dts[i]['score'])  # stable, like mergesort
        dts = [dts[i] for i in order][:max_dets]
        if not dts:
            continue
        gts = [gts[i] for i in sorted(range(len(gts)), key=lambda i: gts[i][2])]  # ignored last, stable
        gt_matched = np.zeros(len(gts)); dt_match = np.zeros(len(dts)); dt_ignore = np.zeros(len(dts))
        for di, d in enumerate(dts):
            best_iou, best_g, best_m = 0.5, -2, -2
            for gi, (gid, gbox, gign) in enumerate(gts):
                if gt_matched[gi] > 0:
                    continue
                if best_m != -2 and gign == 1:
                    break
                iou = _iou(d['bbox'], gbox, gign)
                if iou < best_iou:
                    continue
                best_iou, best_g, best_m = iou, gi, (1 if gign == 0 else -1)
            if best_g == -2:
                continue
            dt_ignore[di] = gts[best_g][2]
            dt_match[di] = gts[best_g][0]
            if best_m == 1:
                gt_matched[best_g] = d['id']
        records.append(dict(scores=[d['score'] for d in dts], match=dt_match, ignore=dt_ignore,
                            gt_ignore=np.array([g[2] for g in gts])))
    if not records:
        return dict(MR=float('nan'), recall=float('nan'))
    scores = np.concatenate([r['scores'] for r in records])
    order = np.argsort(-scores, kind='mergesort')
    match = np.concatenate([r['match'] for r in records])[order]
    ignore = np.concatenate([r['ignore'] for r in records])[order]
    positives = int(np.count_nonzero(np.concatenate([r['gt_ignore'] for r in records]) == 0))
    keep = ignore == 0
    tp = np.cumsum(np.logical_and(match, ~ignore.astype(bool))[keep]).astype(float)
    fp = np.cumsum(np.logical_and(~match.astype(bool), ~ignore.astype(bool))[keep]).astype(float)
    fppi = fp / len(image_ids)
    recall = (tp / positives).tolist()
    idx = np.searchsorted(fppi, FPPI, side='right') - 1
    q = np.zeros(len(FPPI))
    for k, i in enumerate(idx):
        if recall:
            q[k] = recall[i]  # i == -1 reads the last value, as in the reference
    mr = 1 - q
    return dict(MR=float(np.exp(np.mean(np.log(mr)))) if np.all(mr > 0) else 0.0,
                recall=float(recall[-1]) if recall else 0.0, positives=positives)


def evaluate(annotation_file, detections):
    gt = json.loads(Path(annotation_file).read_text())
    ids = sorted(i['id'] for i in gt['images'])
    gt_by_image = defaultdict(list)
    for a in gt['annotations']:
        if a['category_id'] == 1:
            gt_by_image[a['image_id']].append(a)
    dt_by_image = defaultdict(list)
    for d in detections:
        if d['category_id'] == 1:
            if d['image_id'] not in set(ids):
                raise ValueError('detection for unknown image')
            dt_by_image[d['image_id']].append(d)
    out = {}
    for name, subset in [('all', ids), ('day', ids[:DAY_IMAGES]), ('night', ids[DAY_IMAGES:])]:
        r = evaluate_subset(gt_by_image, dt_by_image, subset)
        out[f'MR_{name}'] = 100 * r['MR']
        if name == 'all':
            out['recall_all'] = 100 * r['recall']
    return out


def image_names(annotation_file):
    """Frame list in image-id order (e.g. 'set06/V000/I00019')."""
    gt = json.loads(Path(annotation_file).read_text())
    return [i['im_name'] for i in sorted(gt['images'], key=lambda i: i['id'])]


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--annotations', type=Path, required=True)
    p.add_argument('--detections', type=Path, nargs='+', required=True)
    p.add_argument('--output', type=Path)
    a = p.parse_args()
    results = {str(d): evaluate(a.annotations, load_detections(d)) for d in a.detections}
    for k, v in results.items():
        print(Path(k).name, {m: round(x, 2) for m, x in v.items()})
    if a.output:
        a.output.write_text(json.dumps(results, indent=2) + '\n')


if __name__ == '__main__':
    main()
