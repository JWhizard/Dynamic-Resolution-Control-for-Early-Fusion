"""Diagnose saved RGBT-Tiny development predictions without opening the holdout.

No fitting, threshold selection, new inference or holdout inspection is performed.
Confidence sweeps describe the existing model; they do not select a new policy.
"""
import argparse
from collections import Counter, defaultdict
import contextlib
import copy
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


THRESHOLDS = [.001, .005, .01, .025, .05, .1, .25, .5]
SIZE_EDGES = [0, 8, 16, 32, 96, float('inf')]
SIZE_NAMES = ['below8', '8to16', '16to32', '32to96', '96plus']


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def evaluate(gt, predictions, full=True, categories=None, max_dets=100):
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO(); coco.dataset = copy.deepcopy(gt); coco.createIndex()
        if predictions:
            dt = coco.loadRes(copy.deepcopy(predictions))
        else:
            dt = COCO(); dt.dataset = dict(images=gt['images'], categories=gt['categories'], annotations=[]); dt.createIndex()
        ev = COCOeval(coco, dt, 'bbox')
        if not full:
            ev.params.iouThrs = np.array([.5])
            ev.params.areaRng = [[0, 1e10]]; ev.params.areaRngLbl = ['all']
            ev.params.maxDets = [max_dets]
        if categories is not None:
            ev.params.catIds = list(categories)
        ev.evaluate(); ev.accumulate()
    return ev


def subset_evaluation(ev, image_ids):
    """Reindex evalImgs before accumulation; changing imgIds alone is unsafe.

    COCOeval.accumulate indexes evalImgs by positions in its current imgIds.
    A non-prefix subset must therefore rebuild that flattened array as well.
    """
    subset = copy.copy(ev)
    params = copy.deepcopy(ev._paramsEval)
    selected = set(image_ids)
    positions = [i for i, image_id in enumerate(params.imgIds) if image_id in selected]
    original_count = len(params.imgIds)
    subset.evalImgs = [ev.evalImgs[(k * len(params.areaRng) + a) * original_count + i]
                       for k in range(len(params.catIds)) for a in range(len(params.areaRng)) for i in positions]
    params.imgIds = [params.imgIds[i] for i in positions]
    subset.params = params; subset._paramsEval = copy.deepcopy(params)
    with contextlib.redirect_stdout(io.StringIO()):
        subset.accumulate()
    return subset


def ap(ev, category=None, iou50=False, small=False):
    p = ev.eval['precision']
    if category is not None:
        p = p[:, :, [ev.params.catIds.index(category)], :, :]
    p = p[:1] if iou50 else p
    values = p[:, :, :, 1 if small else 0, -1]
    values = values[values >= 0]
    return float(values.mean()) if values.size else None


def operating_counts(ev, gt_annotations):
    """Exact COCO IoU .5 one-to-one matches at a fixed set of confidences."""
    annotations = {a['id']: a for a in gt_annotations}
    result = {c: {t: dict(tp=0, fp=0, gt=0) for t in THRESHOLDS} for c in ev.params.catIds}
    # Best matched prediction score per valid GT, respecting per-class maxDets100.
    matched = {}
    for item in ev.evalImgs:
        if item is None or item['aRng'] != ev.params.areaRng[0]:
            continue
        c = item['category_id']; scores = np.asarray(item['dtScores'])
        match = np.asarray(item['dtMatches'][0]) != 0
        valid_dt = ~np.asarray(item['dtIgnore'][0], dtype=bool)
        valid_gt = ~np.asarray(item['gtIgnore'], dtype=bool)
        for threshold in THRESHOLDS:
            keep = (scores >= threshold) & valid_dt
            row = result[c][threshold]
            row['tp'] += int(np.count_nonzero(keep & match))
            row['fp'] += int(np.count_nonzero(keep & ~match))
            row['gt'] += int(np.count_nonzero(valid_gt))
        score_by_id = dict(zip(item['dtIds'], scores))
        for aid, mid, valid in zip(item['gtIds'], item['gtMatches'][0], valid_gt):
            if valid:
                matched[aid] = dict(category=c, image_id=annotations[aid]['image_id'],
                    area=annotations[aid]['area'], score=float(score_by_id.get(int(mid), 0)))
    for by_threshold in result.values():
        for row in by_threshold.values():
            row['recall'] = row['tp'] / row['gt'] if row['gt'] else None
            row['precision'] = row['tp'] / (row['tp'] + row['fp']) if row['tp'] + row['fp'] else None
    return result, matched


def pairwise_iou(boxes, predictions):
    a = np.asarray(boxes, dtype=float).reshape(-1, 4)
    b = np.asarray(predictions, dtype=float).reshape(-1, 4)
    a = np.column_stack([a[:, :2], a[:, :2] + a[:, 2:]])
    b = np.column_stack([b[:, :2], b[:, :2] + b[:, 2:]])
    overlap = np.maximum(0, np.minimum(a[:, None, 2:], b[None, :, 2:]) - np.maximum(a[:, None, :2], b[None, :, :2]))
    intersection = overlap.prod(axis=2)
    return intersection / np.maximum(1e-12, np.maximum(0, a[:, 2:] - a[:, :2]).prod(axis=1)[:, None]
                                      + np.maximum(0, b[:, 2:] - b[:, :2]).prod(axis=1)[None, :] - intersection)


def distributions(gt, manifest):
    group = {f['image_id']: f['group'] for f in manifest['frames']}
    result = {}
    for category in gt['categories']:
        boxes = [a for a in gt['annotations'] if a['category_id'] == category['id'] and not a.get('iscrowd') and not a.get('ignore')]
        scale = np.sqrt([a['area'] for a in boxes])
        result[category['name']] = dict(boxes=len(boxes), frames=len({a['image_id'] for a in boxes}),
            groups=len({group[a['image_id']] for a in boxes}),
            area_sqrt_quantiles=np.quantile(scale, [.1, .5, .9]).tolist() if len(scale) else [],
            width_median=float(np.median([a['bbox'][2] for a in boxes])) if boxes else None,
            height_median=float(np.median([a['bbox'][3] for a in boxes])) if boxes else None,
            size_counts={name: int(np.count_nonzero((scale >= lo) & (scale < hi)))
                         for name, lo, hi in zip(SIZE_NAMES, SIZE_EDGES[:-1], SIZE_EDGES[1:])})
    return result


def pedestrian_errors(gt, predictions, matched, frames):
    by_image = defaultdict(list)
    for p in predictions: by_image[p['image_id']].append(p)
    people = defaultdict(list)
    for a in gt['annotations']:
        if a['category_id'] == 3 and a['id'] in matched: people[a['image_id']].append(a)
    records = []; reasons = Counter(); overlap_classes = Counter()
    for image_id, boxes in people.items():
        pred = by_image[image_id]; ious = pairwise_iou([a['bbox'] for a in boxes], [p['bbox'] for p in pred])
        classes = np.array([p['category_id'] for p in pred]); scores = np.array([p['score'] for p in pred])
        for index, box in enumerate(boxes):
            values = ious[index]
            def best(mask):
                indices = np.flatnonzero(mask)
                j = int(indices[np.argmax(values[indices])]) if len(indices) else None
                return (float(values[j]), j) if j is not None else (0., None)
            same, same_j = best(classes == 3); any_iou, any_j = best(np.ones(len(pred), dtype=bool))
            high_same, _ = best((classes == 3) & (scores >= .25))
            if matched[box['id']]['score'] >= .25: reason = 'matched_at_conf25'
            elif high_same >= .5: reason = 'high_conf_overlap_but_not_one_to_one_matched'
            elif same >= .5: reason = 'correct_class_overlap_only_at_lower_confidence'
            elif any_iou >= .5: reason = 'overlap_only_with_another_class'
            elif same >= .1: reason = 'correct_class_box_has_iou_0.1_to_0.5'
            else: reason = 'no_correct_class_box_at_iou_0.1'
            reasons[reason] += 1
            if any_j is not None and any_iou >= .5: overlap_classes[str(int(classes[any_j]))] += 1
            records.append(dict(annotation_id=box['id'], image_id=image_id, sequence=frames[image_id]['sequence'],
                group=frames[image_id]['group'], bbox=box['bbox'], area=box['area'], reason=reason,
                matched_score=matched[box['id']]['score'], best_person_iou=same,
                best_person_score=float(scores[same_j]) if same_j is not None else 0,
                best_any_iou=any_iou, best_any_class=int(classes[any_j]) if any_j is not None else None))
    return records, dict(reasons), dict(overlap_classes)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def main():
    p = argparse.ArgumentParser(__doc__); p.add_argument('--artifacts', type=Path, required=True); p.add_argument('--output', type=Path, required=True)
    a = p.parse_args(); a.output.mkdir(parents=True, exist_ok=False)
    root = a.artifacts; dev = root / 'development'
    read = lambda path: json.loads(path.read_text())
    gt = read(root / 'val_annotations.json'); manifest = read(root / 'val_manifest.json')
    train = read(root / 'train_annotations.json'); train_manifest = read(root / 'train_manifest.json')
    plan = read(dev / 'plan.json'); summary = read(dev / 'summary.json')
    if digest(root / 'val_annotations.json') != plan['annotation_sha256'] or digest(root / 'val_manifest.json') != plan['val_manifest_sha256']:
        raise ValueError('Development inputs changed')
    if plan['holdout_evaluated']: raise ValueError('Expected development-only inputs')
    frames = {f['image_id']: f for f in manifest['frames']}
    names = {c['id']: c['name'] for c in gt['categories']}
    if names != dict(enumerate(['ship','car','cyclist','pedestrian','bus','drone','plane'])):
        raise ValueError('Target class contract changed')
    provenance = dict(source_sha256=digest(__file__), holdout_opened=False, fitting_performed=False,
        val_annotations_sha256=digest(root/'val_annotations.json'), val_manifest_sha256=digest(root/'val_manifest.json'),
        training_annotations_sha256=digest(root/'train_annotations.json'), prediction_sha256={},
        matching='COCO IoU0.5, per-class maxDets100; exact confidence sweep; existing prediction floor >0.001',
        size_bins='Half-open native sqrt(annotation area) bins [0,8),[8,16),[16,32),[32,96),[96,inf)',
        note='Post hoc development diagnostics. Best-overlap error labels are not one-to-one recovery estimates. No causal attribution from observational strata.')
    write_json(a.output/'distributions.json', dict(train=distributions(train, train_manifest), val=distributions(gt, manifest)))
    nonfinite = 0; invalid_classes = 0; invalid_boxes = 0
    recalls = {}; size_recall = []; sequence_rows = []; fixed_ev = None; fixed_match = None; fixed_pred = None
    for resolution in [640,320,480,544,576]:
        path = dev/f'fixed-{resolution}_predictions.json'
        provenance['prediction_sha256'][path.name] = digest(path)
        predictions = read(path)
        if resolution == 640:
            for row in predictions:
                nonfinite += int(not np.isfinite([*row['bbox'], row['score']]).all())
                invalid_classes += int(row['category_id'] not in names)
                invalid_boxes += int(row['bbox'][2] < 0 or row['bbox'][3] < 0 or row['image_id'] not in frames)
            if nonfinite or invalid_classes or invalid_boxes: raise ValueError('Invalid saved predictions')
        print('Evaluating saved predictions at', resolution, flush=True)
        ev = evaluate(gt, predictions, full=resolution == 640)
        counts, matched = operating_counts(ev, gt['annotations'])
        recalls[str(resolution)] = {names[c]: values for c, values in counts.items()}
        for name, lo, hi in zip(SIZE_NAMES, SIZE_EDGES[:-1], SIZE_EDGES[1:]):
            rows = [r for r in matched.values() if r['category'] == 3 and lo**2 <= r['area'] < hi**2]
            for threshold in [.001, .01, .05, .25]:
                tp = sum(r['score'] >= threshold for r in rows)
                size_recall.append(dict(resolution=resolution, size_bin=name, threshold=threshold, gt=len(rows), tp=tp,
                    recall=tp/len(rows) if rows else None))
        if resolution == 640:
            fixed_ev, fixed_match, fixed_pred = ev, matched, predictions
            saved = next(r for r in summary if r['policy'] == 'fixed:640')['metrics']
            discrepancies = {'AP':abs(ap(ev)-saved['AP']), 'AP50':abs(ap(ev,iou50=True)-saved['AP50']),
                             'person_recall':abs(counts[3][.25]['recall']-saved['person_recall50_conf25'])}
            if max(discrepancies.values()) > 1e-10: raise ValueError('Saved metric reproduction failed: '+str(discrepancies))
            for seq in sorted({f['sequence'] for f in manifest['frames']}):
                ids = {k for k, f in frames.items() if f['sequence'] == seq}
                sub = subset_evaluation(ev, ids); records = [v for v in matched.values() if v['image_id'] in ids and v['category'] == 3]
                sequence_rows.append(dict(sequence=seq, group=next(frames[i]['group'] for i in ids), frames=len(ids),
                    AP=ap(sub), AP50=ap(sub,iou50=True), pedestrian_AP=ap(sub,category=3),
                    pedestrian_gt=len(records), pedestrian_tp25=sum(r['score']>=.25 for r in records),
                    pedestrian_recall25=sum(r['score']>=.25 for r in records)/len(records) if records else None,
                    pedestrian_recall001=sum(r['score']>=.001 for r in records)/len(records) if records else None,
                    pedestrian_area_sqrt_median=float(np.median([np.sqrt(r['area']) for r in records])) if records else None,
                    classes_present=[names[c] for c in names if ap(sub,category=c) is not None]))
    # Sensitivity to evaluator truncation, keeping the same saved detector outputs.
    # The detector's own global top300 truncation cannot be undone from this cache.
    expanded=evaluate(gt,fixed_pred,full=False,categories=[3],max_dets=300)
    expanded_counts,_=operating_counts(expanded,gt['annotations'])
    write_json(a.output/'pedestrian_maxdets_sensitivity.json',dict(maxDets100=recalls['640']['pedestrian'],
        maxDets300=expanded_counts[3],note='Diagnostic only; standard reported metrics retain maxDets100. Global top300 candidates and >0.001 detector floor remain.'))
    errors, reasons, overlaps = pedestrian_errors(gt, fixed_pred, fixed_match, frames)
    write_json(a.output/'pedestrian_errors.json', errors)
    write_json(a.output/'operating_points.json', recalls)
    write_json(a.output/'pedestrian_size_recall.json', size_recall)
    write_json(a.output/'sequence_metrics.json', sequence_rows)
    annotated = {i['id']: i for i in gt['images']}
    ordinary = [b for b in gt['annotations'] if not b.get('iscrowd') and not b.get('ignore')]
    outside = [b for b in ordinary if b['bbox'][0]<0 or b['bbox'][1]<0 or b['bbox'][0]+b['bbox'][2]>annotated[b['image_id']]['width'] or b['bbox'][1]+b['bbox'][3]>annotated[b['image_id']]['height']]
    density = Counter(b['image_id'] for b in ordinary if b['category_id']==3)
    class_scores = {name: dict(AP=ap(fixed_ev,category=c),AP50=ap(fixed_ev,category=c,iou50=True),
                   **recalls['640'][name][.25]) for c,name in names.items()}
    with (root/'training/yolo26n_target/results.csv').open() as f: epochs=list(csv.DictReader(f))
    best = max(epochs,key=lambda r:float(r['metrics/mAP50-95(B)']))
    diagnostic = dict(classes=class_scores, pedestrian_error_reasons=reasons, best_overlap_class_counts=overlaps,
        audit=dict(prediction_nonfinite=nonfinite,invalid_class_ids=invalid_classes,invalid_predictions=invalid_boxes,
            metric_reproduction_absolute_error=discrepancies, val_boxes=len(ordinary), val_boxes_outside_image=len(outside),
            pedestrian_boxes_outside_image=sum(b['category_id']==3 for b in outside),
            pedestrian_gt_per_frame_max=max(density.values()),pedestrian_frames_gt_above100=sum(n>100 for n in density.values()),
            category_order=names, val_groups=len({f['group'] for f in manifest['frames']}),
            frames_at_global_candidate_cap300=sum(n==300 for n in Counter(p['image_id'] for p in fixed_pred).values()),
            frames_with_person_predictions_above_per_class_cap100=sum(n>100 for n in Counter(p['image_id'] for p in fixed_pred if p['category_id']==3).values())),
        training=dict(completed_epochs=len(epochs), best_epoch=int(best['epoch']),best_validation_AP=float(best['metrics/mAP50-95(B)']),
            optimization_seconds=float(epochs[-1]['time']), final_epoch_validation_AP=float(epochs[-1]['metrics/mAP50-95(B)']),
            initial_train_box_loss=float(epochs[0]['train/box_loss']),final_train_box_loss=float(epochs[-1]['train/box_loss'])))
    write_json(a.output/'diagnostic_summary.json',diagnostic)
    write_json(a.output/'provenance.json',provenance)
    plot(a.output,summary,recalls,sequence_rows,diagnostic)
    print(json.dumps(diagnostic,indent=2),flush=True)


def plot(output,summary,recalls,sequences,diagnostic):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,3,figsize=(15,4.5))
    classes=diagnostic['classes'];axes[0].barh(list(classes),[100*r['AP'] for r in classes.values()],color='#337eaa')
    axes[0].set(xlabel='AP50–95 (%)',title='Fixed 640 by class');axes[0].invert_yaxis()
    for res in ['320','480','544','576','640']:
        data=recalls[res]['pedestrian'];axes[1].plot(THRESHOLDS,[100*data[t]['recall'] for t in THRESHOLDS],marker='.',label=res)
    axes[1].set(xscale='log',xlabel='Confidence threshold',ylabel='Pedestrian recall at IoU 0.5 (%)',title='Saved predictions, maxDets 100');axes[1].legend(title='Input size')
    for row in summary:
        axes[2].scatter(row['mean_service_ms'],100*row['metrics']['AP'],s=35)
        offset={'fixed:640':(5,-15),'aimd':(-4,10),'guarded':(4,-14)}.get(row['policy'],(3,4))
        axes[2].annotate(row['policy'],(row['mean_service_ms'],100*row['metrics']['AP']),xytext=offset,textcoords='offset points',fontsize=8)
    axes[2].set(xlabel='Mean offline service (ms)',ylabel='AP50–95 (%)',title='One run per policy; no uncertainty')
    fig.tight_layout();fig.savefig(output/'diagnostics.png',dpi=180);fig.savefig(output/'diagnostics.pdf');plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,4.5));rows=[r for r in sequences if r['pedestrian_gt']]
    ax.bar([r['sequence'] for r in rows],[100*r['pedestrian_recall25'] for r in rows],color='#337eaa')
    for i,row in enumerate(rows):ax.annotate(str(row['pedestrian_gt'])+' GT',(i,100*row['pedestrian_recall25']),xytext=(0,4),textcoords='offset points',ha='center',fontsize=8)
    ax.set(ylabel='Pedestrian recall at confidence 0.25 (%)',title='Fixed 640 development sequences with pedestrian labels')
    ax.tick_params(axis='x',rotation=30);fig.tight_layout();fig.savefig(output/'pedestrian_sequences.png',dpi=180);plt.close(fig)


if __name__=='__main__':main()
