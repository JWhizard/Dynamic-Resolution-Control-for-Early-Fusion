"""Label optimal scales and train the AdaScale regressor on M3FD train/validation.

GPU workstation only. The detector stays frozen; only the regressor trains.
Selection uses the grouped validation split; test images are never loaded.
"""
import argparse
import hashlib
import json
from pathlib import Path
import random
import time
import cv2
import numpy as np
import torch
from experiments.adascale import (SCALES, ADAPTATIONS, ScaleRegressor, Tap, decode,
                                  foreground_losses, optimal_scale, target)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Frozen:
    """One family's frozen detector, with the regressor's feature tap."""

    def __init__(self, family, weights, device):
        self.family, self.device = family, torch.device(device)
        if family == 'yolo':
            from fusion.preprocess import load_model
            self.model = load_model(str(weights), self.device)
        else:
            from experiments.detector_families import Detector
            self.model = Detector(weights, device).model
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.tap = Tap(family, self.model)

    def _input(self, frame, scale):
        x = torch.from_numpy(np.ascontiguousarray(frame)).to(self.device)
        if self.family == 'yolo':
            from fusion.preprocess import to_input
            return to_input(x, scale)
        t = self.model.transform
        t.min_size, t.max_size = (scale,), scale
        return t([x.permute(2, 0, 1).float() / 255], None)[0], None

    @torch.no_grad()
    def detect(self, frame, scale):
        """Native-coordinate detections and the tapped features of one frame."""
        if self.family == 'yolo':
            from fusion.preprocess import postprocess
            x, lb = self._input(frame, scale)
            out = postprocess(self.model(x), lb, *frame.shape[:2], conf=.001)
            return out.cpu().numpy(), self.tap.value.float().clone()
        m = self.model; m.transform.min_size, m.transform.max_size = (scale,), scale
        x = torch.from_numpy(np.ascontiguousarray(frame)).permute(2, 0, 1).to(self.device).float() / 255
        r = m([x])[0]; keep = (r['labels'] > 0) & (r['scores'] > .001)
        out = torch.cat([r['boxes'][keep], r['scores'][keep, None], (r['labels'][keep, None] - 1).float()], 1)
        return out.cpu().numpy(), self.tap.value.float().clone()

    @torch.no_grad()
    def features(self, frames, scale):
        if self.family == 'yolo':
            from fusion.preprocess import to_input
            x = torch.cat([to_input(torch.from_numpy(f).to(self.device), scale)[0] for f in frames])
            self.model(x)
        else:
            t = self.model.transform; t.min_size, t.max_size = (scale,), scale
            batch, _ = t([torch.from_numpy(f).to(self.device).permute(2, 0, 1).float() / 255 for f in frames], None)
            self.model.backbone(batch.tensors)
        return self.tap.value.float().clone()


LAYOUT = {'layout': 'm3fd', 'split_of': {}}


def paths(root, stem):
    if LAYOUT['layout'] == 'm3fd':
        return root / 'Vis' / (stem + '.png'), root / 'Ir' / (stem + '.png'), root / 'labels_yolo' / (stem + '.txt')
    split = LAYOUT['split_of'][stem]  # prepare_kaist_training paired JPEG layout
    return root / 'images' / split / (stem + '.jpg'), root / 'thermal' / split / (stem + '.jpg'), root / 'labels' / split / (stem + '.txt')


def load(root, stem):
    rgb_path, ir_path, label_path = paths(root, stem)
    rgb = cv2.imread(str(rgb_path)); ir = cv2.imread(str(ir_path), cv2.IMREAD_GRAYSCALE)
    if rgb is None or ir is None or rgb.shape[:2] != ir.shape:
        raise ValueError('missing or unregistered pair ' + stem)
    h, w = ir.shape; boxes, classes = [], []
    for line in label_path.read_text().splitlines():
        if line.strip():
            c, cx, cy, bw, bh = map(float, line.split()[:5])
            boxes.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h]); classes.append(int(c))
    return np.ascontiguousarray(np.dstack([rgb, ir])), np.asarray(boxes).reshape(-1, 4), np.asarray(classes)


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--family', required=True, choices=['yolo', 'fasterrcnn', 'retinanet'])
    p.add_argument('--weights', type=Path, required=True)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--splits', type=Path, default=Path('splits/m3fd_grouped_seed42.json'))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--seed', type=int, default=20261201)
    p.add_argument('--limit', type=int, help='smoke test only: first N images per split')
    p.add_argument('--layout', choices=['m3fd', 'paired-jpg'], default='m3fd')
    p.add_argument('--require-foreground', action='store_true', help='only images with at least one labeled box')
    p.add_argument('--train-stride', type=int, default=1, help='keep every Nth eligible training image')
    a = p.parse_args()
    if not a.device.startswith('cuda') or not torch.cuda.is_available():
        p.error('requires a CUDA GPU')
    a.output.mkdir(parents=True, exist_ok=False)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    splits = json.loads(a.splits.read_text())['splits']
    LAYOUT['layout'] = a.layout
    LAYOUT['split_of'] = {s: k for k in ['train', 'val'] for s in splits[k]}
    if a.require_foreground:
        splits = {k: [s for s in v if paths(a.data_root, s)[2].read_text().strip()] for k, v in splits.items() if k in ('train', 'val')}
    splits['train'] = splits['train'][::a.train_stride]
    if a.limit:
        splits = {k: v[:a.limit] for k, v in splits.items()}
    detector = Frozen(a.family, a.weights, a.device)
    started = time.monotonic()

    # 1. Optimal-scale labels (Eqs. 1-2) for train and validation images.
    labels = {}
    for split in ['train', 'val']:
        for k, stem in enumerate(splits[split]):
            frame, boxes, classes = load(a.data_root, stem)
            losses = {s: foreground_losses(detector.detect(frame, s)[0], boxes, classes) for s in SCALES}
            best, n_min, totals = optimal_scale(losses)
            labels[stem] = dict(split=split, optimal=best, n_min=n_min, loss=totals,
                                foreground={s: len(v) for s, v in losses.items()})
            if k % 200 == 0:
                print(json.dumps(dict(stage='labels', split=split, done=k, total=len(splits[split]),
                                      seconds=time.monotonic() - started)), flush=True)
    (a.output / 'labels.json').write_text(json.dumps(labels))

    # 2. Regressor on frozen features (Eq. 4); epochs selected by validation MSE.
    head = ScaleRegressor(detector.tap.channels()).to(a.device)
    optimizer = torch.optim.Adam(head.parameters(), lr=1e-4)
    train, val = list(splits['train']), list(splits['val'])
    cache = {}

    def frame(stem):
        if stem not in cache:
            cache[stem] = load(a.data_root, stem)[0]
        return cache[stem]

    def predict(stems, scale):
        # One image per backbone pass, as deployed (batch 1, no cross-image padding).
        return torch.cat([head(detector.features([frame(s)], scale)) for s in stems])

    def evaluate():
        head.eval(); errors, exact, rows = [], 0, 0
        with torch.inference_mode():
            for scale in SCALES:
                for i in range(0, len(val), a.batch_size):
                    stems = val[i:i + a.batch_size]
                    g = predict(stems, scale).cpu().numpy()
                    t = np.array([target(scale, labels[s]['optimal']) for s in stems])
                    errors.extend((g - t) ** 2)
                    exact += sum(decode(v, scale) == labels[s]['optimal'] for v, s in zip(g, stems)); rows += len(stems)
        return float(np.mean(errors)), exact / rows

    history, best = [], None
    for epoch in range(a.epochs):
        head.train(); random.shuffle(train); losses = []
        for i in range(0, len(train), a.batch_size):
            stems = train[i:i + a.batch_size]; scale = random.choice(SCALES)
            t = torch.tensor([target(scale, labels[s]['optimal']) for s in stems], device=a.device, dtype=torch.float32)
            loss = torch.mean((predict(stems, scale) - t) ** 2)
            optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step(); losses.append(float(loss))
        mse, exact = evaluate()
        row = dict(epoch=epoch + 1, train_mse=float(np.mean(losses)), val_mse=mse, val_exact_scale=exact,
                   seconds=time.monotonic() - started)
        history.append(row); print(json.dumps(row), flush=True)
        with (a.output / 'epochs.jsonl').open('a') as f:
            f.write(json.dumps(row) + '\n')
        if best is None or mse < best['val_mse']:
            best = row
            torch.save(dict(state=head.state_dict(), family=a.family, channels=detector.tap.channels(),
                            scales=list(SCALES), epoch=epoch + 1, val_mse=mse), a.output / 'regressor.pt')

    def distribution(split):
        values = [v['optimal'] for v in labels.values() if v['split'] == split]
        return {str(s): values.count(s) for s in SCALES}
    record = dict(method='AdaScale re-implementation (Chin et al., SysML 2019)', family=a.family,
                  weights=str(a.weights), weights_sha256=sha(a.weights), splits_sha256=sha(a.splits),
                  source_sha256={f: sha(f) for f in ['experiments/adascale.py', 'experiments/train_adascale.py']},
                  test_data_loaded=False, layout=a.layout, require_foreground=a.require_foreground,
                  train_stride=a.train_stride, images=dict(train=len(splits['train']), val=len(splits['val'])),
                  label_distribution=dict(train=distribution('train'), val=distribution('val')),
                  no_foreground_images={s: sum(v['n_min'] == 0 for v in labels.values() if v['split'] == s) for s in ['train', 'val']},
                  selected=best, history=history, regressor_sha256=sha(a.output / 'regressor.pt'),
                  optimizer='Adam lr 1e-4, batch 8, one random scale per batch', adaptations=ADAPTATIONS,
                  gpu=torch.cuda.get_device_name(a.device), torch=torch.__version__, seconds=time.monotonic() - started)
    (a.output / 'training.json').write_text(json.dumps(record, indent=2))
    print('DONE', json.dumps(dict(selected=best, labels=record['label_distribution'])), flush=True)


if __name__ == '__main__':
    main()
