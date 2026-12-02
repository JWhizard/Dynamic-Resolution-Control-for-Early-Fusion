"""AdaScale (Chin, Ding and Marculescu, SysML 2019) re-implemented for this project.

This is a re-implementation from the paper, not the authors' MXNet/R-FCN code.
What follows the paper:
  * optimal-scale label (Eqs. 1-2): per-box detector loss on foreground boxes
    (IoU > 0.5 with a ground-truth box), summed over the n_min lowest-loss
    foreground boxes, where n_min is the fewest foreground boxes at any scale;
  * regressor (Fig. 4): parallel 1x1 and 3x3 convolutions on the detector's own
    last backbone feature map, non-linearity, global pooling, one FC layer;
  * relative-scale target normalised to [-1, 1] (Eq. 3) and MSE loss (Eq. 4);
  * frozen detector while the regressor trains; frame t predicts frame t+1;
    the first frame of a video runs at the largest scale.
Documented adaptations (see ADAPTATIONS):
  * the per-box loss uses each family's final scored boxes (-log score plus
    smooth-L1 box offsets, lambda = 1) because the three families have
    different internal heads; the paper used R-FCN's RoI loss;
  * the scale set is this study's long-side action set (480/544/576/640) so
    every policy shares one action space; predictions round to the nearest
    action instead of any integer scale;
  * ties, including images with no foreground at any scale, go to the
    smallest scale (the paper does not specify tie handling).
"""
import math
import numpy as np
import torch
from torch import nn

SCALES = (480, 544, 576, 640)
M_MIN, M_MAX = min(SCALES), max(SCALES)
ADAPTATIONS = [
    'Per-box loss computed on final scored boxes (-log score + smooth-L1 offsets, lambda=1), not R-FCN RoI loss.',
    'Scale set is the shared long-side action set {480,544,576,640}; decoded scales round to the nearest action.',
    'Ties, including images without foreground at any scale, resolve to the smallest scale.',
    'Detectors are the frozen project checkpoints, already trained with multi-scale inputs; no detector fine-tuning.',
    'Regressor epochs selected by validation MSE on the grouped M3FD validation split (paper: fixed 2 epochs on ImageNet VID).',
]


class ScaleRegressor(nn.Module):
    """Parallel 1x1 (object size) and 3x3 (texture) streams, ReLU, GAP, FC."""

    def __init__(self, channels, width=256):
        super().__init__()
        self.one = nn.Conv2d(channels, width, 1)
        self.three = nn.Conv2d(channels, width, 3, padding=1)
        self.fc = nn.Linear(2 * width, 1)

    def forward(self, x):
        a = torch.relu(self.one(x)).mean((2, 3))
        b = torch.relu(self.three(x)).mean((2, 3))
        return self.fc(torch.cat([a, b], 1))[:, 0]


def target(current, optimal):
    """Eq. 3: relative scale mapped to [-1, 1]."""
    low, high = M_MIN / M_MAX, M_MAX / M_MIN
    return 2 * ((optimal / current - low) / (high - low)) - 1


def decode(signal, current):
    """Invert Eq. 3, then round to the nearest available scale."""
    low, high = M_MIN / M_MAX, M_MAX / M_MIN
    ratio = (float(signal) + 1) / 2 * (high - low) + low
    wanted = min(max(current * ratio, M_MIN), M_MAX)
    return min(SCALES, key=lambda s: (abs(s - wanted), s))


def _iou(a, b):
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda z: np.clip(z[:, 2] - z[:, 0], 0, None) * np.clip(z[:, 3] - z[:, 1], 0, None)
    return inter / np.maximum(area(a)[:, None] + area(b)[None, :] - inter, 1e-9)


def _smooth_l1(x, beta=1.0):
    x = np.abs(x)
    return np.where(x < beta, .5 * x * x / beta, x - .5 * beta)


def foreground_losses(detections, boxes, classes):
    """Eq. 1 on final boxes: foreground = IoU > .5 with a same-class ground truth."""
    detections = np.asarray(detections, float).reshape(-1, 6)
    if not len(detections) or not len(boxes):
        return np.zeros(0)
    boxes = np.asarray(boxes, float).reshape(-1, 4); classes = np.asarray(classes)
    iou = _iou(detections[:, :4], boxes)
    iou[detections[:, 5][:, None].astype(int) != classes[None, :].astype(int)] = 0
    best = iou.argmax(1); keep = iou[np.arange(len(iou)), best] > .5
    if not keep.any():
        return np.zeros(0)
    d = detections[keep]; g = boxes[best[keep]]
    pw = np.maximum(d[:, 2] - d[:, 0], 1e-3); ph = np.maximum(d[:, 3] - d[:, 1], 1e-3)
    gw = np.maximum(g[:, 2] - g[:, 0], 1e-3); gh = np.maximum(g[:, 3] - g[:, 1], 1e-3)
    offsets = np.stack([((g[:, 0] + g[:, 2]) - (d[:, 0] + d[:, 2])) / 2 / pw,
                        ((g[:, 1] + g[:, 3]) - (d[:, 1] + d[:, 3])) / 2 / ph,
                        np.log(gw / pw), np.log(gh / ph)], 1)
    return -np.log(np.clip(d[:, 4], 1e-6, 1)) + _smooth_l1(offsets).sum(1)


def optimal_scale(per_scale_losses):
    """Eq. 2 with the n_min lowest-loss foreground boxes at every scale."""
    n_min = min(len(v) for v in per_scale_losses.values())
    totals = {s: float(np.sort(v)[:n_min].sum()) for s, v in per_scale_losses.items()}
    best = min(totals.values())
    return min(s for s, v in totals.items() if math.isclose(v, best, rel_tol=1e-12, abs_tol=1e-12)), n_min, totals


class Tap:
    """Return the detector's last backbone feature map for the regressor."""

    def __init__(self, family, model):
        self.family, self.model, self.value = family, model, None
        if family == 'yolo':
            # Layer 10 (C2PSA) is the deepest backbone layer, stride 32.
            model.model[10].register_forward_hook(lambda m, i, o: setattr(self, 'value', o))
        else:
            model.backbone.body.register_forward_hook(lambda m, i, o: setattr(self, 'value', list(o.values())[-1]))  # C5 (layer4)

    def channels(self):
        return 256 if self.family == 'yolo' else 2048
