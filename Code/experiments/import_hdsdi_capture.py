"""Pair an HD-SDI M364C capture (RGB on the system clock, thermal on the camera clock) and apply the CSV calibration.

The RGB_HDSDI stream is timestamped by the host (epoch ms) and THERMAL by the camera (uptime), so the clock
offset is estimated as the median gap between adjacent RGB/thermal rows of metadata.csv, which are written in
arrival order. Each saved RGB frame is then paired with the nearest saved thermal frame within --tolerance-ms.
Offset estimation jitter (about +/-40 ms) adds to the reported skew; neither proves synchronized exposure, and
the applied calibration is not an independently verified registration.

Usage:
  python -m experiments.import_hdsdi_capture --capture ~/EMCH585_Workspace/data_capture/hdsdi/2.50x/flir_capture_... \
      --calibration-csv .../m364c_session_20261129/calibration_csv.csv --output OUT_DIR [--tolerance-ms 150]
"""
import argparse
import bisect
import csv
import json
from pathlib import Path
import re
import statistics

import cv2
import numpy as np

from experiments.import_native_camera import apply_maps, calibration_maps, sha, thermal_grayscale


def saved(capture, sensor):
    out = []
    for path in (capture / 'PNG' / sensor).glob('*.png'):
        m = re.match(r'(\d+)_.*_ns(\d+)\.png$', path.name)
        if m:
            out.append(dict(frame_id=int(m[1]), timestamp_ns=int(m[2]), path=path))
    return sorted(out, key=lambda r: r['timestamp_ns'])


def warp_affine(rgb, ir, affine, cache):
    """Warp thermal into RGB pixels, crop both to the thermal image's valid area, and stretch thermal contrast
    to 0-255 within that area (as apply_maps does for the CSV calibration)."""
    h, w = rgb.shape[:2]
    if 'box' not in cache:
        cols = np.where(ir.max(0) > 10)[0]  # thermal is pillarboxed inside the 1920x1080 output
        valid = np.zeros(ir.shape, np.uint8)
        valid[:, cols.min():cols.max() + 1] = 255
        mask = cv2.warpAffine(valid, affine, (w, h), flags=cv2.INTER_NEAREST) > 0
        mask = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        ys, xs = np.nonzero(mask)
        cache['box'] = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1))
        cache['mask'] = mask[cache['box']]
    box, mask = cache['box'], cache['mask']
    warped = cv2.warpAffine(ir, affine, (w, h), flags=cv2.INTER_LINEAR)[box]
    samples = warped[mask]
    lo, hi = int(samples.min()), int(samples.max())
    out = np.zeros(mask.shape, np.uint8)
    out[mask] = ((samples.astype(np.int32) - lo) * 255 // max(1, hi - lo)).astype(np.uint8)
    return np.ascontiguousarray(rgb[box]), out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--capture', type=Path, required=True)
    p.add_argument('--calibration-csv', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--tolerance-ms', type=float, default=150)
    p.add_argument('--affine', type=Path, help='JSON with a 2x3 "thermal_to_rgb" matrix estimated for this zoom (see '
                   'estimate_hdsdi_affine.py); replaces the CSV calibration, which does not fit the HD-SDI stream')
    a = p.parse_args()
    with (a.capture / 'metadata.csv').open() as f:
        meta = list(csv.DictReader(f))
    with a.calibration_csv.open() as f:
        calibrations = list(csv.DictReader(f))
    gaps = [(int(x['timestamp_ms']) - int(y['timestamp_ms'])) * (1 if x['camera_type'] == 'RGB_HDSDI' else -1)
            for x, y in zip(meta, meta[1:]) if {x['camera_type'], y['camera_type']} == {'RGB_HDSDI', 'THERMAL'}]
    offset_ms = statistics.median(gaps)
    by_id = {(r['camera_type'], int(r['frame_id'])): r for r in meta}
    rgb = saved(a.capture, 'RGB_HDSDI')
    thermal = saved(a.capture, 'THERMAL')
    # Put thermal on the RGB (epoch) clock in nanoseconds.
    for t in thermal:
        t['aligned_ns'] = t['timestamp_ns'] + int(offset_ms * 1e6)
    tt = [t['aligned_ns'] for t in thermal]
    pairs = []
    for r in rgb:
        i = bisect.bisect_left(tt, r['timestamp_ns'])
        j = min((k for k in (i - 1, i) if 0 <= k < len(tt)), key=lambda k: abs(tt[k] - r['timestamp_ns']))
        if abs(tt[j] - r['timestamp_ns']) <= a.tolerance_ms * 1e6:
            pairs.append((r, thermal[j]))
    if not pairs:
        raise ValueError('No pairs within tolerance')
    a.output.mkdir(parents=True, exist_ok=False)
    origin = pairs[0][0]['timestamp_ns']
    frames, cache = [], {}
    affine = None
    if a.affine:
        spec = json.loads(a.affine.read_text())
        affine = np.array(spec['thermal_to_rgb'], np.float32)
    for index, (v, t) in enumerate(pairs):
        rgb_img = cv2.imread(str(v['path']))
        ir = thermal_grayscale(cv2.imread(str(t['path']), cv2.IMREAD_UNCHANGED))
        row = by_id.get(('RGB_HDSDI', v['frame_id']), {})
        zoom = float(row.get('zoom', 'nan'))
        nearest = min(calibrations, key=lambda c: abs(float(c['z']) - zoom))
        key = (rgb_img.shape[:2], ir.shape, str(nearest))
        if affine is not None:
            aligned_rgb, aligned_ir = warp_affine(rgb_img, ir, affine, cache)
        else:
            if key not in cache:
                cache[key] = calibration_maps(rgb_img.shape[:2], ir.shape, nearest)
            aligned_rgb, aligned_ir = apply_maps(rgb_img, ir, cache[key])
        entry = dict(id=index, sequence=a.capture.name, scene='unannotated', environment='outdoor_roadside_daylight',
                     timestamp_s=(v['timestamp_ns'] - origin) / 1e9,
                     pair_skew_ms=(t['aligned_ns'] - v['timestamp_ns']) / 1e6, zoom=zoom,
                     pan=float(row.get('pan', 'nan')), tilt=float(row.get('tilt', 'nan')),
                     rgb_frame_id=v['frame_id'], thermal_frame_id=t['frame_id'],
                     rgb_source=str(v['path']), thermal_source=str(t['path']), calibration_row=None if affine is not None else nearest)
        for name, image in [('rgb', aligned_rgb), ('thermal', aligned_ir)]:
            path = a.output / f'{name}_{index:06d}.jpg'
            if not cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                raise OSError('Image write failed')
            entry[name] = path.name
        frames.append(entry)
    skews = [abs(f['pair_skew_ms']) for f in frames]
    manifest = dict(schema_version=1, dataset='M364C HD-SDI outdoor capture, nearest-thermal pairing after clock-offset estimate',
                    frames=frames, labels=None, registered=False, calibration_applied=True, registration_verified=False,
                    hardware_synchronization_verified=False, coco_annotations=None, capture=str(a.capture),
                    clock_offset_ms=offset_ms, tolerance_ms=a.tolerance_ms, metadata_sha256=sha(a.capture / 'metadata.csv'),
                    calibration_csv_sha256=sha(a.calibration_csv), source_sha256=sha(__file__),
                    affine=json.loads(a.affine.read_text()) if a.affine else None,
                    saved_frames=dict(rgb=len(rgb), thermal=len(thermal)),
                    pair_skew_ms=dict(median=float(np.median(skews)), p95=float(np.percentile(skews, 95)), max=max(skews)),
                    limitations=['Short single outdoor clip; no human ground truth',
                                 'RGB system clock vs thermal camera clock; offset estimated from arrival order (about +/-40 ms jitter)',
                                 'Nearest-thermal pairing within the stated tolerance; moving objects can be offset between modalities',
                                 'Existing calibration applied without independent registration verification'])
    (a.output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(f'{len(frames)} pairs, offset {offset_ms} ms, skew median {manifest["pair_skew_ms"]["median"]:.1f} ms -> {a.output}')


if __name__ == '__main__':
    main()
