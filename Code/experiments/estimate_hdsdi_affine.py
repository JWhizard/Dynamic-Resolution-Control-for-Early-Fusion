"""Estimate a thermal->RGB affine for one HD-SDI M364C capture from its static background.

Median frames remove moving objects; a scale/shift grid search on gradient images seeds OpenCV's ECC affine
refinement. The result is a scene-specific alignment check, not a verified multi-distance calibration: objects
much nearer than the background keep some parallax.

  python -m experiments.estimate_hdsdi_affine --capture CAPTURE_DIR --output affine.json
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def edges(im):
    im = cv2.GaussianBlur(im, (0, 0), 2)
    m = cv2.magnitude(cv2.Sobel(im, cv2.CV_32F, 1, 0), cv2.Sobel(im, cv2.CV_32F, 0, 1))
    return m / (m.mean() + 1e-6)


def median_frame(files, n=25):
    return np.median(np.stack([cv2.imread(str(f), 0) for f in files[::max(1, len(files) // n)]]), 0).astype(np.uint8)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--capture', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    R = median_frame(sorted((a.capture / 'PNG/RGB_HDSDI').glob('*.png')))
    T = median_frame(sorted((a.capture / 'PNG/THERMAL').glob('*.png')))
    cols = np.where(T.max(0) > 10)[0]
    c0, c1 = int(cols.min()), int(cols.max()) + 1
    k = 0.5
    Re = edges(cv2.resize(R, None, fx=k, fy=k))
    Tc = edges(cv2.resize(T[:, c0:c1], None, fx=k, fy=k))
    best = None
    for s in np.arange(0.5, 2.0, 0.01):
        Ts = cv2.resize(Tc, None, fx=s, fy=s)
        if Ts.shape[0] > Re.shape[0] or Ts.shape[1] > Re.shape[1]:
            continue
        _, v, _, loc = cv2.minMaxLoc(cv2.matchTemplate(Re, Ts, cv2.TM_CCOEFF_NORMED))
        if best is None or v > best[0]:
            best = (v, s, loc)
    v, s, loc = best
    seed = np.array([[s, 0, loc[0] - s * c0 * k], [0, s, loc[1]], [0, 0, 1]], np.float32)  # half-res thermal->rgb
    Te = edges(cv2.resize(T, None, fx=k, fy=k))
    cc, warp = cv2.findTransformECC(Re, Te, np.linalg.inv(seed)[:2].astype(np.float32), cv2.MOTION_AFFINE,
                                    (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6), None, 5)
    A = np.linalg.inv(np.vstack([warp, [0, 0, 1]]))[:2]
    A[:, 2] /= k
    out = dict(capture=str(a.capture), thermal_to_rgb=A.round(6).tolist(), grid_scale=round(float(s), 3),
               grid_ncc=round(float(v), 4), ecc_correlation=round(float(cc), 4), method=__doc__.strip().splitlines()[0])
    a.output.write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
