# AdaScale head-to-head on KAIST (Jetson AGX Orin)

Re-implementation of AdaScale (Chin et al., SysML 2019) on the three frozen M3FD detectors, compared in one session with fixed 576, fixed 640 and the guarded controller on six full KAIST sequences (20 Hz replay, 100 ms budget, threads 4->1->4). One run per case. AP is the sequence-macro causal person AP.

| Model | Policy | AP % | Day AP % | Night AP % | Mean px | Service ms | Detector ms | Drops % | J/source | J/completed | Switches |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLO26n | fixed:576 | 1.509 | 2.189 | 0.829 | 576 | 51.5 | 30.1 | 3.8 | 0.935 | 0.972 | 0 |
| YOLO26n | fixed:640 | 1.414 | 2.263 | 0.565 | 640 | 48.5 | 25.2 | 0.4 | 0.912 | 0.916 | 0 |
| YOLO26n | guarded | 1.454 | 2.211 | 0.696 | 570 | 48.0 | 25.9 | 0.3 | 0.919 | 0.921 | 250 |
| YOLO26n | adascale | 2.642 | 3.529 | 1.754 | 481 | 46.0 | 24.4 | 0.1 | 0.889 | 0.890 | 9 |
| Faster R-CNN | fixed:576 | 0.380 | 0.734 | 0.026 | 576 | 149.9 | 119.2 | 66.6 | 1.406 | 4.217 | 0 |
| Faster R-CNN | fixed:640 | 0.312 | 0.564 | 0.059 | 640 | 149.5 | 120.0 | 66.5 | 1.472 | 4.399 | 0 |
| Faster R-CNN | guarded | 0.304 | 0.557 | 0.052 | 480 | 144.7 | 113.7 | 65.4 | 1.248 | 3.613 | 0 |
| Faster R-CNN | adascale | 0.345 | 0.581 | 0.108 | 490 | 140.9 | 111.3 | 64.5 | 1.320 | 3.722 | 24 |
| RetinaNet | fixed:576 | 0.615 | 0.898 | 0.333 | 576 | 116.6 | 88.5 | 57.4 | 1.376 | 3.228 | 0 |
| RetinaNet | fixed:640 | 0.601 | 0.790 | 0.411 | 640 | 118.7 | 89.1 | 58.1 | 1.407 | 3.355 | 0 |
| RetinaNet | guarded | 0.628 | 0.892 | 0.364 | 480 | 103.9 | 75.8 | 52.2 | 1.208 | 2.526 | 4 |
| RetinaNet | adascale | 0.625 | 0.816 | 0.434 | 570 | 121.1 | 90.7 | 58.9 | 1.379 | 3.359 | 767 |

## Paired comparisons (mean over six sequences [2.5, 97.5] bootstrap percentiles)

| Model | Policy vs reference | AP change, points | Service change % | Energy/source change % | Drop change, points |
|---|---|---:|---:|---:|---:|
| YOLO26n | adascale vs fixed:576 | +1.133 [+0.597, +1.659] | -11.145 [-13.330, -9.031] | -5.137 [-7.782, -2.710] | -4.310 [-5.906, -2.720] |
| YOLO26n | adascale vs fixed:640 | +1.227 [+0.906, +1.497] | -5.110 [-6.475, -3.732] | -1.761 [-4.367, +1.314] | -0.453 [-0.932, -0.068] |
| YOLO26n | adascale vs guarded | +1.188 [+0.797, +1.554] | -4.434 [-5.734, -3.305] | -2.885 [-5.243, -0.314] | -0.244 [-0.392, -0.101] |
| YOLO26n | guarded vs fixed:576 | -0.055 [-0.422, +0.309] | -7.032 [-8.759, -5.397] | -2.305 [-3.657, -0.845] | -4.066 [-5.619, -2.569] |
| YOLO26n | fixed:640 vs fixed:576 | -0.095 [-0.398, +0.214] | -6.363 [-8.365, -4.424] | -3.352 [-6.285, -0.943] | -3.857 [-5.289, -2.503] |
| Faster R-CNN | adascale vs fixed:576 | -0.036 [-0.225, +0.121] | -5.416 [-9.544, -1.224] | -5.513 [-7.725, -3.289] | -1.949 [-3.419, -0.486] |
| Faster R-CNN | adascale vs fixed:640 | +0.033 [-0.009, +0.092] | -5.077 [-9.042, -0.775] | -9.814 [-11.787, -7.621] | -1.836 [-3.236, -0.367] |
| Faster R-CNN | adascale vs guarded | +0.040 [+0.002, +0.096] | -1.527 [-4.940, +3.212] | +6.445 [+4.521, +8.309] | -0.607 [-1.776, +0.954] |
| Faster R-CNN | guarded vs fixed:576 | -0.076 [-0.257, +0.034] | -3.843 [-7.606, -0.596] | -11.199 [-13.222, -8.458] | -1.342 [-2.695, -0.192] |
| Faster R-CNN | fixed:640 vs fixed:576 | -0.068 [-0.248, +0.040] | -0.121 [-4.336, +5.931] | +4.861 [+1.199, +7.829] | -0.113 [-1.491, +1.798] |
| RetinaNet | adascale vs fixed:576 | +0.010 [-0.142, +0.156] | +2.612 [-4.499, +8.847] | +0.835 [-3.873, +5.274] | +0.833 [-2.248, +3.450] |
| RetinaNet | adascale vs fixed:640 | +0.025 [-0.012, +0.067] | +0.497 [-6.878, +8.016] | -0.496 [-6.258, +4.749] | -0.016 [-3.197, +3.043] |
| RetinaNet | adascale vs guarded | -0.003 [-0.147, +0.146] | +16.651 [+11.966, +21.151] | +13.763 [+10.797, +16.401] | +6.805 [+5.060, +8.444] |
| RetinaNet | guarded vs fixed:576 | +0.013 [-0.008, +0.035] | -11.915 [-17.583, -5.546] | -11.386 [-14.533, -8.362] | -5.971 [-8.844, -2.817] |
| RetinaNet | fixed:640 vs fixed:576 | -0.015 [-0.174, +0.113] | +2.363 [-1.765, +7.829] | +1.501 [-1.680, +4.525] | +0.849 [-0.829, +3.070] |

## Regressor training (M3FD train labels, validation-selected epoch)

| Family | Train label share 480/544/576/640 | Selected epoch | Val MSE | Val exact-scale agreement |
|---|---|---:|---:|---:|
| yolo | 21%/24%/25%/31% | 14 | 0.162 | 25.3% |
| fasterrcnn | 18%/21%/26%/35% | 19 | 0.144 | 28.6% |
| retinanet | 18%/20%/24%/38% | 15 | 0.144 | 28.2% |

## In-graph regressor overhead (isolated GPU execute, median ms)

| Family | Resolution | Detector only | Detector + regressor | Added |
|---|---:|---:|---:|---:|
| yolo | 480 | 11.91 | 12.61 | +0.70 |
| yolo | 544 | 13.18 | 14.10 | +0.92 |
| yolo | 576 | 18.88 | 19.63 | +0.75 |
| yolo | 640 | 10.87 | 11.45 | +0.58 |
| fasterrcnn | 480 | 66.61 | 66.14 | -0.47 |
| fasterrcnn | 544 | 70.51 | 70.12 | -0.39 |
| fasterrcnn | 576 | 77.85 | 78.24 | +0.39 |
| fasterrcnn | 640 | 79.03 | 79.80 | +0.78 |
| retinanet | 480 | 38.22 | 38.17 | -0.05 |
| retinanet | 544 | 44.19 | 45.95 | +1.76 |
| retinanet | 576 | 48.48 | 49.97 | +1.49 |
| retinanet | 640 | 50.38 | 51.82 | +1.43 |

## Limits

- Re-implementation from the paper, not the authors' MXNet/R-FCN code; adaptations are listed in training.json.
- Six sequences, one run per case; intervals reflect sequence mix only. Frozen M3FD models; no KAIST fitting for any policy.
- Energy is named-rail host energy including background services.
