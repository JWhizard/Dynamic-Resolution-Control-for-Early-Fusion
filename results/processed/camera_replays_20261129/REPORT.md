# Repeated M364C camera replay timing

Completed 12 fresh-process trials on the same 1048 retained pairs spanning 600.145 source seconds. Nine offline trials cover all three detector families, and three wall-clock YOLO trials replay the retained hardware-timestamp arrival intervals. These are unannotated replay measurements, not a live full-frame-rate or detection-accuracy test.

| Model | Mode | Mean service ms | Mean run p95 ms | Run p95 range ms | Processed across 3 runs | Skipped arrivals | Host rail J/processed |
|---|---|---:|---:|---:|---:|---:|---:|
| fasterrcnn | offline | 108.31 | 121.24 | 119.23–122.89 | 3144 | 0 | 3.658 |
| retinanet | offline | 76.48 | 86.32 | 84.03–88.53 | 3144 | 0 | 2.590 |
| yolo26n_ms | offline | 34.28 | 43.27 | 40.42–44.87 | 3144 | 0 | 0.675 |
| yolo26n_ms | realtime | 43.22 | 54.42 | 53.98–54.68 | 3144 | 0 | 10.174 |

p95 values are means/ranges of run-specific percentiles, not confidence intervals. Offline execution is shorter than source duration. Wall-clock runs include idle gaps in the sparse retained input timeline; energy per processed frame therefore includes that waiting. It is not directly comparable to maximum-throughput offline energy.

The capture retained 1,048 of 2,725 RGB frames through timestamp pairing within 50 ms; those earlier pairing exclusions are not detector drops. Applying the existing calibration does not verify registration or synchronized exposure. All three repetitions reuse one initially indoor scene, without human labels, independent weather/location coverage or a stable-p99 claim.

Named rail energy includes the shared host and C++ camera acquisition. Browser detector inference paused during this block and its previous running state was restored by the runner. No external meter cross-check was performed. The TensorRT backends use the previously gated fixed576 deployments; no new model fitting occurred.

Full traces, stage costs, engine/input hashes, rail samples and logs: `/media/imsel/4TBSSD/EMCH585_Artifacts/m364c_replays_20261129`.
