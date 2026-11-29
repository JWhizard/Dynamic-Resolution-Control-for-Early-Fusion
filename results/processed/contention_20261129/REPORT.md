# Actual CPU and GPU contention across detector families

All 54 predeclared cases completed: three frozen detector families, fixed576 and the existing guarded controller, quiet/CPU/GPU conditions, and three fresh-process repetitions. Inputs are the same M3FD validation pairs in every case. This is a labeled offline resource study, not continuous-video streaming or independent environment coverage.

Contention is active only in the middle frame third. CPU intervention uses two owned busy processes on inference cores; GPU intervention uses an owned 2048×2048 FP32 matrix workload on the same selected GPU. The requested GPU duty is approximately 90%; it is not a claim that the driver measured 90% utilization. Each worker is stopped by owned-process cleanup before the final quiet third.

| Model | Policy | Middle-third condition | Mean service ms | Mean run p95 ms | Run p95 range ms | AP % | Above 25 ms % |
|---|---|---|---:|---:|---:|---:|---:|
| fasterrcnn | fixed:576 | quiet | 49.69 | 53.18 | 52.97–53.40 | 35.353 | 100.0 |
| fasterrcnn | fixed:576 | cpu | 49.70 | 53.35 | 53.32–53.36 | 35.353 | 100.0 |
| fasterrcnn | fixed:576 | gpu | 63.37 | 69.78 | 69.69–69.83 | 35.353 | 100.0 |
| fasterrcnn | guarded | quiet | 49.49 | 53.03 | 52.93–53.10 | 33.968 | 100.0 |
| fasterrcnn | guarded | cpu | 49.54 | 53.12 | 52.89–53.28 | 33.968 | 100.0 |
| fasterrcnn | guarded | gpu | 61.75 | 68.30 | 67.94–68.76 | 33.968 | 100.0 |
| retinanet | fixed:576 | quiet | 51.06 | 54.46 | 54.20–54.67 | 27.075 | 100.0 |
| retinanet | fixed:576 | cpu | 51.21 | 54.43 | 54.22–54.70 | 27.075 | 100.0 |
| retinanet | fixed:576 | gpu | 67.96 | 73.14 | 73.07–73.20 | 27.075 | 100.0 |
| retinanet | guarded | quiet | 50.48 | 53.57 | 53.26–53.79 | 24.565 | 100.0 |
| retinanet | guarded | cpu | 50.53 | 53.66 | 53.56–53.74 | 24.565 | 100.0 |
| retinanet | guarded | gpu | 65.57 | 72.73 | 72.64–72.84 | 24.565 | 100.0 |
| yolo26n_ms | fixed:576 | quiet | 45.27 | 48.75 | 48.72–48.79 | 39.415 | 100.0 |
| yolo26n_ms | fixed:576 | cpu | 45.46 | 48.94 | 48.48–49.51 | 39.415 | 100.0 |
| yolo26n_ms | fixed:576 | gpu | 48.59 | 52.71 | 52.05–53.26 | 39.415 | 100.0 |
| yolo26n_ms | guarded | quiet | 45.82 | 49.45 | 49.06–49.72 | 38.286 | 100.0 |
| yolo26n_ms | guarded | cpu | 46.05 | 49.37 | 48.99–49.76 | 38.286 | 100.0 |
| yolo26n_ms | guarded | gpu | 48.72 | 52.39 | 52.27–52.53 | 38.286 | 100.0 |

p95 entries are means and ranges of three run-specific percentiles, not pooled percentiles or confidence intervals. Paired deltas in `paired_deltas.json` compare matching repetition indices with the quiet control, using identical middle-third frames. The source image groups and frame counts are unchanged by repetition.

Service includes native PNG reading/decoding, transfer, inference and policy update. Initial profiling excludes PNG decoding, while subsequent controller feedback includes it; this is the existing local control contract. Profiling wall time and intervention setup are recorded separately. GPU energy in raw artifacts includes the owned GPU contender and its startup/cleanup, so it is not isolated detector energy. Source-pretrained checkpoints, action spaces and the 25 ms budget remain frozen.

These local controls do not reproduce ApproxDet or Chanakya. No broader robustness, stable-tail, novel-controller or camera accuracy claim follows from this block alone.

Raw evidence: `/media/imsel/4TBSSD/EMCH585_Artifacts/research_followup_20261129/contention`. Frozen plan, intervention worker PIDs, phase telemetry, predictions, per-frame costs and job logs remain in that archive.
