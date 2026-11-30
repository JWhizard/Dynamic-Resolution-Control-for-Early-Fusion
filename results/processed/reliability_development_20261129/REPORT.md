# Probing controller development results

All eight development cases completed with the validation-selected **original** detector. The selected probing candidate is **probe:16**; the strongest observed fixed reference is **fixed:640**. No fresh holdout was read or scored.

| Policy | Seven-class AP % | Pedestrian AP % | Pedestrian recall % | Mean service ms | p95 ms | GPU J/frame | Unserved probes |
|---|---:|---:|---:|---:|---:|---:|---:|
| fixed:480 | 10.088 | 0.124 | 0.137 | 8.99 | 9.91 | 0.844 | 0 |
| fixed:640 | 15.511 | 0.372 | 1.046 | 9.04 | 10.06 | 0.873 | 0 |
| fixed:960 | 12.020 | 0.644 | 2.620 | 9.05 | 10.27 | 1.055 | 0 |
| no-probe | 15.145 | 0.372 | 1.046 | 11.05 | 11.96 | 1.049 | 0 |
| probe:16 | 16.259 | 0.377 | 1.193 | 11.25 | 12.10 | 1.136 | 0 |
| probe:4 | 12.019 | 0.436 | 1.036 | 10.81 | 11.76 | 1.044 | 0 |
| probe:8 | 14.960 | 0.415 | 1.281 | 11.16 | 12.17 | 1.106 | 0 |
| validation-mix-random | 11.854 | 0.562 | 1.867 | 9.63 | 10.63 | 1.013 | 0 |

Relative to the strongest fixed reference, the selected candidate changes AP by **+0.748 percentage points**, pedestrian recall by **+0.147 points**, and mean service by **+24.42%**. These are observed development tradeoffs, not evidence of a general or statistically established improvement.

The detector is selected by fixed640 validation AP among the original checkpoint and two bounded refinement arms. Probe periods 4/8/16 are selected by validation AP among p95≤25 ms cases, with lower mean cost as a tie-break; if none is feasible, the fastest p95 is retained with infeasibility explicit. The random control uses the selected validation action probabilities, not a guaranteed measured cost match.

Service charges decode, current-frame novelty features, transfer, inference and policy updates. Ten warmups per action on a training frame and the profiling wall cost are separate. GPU-device NVML energy omits CPU energy. One run per policy provides no repeat-run uncertainty; this offline quiet-GPU block does not establish real-time drops or target-controller robustness under resource contention.

The prototype requests probes despite empty detection feedback, but the frequency of requests does not prove that those probes detect missed targets. The no-probe ablation and per-class scores are retained. Final source, detector, settings, comparisons and inference/arrival conditions must be reviewed and locked before the one-time fresh holdout evaluation. No automatic unlock occurred.

Full per-frame decisions, predictions, costs, profiling and input/source hashes: `/media/imsel/4TBSSD/EMCH585_Artifacts/research_followup_20261129/controller`.
