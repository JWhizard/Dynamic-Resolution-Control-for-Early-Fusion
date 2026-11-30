# Frozen one-time fresh holdout results

Six predeclared cases each evaluated all **4,294 pairs in ten capture groups**. Detector: **original**; probing candidate: **probe:16**. The strongest fixed reference **fixed:640** was selected on validation before holdout access. All comparisons use the same frozen checkpoint. No policy or setting was selected from holdout scores.

| Policy | AP % | AP-small % | Pedestrian AP % | Pedestrian recall % | Mean ms | p95 ms | GPU J/frame |
|---|---:|---:|---:|---:|---:|---:|---:|
| fixed:480 | 10.217 | 8.720 | 1.075 | 1.049 | 9.20 | 9.91 | 0.844 |
| fixed:640 | 11.223 | 10.051 | 0.908 | 1.121 | 9.37 | 10.06 | 0.869 |
| fixed:960 | 7.609 | 7.810 | 0.643 | 1.072 | 9.35 | 10.21 | 1.027 |
| no-probe | 10.901 | 9.437 | 0.908 | 1.063 | 10.96 | 11.77 | 1.003 |
| probe:16 | 9.909 | 8.726 | 0.874 | 1.135 | 12.26 | 13.26 | 1.087 |
| validation-mix-random | 8.716 | 8.272 | 0.900 | 1.224 | 9.41 | 10.20 | 0.967 |

The frozen probe candidate changes pooled seven-class AP by **-1.314 percentage points** and mean service by **+30.81%** relative to fixed:640. All seven per-class AP values and small-person recall remain in summary.json.

## Paired capture-group uncertainty

| Policy vs validation reference | Macro group AP delta pp [95% interval] | Mean service delta ms [95% interval] | Group p95 delta ms [95% interval] |
|---|---:|---:|---:|
| probe:16 | -1.599 [-2.632, -0.679] | +2.889 [+2.666, +3.111] | +3.243 [+3.036, +3.530] |
| fixed:960 | -2.128 [-5.765, +1.982] | -0.043 [-0.185, +0.054] | +0.136 [+0.074, +0.204] |
| no-probe | +0.022 [-0.707, +0.774] | +1.536 [+1.325, +1.763] | +1.596 [+1.489, +1.738] |
| fixed:480 | -1.296 [-2.697, -0.010] | -0.214 [-0.414, -0.050] | -0.134 [-0.170, -0.091] |
| validation-mix-random | -2.075 [-4.353, +0.184] | +0.073 [-0.047, +0.235] | +0.203 [+0.117, +0.292] |

Intervals use 1,000 paired resamples of the same ten conservative capture groups with replacement (seed 20261129), treating groups as exchangeable units. Each group is equally weighted; within each group COCO AP averages only categories with ground truth. Thus macro group AP and its difference/interval are different estimands from pooled seven-class AP above. Intervals are descriptive group-mix sensitivity, without multiplicity correction; ten groups do not establish geographic/weather independence. Group p95 differences are means of group-specific p95 differences, not a CI for pooled p95. They omit training-seed and repeated-timing variability.

Service includes decode, novelty, transfers, inference, synchronization and policy updates. Ten warmups/action use a training frame, with profiling wall cost separately recorded. NVML GPU-device energy excludes host/CPU power; no cross-platform energy ratio is supported. Single-run timing does not establish stable tails or streaming drops/age. Random seed42 action probabilities come from validation and are not guaranteed cost matching. Negative outcomes are retained; no further tuning follows these results.

All output hashes, ordered input IDs, six complete summaries, finite predictions and frozen split hashes passed integrity checks. Raw evidence stays outside Git under `/media/imsel/4TBSSD/EMCH585_Artifacts/final_holdout_20261129/frozen`. The create-only final run and exclusive launcher/evaluation locks forbid routine duplicate runs.

Remaining physical/external requirements: staged varied camera sessions, joint pair sampling with supervised acquisition, exposure/landmark verification, reviewed labels and optional external power meter; original ApproxDet case data, trained published policy assets/comparable reprofiling; instructor template/rubric/date clarification, venue/authorship/presenter/video and submission decisions. No camera accuracy or full published-system reproduction is established.
