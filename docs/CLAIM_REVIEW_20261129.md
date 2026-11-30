# Claim review for the conference draft

| Claim | Current evidence | Wording to retain |
|---|---|---|
| Adaptive resolution improves accuracy and efficiency generally | Mixed outcomes; probe16 gains validation AP at higher cost, but frozen holdout AP falls to 9.909% vs 11.223% for fixed640 | Report each comparison; no universal advantage |
| Three models provide controlled architecture superiority | Frozen trained checkpoints with different training recipes/budgets | Checkpoint comparison across three families |
| RGBT-Tiny has 93,000 paired images | Local audit has 46,701 pairs, with two modality images per pair | 46,701 pairs; distinguish frames from pairs |
| Target training resolves cross-dataset failure | Seven-class validation AP 15.511%; pedestrian recall 1.046% | Target detector remains weak on pedestrians |
| Tiny object size causes the failure | Scale and capture groups are confounded; larger pedestrian bins do worse here | Tiny footprints are relevant; causal attribution remains open |
| Low confidence alone explains missed pedestrians | Recall 15.93% at 0.001 with 54,190 false positives | Threshold reduction is insufficient |
| Larger input is a safe fallback | 960/1280/tiles reduce overall AP for the current checkpoint | Preserve negative results and validate new detector/actions |
| The novel controller is effective | Eight development and six frozen holdout cases complete; validation gain does not carry over to holdout | Report exact validation/holdout tradeoffs and single-run limitations; no general effectiveness claim |
| Published baselines have been reproduced | ApproxDet graph/scheduler CPU compatibility; Chanakya random-policy API check | Compatibility preparation; original-case and comparable full-system runs pending |
| The KAIST study establishes actual GPU contention | Its intervention changes preprocessing thread count | Keep separate from the new actual CPU/GPU workload study |
| Actual resource results establish streaming behavior | New study uses grouped M3FD still images and offline service | Resource sensitivity under declared workloads only |
| A 10-minute recording proves sensor synchronization | Hardware provenance; 1,048/2,725 RGB frames paired within 50 ms | Timestamp pairing is measured; exposure synchronization unverified |
| Applying a calibration verifies registration | Existing CSV warp applied; human landmark review pending | Calibration applied, registration unverified |
| Unpaired camera inputs are detector drops | Independent sampling removes many pairs before replay | Report pairing exclusions separately |
| New camera results establish accuracy or diverse environments | One initially indoor view without verified labels | Unannotated operation/replay evidence |
| Three repeated runs establish stable p99 | Repetitions reuse one sparse paired scene | Report run ranges and source duration; avoid universal tail claims |
| NVML and Orin rails permit a platform energy ratio | GPU-device versus shared-host measurement scopes differ | Report scopes separately |
| Three physical platforms were tested | Workstation and Orin are two hosts | CPU/GPU backends are not extra physical platforms |
| All final tests were untouched | Older official tests/prefixes were examined; fresh Tiny holdout has a separate create-only freeze and one-time final block | Distinguish exploratory evidence from frozen fresh-holdout outcomes |
| The manuscript is ready for submission | Research draft with completed research evidence; instructor/venue/authorship details pending | Draft; final review and submission remain open |

Numeric claims should trace to frozen result files rather than progress counters.
The final evidence review incorporates completed refinement/controller/resource and
replay results. Primary adaptive-system/dataset descriptions were checked against
author/proceedings pages. The separate internal freeze review precedes holdout
access. Final result integrity, exported figures and document samples must be
verified before software completion; no submission is authorized.
