# Remaining research work and execution protocol

The completed RGBT-Tiny failure analysis leads into a staged detector,
controller and resource study. These stages are authorized project work.
Completed results, queued runs and work requiring physical input remain distinct.
The fresh RGBT-Tiny holdout is not automatically unlocked by either development
queue. On November 29 the user additionally authorized a separate scheduled
follow-up to review completed development evidence, freeze the final protocol,
and perform the one-time holdout evaluation without requesting another approval.

## Detector actions and refinement

The first stage has completed all 4,419 validation pairs at fixed 640, fixed 960,
fixed 1280 and four overlapping tiles. The checkpoint remains fixed. Enlarging
inputs or tiling does not improve overall AP; fixed 640 reproduces its earlier
score. [Results](../results/processed/rgbt_detail_20261129/REPORT.md).

Two subsequent arms start from the same seven-class validation-best checkpoint:
a stock continuation and a stride-four P2 warm start. Both use seed 42,
AdamW at 0.0001, the same train/validation partition, multi-scale 480/544/576/640,
batch 16, patience 6, and a cap of 12 epochs or 45 minutes each. The optimization
cap excludes final validation/checkpoint processing. This is a bounded exploratory
comparison, not a broad sweep or proof that architecture alone causes a change.
P2 transfer preserves the four-channel stem and compatible shared seven-class
head tensors; a local check transferred 708/902 tensors. New P2 blocks are fresh.

Each arm is evaluated with exact native-coordinate pycocotools at fixed 640.
Its output directory contains the frozen checkpoint hash, source/data references,
preflight, epoch progress and the selected model. The original detector is retained
as a candidate. No training takes place on the Jetson CPU.

## Actual resource contention

The resource block has 54 cases: three frozen M3FD-trained detector families,
two local controls (fixed 576 and guarded), quiet/CPU/GPU conditions and three
fresh-process repetitions. All 841 M3FD validation pairs are used in the same
grouped order. No new test data, fitting or family checkpoint selection occurs.

An intervention occupies only the middle frame third. CPU intervention runs two
owned busy processes on inference cores. GPU intervention runs an owned 2048×2048
FP32 matrix workload on the same GPU, requesting approximately 90% active duty.
Actual telemetry and worker PIDs are retained; the requested duty is not a promise
of driver-reported utilization. Workers have a 20-minute ceiling and are stopped
by explicit owned-process cleanup. No unrelated process is terminated.

Service includes native image decoding, transfer, inference and controller
updates. This deliberately differs from the earlier predecoded platform study.
Profiling and intervention setup are separate, and NVML energy includes the GPU
contender. It must not be relabeled isolated model energy. The 25 ms budget is
frozen even when infeasible. Quiet controls use the same middle-third images;
run-specific p95 ranges and paired differences summarize three repetitions.
These grouped still images do not establish continuous-video streaming behavior.

## Probing controller development

The prototype uses only current pixels and past detections/costs. It requests
fixed 960 probes periodically, after sustained empty pedestrian feedback or after
current-frame pixel novelty. It uses 64×48 features, a 0.12 novelty threshold, a
four-frame empty-history guard and cost estimates with a 10% budget reserve.
Each probe replaces that frame's normal inference; the work is charged to service.
Sequence boundaries reset state. Unaffordable probes and infeasible budgets are
explicit outputs. Tests verify that empty feedback cannot prevent future probe
requests and that a probe is not accidentally extended by dwell logic.

After both detector arms finish, the controller queue selects the highest
fixed 640 validation-AP detector, preserving original/stock priority on exact ties.
It evaluates fixed 480/640/960, probe periods 4/8/16 and a no-probe ablation in
shuffled order. A final seeded random control uses the selected validation action
mix. This matches action probabilities; measured cost matching is not assumed.

The period with highest validation AP among p95≤25 ms cases is retained, with lower
mean cost as a tie-break. If none is feasible, the fastest p95 is retained with
infeasibility explicit. A candidate record preserves hashes and results for final
review and preregistration. The output is a development candidate, not a verified
improvement. Final detector, baseline selection, thresholds, budgets and source
must be frozen before the single fresh holdout evaluation.

## Camera acquisition and repeated replay

The first native ten-minute M364C session is complete, with 2,725 RGB and 2,737
thermal PNGs and hardware timestamp provenance. Pairing within 50 ms retains 1,048
pairs over 600.145 seconds. This sparse retained stream does not establish full-rate
throughput or synchronized exposure. The saved CSV calibration is applied without
claiming verified geometric registration. A 20-pair human review/label package is
ready locally. [Acquisition report](../results/processed/camera_session_20261129/REPORT.md).

The Jetson replay block contains nine full offline runs (three families×three
fresh processes) and three ten-minute wall-clock YOLO replays at the retained
arrival times. Fixed 576, four CPU threads and a 50 ms budget are frozen. The same
scene is reused; no human-verified accuracy, independent environment coverage or
stable p99 is claimed. Dashboard inference pauses during measurements and restores
its previous running state in finally; camera acquisition/control remains available.

Three varied sessions, exposure synchronization checks, verified landmarks and
human labels require physical participation. Independent per-sensor downsampling
must be addressed before counting a future recording as a synchronized dataset.
An external power-meter cross-check requires that equipment.

## Published baselines

ApproxDet's original model and scheduler have passed an isolated CPU compatibility
check using Python 3.7.12, TensorFlow 1.15.5, NumPy 1.16.4, scikit-learn 0.21.3 and
OpenCV 4.1.1. The original graph runs three proposal/scale settings on a project
validation RGB frame. This is not its original ImageNet-VID case or a multimodal
benchmark. The supplied case archive download failed; the exact failure log is
preserved. Its TX2 performance models have not been reprofiled for these hosts.

The isolated source copy now uses cleanup restricted to owned processes, with
the original generator preserved. Tests show that cleanup leaves an unregistered
process alive. The original pinned source snapshot is unchanged. No upstream GPU
contention worker has been launched on the shared workstation.

Chanakya's original policy constructor/action API is checked separately on CPU
using synthetic states and random initialization. Trained policy checkpoints are
not bundled in the preserved source. This is not trained-policy inference or an
original-case reproduction. Comparable profiling, tracking/detector capabilities,
original data/assets and any documented multimodal adaptation remain open.

## Evidence and monitoring

Workstation roots:

- `/mnt/12TB_Drive/whisenaj/EMCH585_training/research_followup_20261129`
- `/mnt/12TB_Drive/whisenaj/EMCH585_training/controller_followup_20261129`

The first queue serializes resource tests, two refinement arms and their scoring
on GPU 3, UUID `GPU-c1ac767b-2eb6-6a70-6409-44664d62ef58`. The second waits for its
completion, then runs controller development. Other workstation GPU jobs remain
active. Source versions are preserved separately as src/src_v2/src_v3; manifests
record hashes rather than silently replacing running code.

Local live state is in `TODO/RESEARCH_QUEUE_STATUS.json` and
`/media/imsel/4TBSSD/EMCH585_Artifacts/research_followup_20261129/status.json`.
A watcher mirrors status every 30 seconds. It defers large archive reads until
timed workstation stages finish, then archives outputs and generates the resource
summary. Camera replay status is
`/media/imsel/4TBSSD/EMCH585_Artifacts/m364c_replays_20261129/status.json`.

The [conference research draft](deliverables/CONFERENCE_PAPER_DRAFT_20261129.md)
contains completed findings and labels pending results. Instructor requirements,
venue/authorship details and final claim review remain necessary before submission.

## Twenty-minute automatic continuation

The local user timer `emch585-research-followup.timer` checks the live remote
queues at minutes 00, 20 and 40 each hour. It is enabled across user-manager
restarts, with lingering enabled; the Jetson must stay powered and connected.
Existing serial queues already start model scoring and controller development
without waiting for this timer. While they are healthy and active, the check
records status without starting another agent or GPU job.

If either queue fails or its owner process disappears, the timer starts an
authorized Codex follow-up to diagnose and resume missing work. Once both queues
finish, it starts the evidence review, final protocol/evaluator preparation,
single frozen holdout block, and final document updates. An exclusive file lock
and systemd's single service prevent overlapping follow-ups. Holdout completion
and create-only freeze/run records must prevent duplicate final evaluations.
An agent turn can extend beyond an interval; the next turn cannot overlap it.

The scheduled instructions are
[RESEARCH_AUTOMATION_INSTRUCTIONS.md](RESEARCH_AUTOMATION_INSTRUCTIONS.md).
Status, timestamped checks, agent logs and answers live in
`/media/imsel/4TBSSD/EMCH585_Artifacts/research_automation_20261129`.
The service uses the existing logged-in Codex CLI and its default model.
It does not promise chat notifications. The timer stops after verified software
completion; varied camera staging, verified human labels and other physical or
external requirements stay open. Its installed units are under
`~/.config/systemd/user/`; versioned templates are in `scripts/systemd/`.

Five scheduler tests passed, verifying waiting for both queues, failure/dead-process
handling and refusal to finalize with missing state. A live check verified both
queue owner processes and returned `wait`. The first timer-triggered service
invocation succeeded at 15:20 EST on November 29, with exit status 0 and both queue
owners alive. The next scheduled check was confirmed for 15:40 EST.

## Finalization evidence — November 29, 2026

Both development queues completed. The separate internal review verified eight
unique 4,419-frame development cases, checkpoint/source hashes and split
membership. Original fixed640 validation AP 15.511% exceeds stock 15.286% and
P2 6.458%; the frozen detector rule retains the original. Probe16 is selected
with its +0.748 AP-point / +24.42% mean-service development tradeoff retained.

The [internal review](FINAL_PROTOCOL_REVIEW_20261129.md) links the create-only
[final protocol](../results/processed/final_holdout_20261129/FINAL_PROTOCOL.json)
and SHA-256 freeze manifest. Its separate durable launcher first passed six
24-frame validation smoke cases, then opened the six-case one-time holdout block.
Raw evidence stays outside Git at the remote `final_holdout_20261129/frozen`
root. The final job is monitored without relaunch; results and exports must pass
integrity checks before the software completion record can be written.

The final block subsequently completed all six cases. Local archive:
`/media/imsel/4TBSSD/EMCH585_Artifacts/final_holdout_20261129`. The complete output,
ordered input and split-hash audit passed. The final report includes all controls
and 1,000 paired capture-group resamples. Probe16 loses 1.314 pooled AP points
and increases mean service 30.81% versus the validation-selected fixed640
reference. No further method tuning follows the heldout result.

All requested research-document formats have been updated. The current branch is
`final-report-ieee-paper`; exports link to that branch's published files. The
20-minute timer is retired after this scheduled research scope is verified and
pushed. Physical camera staging/review, joint-pair acquisition improvements,
published-baseline prerequisites and course/submission requirements stay open.
