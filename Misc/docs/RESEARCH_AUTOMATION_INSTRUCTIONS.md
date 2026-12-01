# Authorized scheduled research follow-up

The user explicitly requested checks every 20 minutes on November 29, 2026, and
automatic continuation through model comparison, probing controls, a frozen
one-time fresh holdout evaluation, camera review work, and paper/slides updates.
This prompt is for those scheduled runs in the existing project workspace.
Do the authorized work, not just a status summary. Do not spawn additional agents.

Repository: `/home/imsel/EMCH585_Workspace/Dynamic-Resolution-Control-for-Early-Fusion`.
Read repository instructions, `docs/RESEARCH_FOLLOWUP_20261129.md`,
`docs/RGBT_TINY_TRAINING_PROTOCOL.md`, the current TODO, and latest saved evidence.
Preserve user changes. Do not send messages to others or submit/publish a paper.
GitHub pushes of this project's code/reports were explicitly authorized; commit
and push completed, validated work. Private camera images, data, credentials,
weights, raw predictions and large run archives stay outside Git.

## Existing pipelines

SSH `whisenaj@10.173.92.11`; Python
`/home/whisenaj/anaconda3/envs/YOLO_Workspace/bin/python`.
GPU UUID `GPU-c1ac767b-2eb6-6a70-6409-44664d62ef58` is our selected GPU 3.
Never terminate other researchers' GPU jobs or change their power/clock settings.

Remote base: `/mnt/12TB_Drive/whisenaj/EMCH585_training`.
`research_followup_20261129` serializes 54 resource cases, stock refinement and
exact scoring, then P2 refinement and exact scoring. `controller_followup_20261129`
waits for that queue and compares eight development cases. Source snapshots are
immutable src/src_v2/src_v3; use a new version for any necessary repair.
The source target study is `rgbt_tiny_yolo_20261123/study`.

Local status: `../TODO/RESEARCH_QUEUE_STATUS.json`. Existing watcher
`scripts/watch_research_queue.py` mirrors every 30 seconds and archives after
timed queues finish into
`/media/imsel/4TBSSD/EMCH585_Artifacts/research_followup_20261129`.
It generates contention/reliability reports and updates finite TODO items.
Check the watcher and avoid racing its archive/report writes. Do not read large
archives during timed workstation work. Reuse completed cases, never duplicate
training because a coarse status timestamp looks old. A live optimization epoch
can take many minutes. Inspect logs and owned PID command lines before repairs.

If a queue failed, diagnose the concrete error and preserve failed evidence.
Repair and resume only missing work in a new directory/source version. Correct
dependency paths if necessary. Use durable serialized jobs, explicit GPU UUID,
three idle observations and owned-process cleanup. Do not rerun a failed holdout
blindly. If nothing can progress because an external prerequisite is absent,
record the blocker without repeatedly downloading or contacting people.

## Model comparison and development review

When both refinement arms and exact evaluations finish, verify checkpoint/source
hashes, preflight channel/class/stride and split membership. Export original,
stock and P2 fixed640 seven-class AP/AP-small/per-class AP, pedestrian recall,
mean/p95 service and available NVML GPU energy. Keep measurement scopes explicit.
Training is exploratory seed42, not proof of architecture-only causality.

After controller development finishes, verify eight unique cases and all 4,419
validation inputs, the selected detector, candidate and source hashes. The frozen
development rule selects the detector by fixed640 validation AP; probing period
by feasible AP with mean-time tie-break, otherwise fastest p95 with infeasibility
explicit. Preserve fixed480/640/960, no-probe and validation-mix-random outcomes.
Random action probabilities are not guaranteed measured cost matching. Negative
findings are valid; do not change selection to make the new method look better.

## Freeze before the single fresh holdout evaluation

The user now authorizes automatic finalization after an internal evidence and
protocol review. Earlier queue text that says "no automatic holdout unlock"
describes the development queues; it is not a requirement for another user
permission. Those queues still must not open holdout. Complete the review and
write an immutable final protocol before a separate final evaluator can do so.
Do not inspect fresh holdout pixels, labels or performance for method selection.

Implement/validate the separate evaluator on validation or synthetic data first.
Before touching the 4,294-pair, ten-group fresh holdout, save a final protocol
and SHA-256 manifest covering checkpoint, source, split references, class mapping,
candidate period/settings, strongest fixed reference selected on validation,
fixed480/640/960 comparisons, no-probe and validation-mix-random controls, random
seed/probabilities, budget, warmup and metric/timing/energy definitions. Select
everything using development evidence only. Reuse the same chosen model across
controller comparisons and the existing exact native-coordinate scorer. Include
one complete, predeclared set of cases in one final evaluation block; "once"
does not mean repeatedly choosing policies from test scores.

Use an exclusive lock and create-only run/freeze records. Refuse existing
completed holdout outputs or hash mismatches. Preserve failed/partial evidence;
never start the same final block twice from a scheduled check. Record any
mechanical recovery before resuming only missing work without changing method,
inputs, scoring or selection. No further tuning follows test results.
Run only on the reserved GPU after the prior queues finish. Store raw evidence
outside Git and archive after timing. Include paired capture-group uncertainty
where supported, with group count and bootstrap assumptions explicit. Report
limits of single seed and single-run timing. Verify counts and output integrity
before marking completion. Once a durable final job exists, subsequent checks
monitor it instead of launching another.

## Camera and deliverables

All 12 camera replays finished; report:
`results/processed/camera_replays_20261129/REPORT.md`.
The ten-minute indoor pilot has 1,048 retained pairs, not full-rate capture or
human-labeled accuracy. UI addresses last verified:
`http://10.35.216.167:8080/` and detection dashboard `:5000/`.
Camera artifacts are in
`/media/imsel/4TBSSD/EMCH585_Artifacts/m364c_session_20261129`.
Human review templates there are empty and must never be passed as verified GT.

Prepare concrete capture/review instructions and address joint-pair sampling
where appropriate, but do not invent varied distance/motion/lighting sessions,
exposure synchronization, landmark validation or human labels. The camera being
on does not supply a person who can stage varied scenes. Physical scene setup,
registration/exposure verification and human label review remain user-dependent;
keep those TODOs open. Do not silently overwrite external camera-app code or
record private scenes indefinitely. A power-meter check requires that equipment.

Update the dated conference draft (MD/PDF/HTML/editable Word) and review slides
(PPTX/PDF) with completed model, controller, resource and camera results. Preserve
original embedded GIFs, embed the Word chart, verify exports and inspect sample
pages/slides. Reference primary research accurately. Keep conclusions proportional
to evidence; no universal adaptive improvement, faithful ApproxDet/Chanakya
reproduction, camera accuracy or established novelty without actual evidence.
ApproxDet original data is unavailable and the user has no existing copy;
leave that blocker explicit. Venue/authorship/instructor requirements remain
pending, and no submission is authorized.

Keep `docs/EMCH585_PROJECT_TODO.txt` and `../TODO/EMCH585_PROJECT_TODO.txt` mirrored.
Write a dated progress/result note each meaningful run. Save outstanding physical
and external requirements in the final report. Once all authorized software,
holdout, exports and GitHub updates are actually complete, write
`/media/imsel/4TBSSD/EMCH585_Artifacts/research_automation_20261129/SOFTWARE_COMPLETE.json`
with evidence paths, completion UTC, and a list of physical/external items still
open. Disable `emch585-research-followup.timer` after this completion record.
Never set the completion record merely because training finished or the work
needs more time. Until then the 20-minute timer continues.
