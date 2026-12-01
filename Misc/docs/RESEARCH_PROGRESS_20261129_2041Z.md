# Research recovery — November 29, 2026, 20:41 UTC

The scheduled check found stock refinement stopped after training, not during
optimization. The selected model and BEST_MODEL.json had already been saved;
`status('completed', **best)` collided with the status writer's explicit `arm`.
The stock arm early-stopped after eight optimization epochs (best fitness at
epoch two). Its pinned Ultralytics validation metric is not substituted for the
pending exact native-coordinate score.

The frozen checkpoint SHA-256 is
`0786283f20b83be46e9ba407cd8354fb94838abb073f9295a9b53b21d12cce80`.
Recovery verified that it equals training/weights/best.pt, its plan hash matches,
train/validation manifests, validation annotations and dataset YAML match the
source study, and the saved preflight confirms preserved four-channel stem,
seven classes, strides 8/16/32 and no holdout loading. No training was repeated.
The duplicate final epoch callback remains in the preserved epoch ledger.

Original queue logs/plans and failed evidence remain in place. Copies of both
failed queue states and the stock status are under the remote research root's
`recovery_v4/`. Its create-only RECOVERY.json records this mechanical recovery.
Immutable src/src_v2/src_v3 were preserved; src_v4 copies src_v3 and repairs the
refinement status writer. Its manifest and recovery plans are saved in
`results/processed/research_queue_20261129/`.

At 20:41:44 UTC the resumed research owner PID 1354714 completed three idle
observations on the reserved GPU UUID and began stock exact scoring. Remaining
serialized jobs are P2 refinement and exact scoring. Controller owner PID 1354717
waits for research completion and then runs the existing eight development cases.
Both launchers retain exclusive queue locks; the original dependency paths remain
valid. No other researcher process or GPU configuration was changed.

Local watcher PID 277364 mirrors the same roots every 30 seconds and defers large
archive transfers until terminal timing stages. Its log is
`/media/imsel/4TBSSD/EMCH585_Artifacts/research_followup_20261129/watch_recovery_v4.log`.
Ten scheduler and reliability-policy tests passed; the repaired module compiles.
The 20-minute timer remains active. No SOFTWARE_COMPLETE.json was created.

A concrete camera staging, joint pair sampling and human review procedure is in
[CAMERA_CAPTURE_REVIEW_20261129.md](CAMERA_CAPTURE_REVIEW_20261129.md).
Both TODO copies include this procedure and the recovery status, preserving the
pre-existing user edits. Untracked user presentation files, instructions and the
watcher-generated contention report were left untouched.

Next scheduled work must monitor these owners rather than launch another queue.
After development completes: audit exact model/control outputs and hashes,
implement and validate the separate evaluator, freeze the final protocol, execute
the single fresh holdout block, and update/inspect all requested document exports.
The holdout remains sealed; no final settings were selected from holdout data.

Physical camera staging, landmark/exposure verification, human labels and an
external power meter remain open. ApproxDet original data is unavailable; trained
published policy assets and comparable reprofiling also remain external blockers.
Instructor template/current rubric, venue/authorship, presenter/video and actual
submission decisions remain pending. No messages or submissions were sent.
