# M364C capture and human review procedure — November 29, 2026

The completed indoor pilot contains 1,048 retained pairs over 600.145 seconds.
Twelve replays measure service and energy on that same scene; they supply neither
human-verified accuracy nor varied environment coverage. Existing empty annotation
and landmark templates are unreviewed material, never ground truth.

## Before a physical session

A person must stage and supervise each of three separate 10–15-minute sessions.
Choose and record actual distances, person/object motion and lighting conditions;
only describe conditions that were performed. Obtain permission for the scene and
avoid recording bystanders. Use a finite stop time, confirm free storage, and keep
images, labels and timestamp metadata outside Git. The last verified control UI is
http://10.35.216.167:8080/ and the detection dashboard uses port 5000.

Record sensor identifiers, mode, resolution, zoom, calibration-file hash, start/end
times and any dropped frames. At each tested distance, inspect corresponding
landmarks in both sensors. Save measured pixel residuals and reviewer decisions;
loading the existing calibration alone does not verify registration. Record exposure
settings and synchronization evidence separately: a timestamp difference below
50 ms is a pairing rule, not proof of simultaneous exposure.

## Joint pair sampling contract for the next acquisition implementation

The current independent sensor-save timing loses pairs. A future recorder should
buffer both sensor streams, retain hardware timestamps and unique frame identifiers,
and form pairs before applying a shared retention schedule. Match each frame at
most once within a declared tolerance; declare the nearest-time/tie-break rule,
buffer horizon and unmatched-frame counters. On each joint sampling tick, write
one matched RGB/thermal pair and one atomic metadata record, or record a missed
pair. Never independently subsample the two streams and then call the result a
synchronized dataset. Store timestamp units, clock-domain assumptions, measured
pair deltas and any sensor-clock alignment evidence.

Validate pairing first with synthetic timestamps covering ties, out-of-order
arrivals, missing frames and buffer expiry. Then use a short supervised capture to
check uniqueness, pair counts, timing deltas and storage completeness. Full-rate
claims require measured sustained acquisition and retention rates for both sensors.
Changes to the external camera app need a reviewed patch and a bounded supervised
trial; this procedure does not claim that joint sampling is already implemented.

## Human review and labels

Use the existing 20-pair package under
`/media/imsel/4TBSSD/EMCH585_Artifacts/m364c_session_20261129` as a starting review
sample. A reviewer opens both images, checks alignment and timestamp provenance,
and records accepted/rejected/uncertain status with a reason. Do not turn blank
rows into negative examples. Review all declared classes, draw boxes in the
visible/native coordinate system, and explicitly record an inspected image with
zero objects. Keep ambiguous, occluded and out-of-view objects under a written
annotation convention. Save reviewer identity/date and an annotation version hash.

A second pass should check class names, native image bounds, missing objects and
RGB/thermal identity. Freeze the accepted image list and labels before scoring;
report exclusions and the small, nonrandom sample scope. Landmark acceptance,
exposure synchronization and detection labels are separate checks. Until actual
human review is recorded, camera accuracy remains unavailable.

An external power-meter comparison additionally requires the meter, its measurement
scope, synchronized intervals and a recorded calibration/setup. Host rail telemetry
alone does not satisfy that check.
