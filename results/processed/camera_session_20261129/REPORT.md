# M364C ten minute native recording

The November 29 recording saved 2,725 RGB and 2,737 thermal PNGs over approximately
600 seconds. Every metadata entry identifies a hardware timestamp, and both
streams have strictly increasing timestamps. The files and metadata are
preserved; the recording settings were restored after acquisition. These are
decoded 8-bit PNG frames from the C++ acquisition service, with both saved streams
at 1920×1080; they are not radiometric raw sensor measurements.

Independent five-FPS save gating yielded about 4.5 saved frames per second per
sensor. Pairing saved frames one to one within 50 ms retains 1,048 pairs spanning
600.145 seconds. Median pairing skew is 23.12 ms, p95 is 47.98 ms and maximum is 49.92 ms.
The importer excludes 1,677 RGB and 1,689 thermal frames; those exclusions are
pairing losses, not detector-dropped frames. Every metadata entry has a saved
PNG. No fallback timestamps were needed.

The retained images have the existing zoom-dependent CSV transform applied,
including the C++ service's integer grayscale conversion, nearest sampling,
overlap crop and thermal normalization. Applying a calibration does not establish
physical registration. Hardware timestamp provenance and proximity likewise do
not establish synchronized exposure. The manifest keeps both verification flags
false. The sparse paired timeline is unsuitable for a full-frame-rate throughput
claim; preserve full-rate streams or sample jointly after pairing in the next
acquisition protocol.

The initial current view is an indoor lab without visible people. No independent
weather/location coverage, human ground truth, or three varied sessions is
claimed. Twenty uniformly spaced image pairs, an empty person-label template,
a scene-review sheet and a landmark template are ready for human review at:

`/media/imsel/4TBSSD/EMCH585_Artifacts/m364c_session_20261129/human_review`

The template is unverified and is not attached as ground truth to the replay
manifest. Camera images remain in the local artifact directory.

Three fresh-process offline replays per detector family and three ten-minute
wall-clock YOLO replays of retained arrivals are running separately. They measure
replay operation, service, output age and rail energy without accuracy scoring.
They reuse the same scene and do not establish independent environmental
robustness or stable p99. The detection dashboard is paused during this timing
block and is restored afterward; the camera-control server remains available.

Camera control UI, verified November 29:
`http://10.35.216.167:8080/`. Detection UI: `http://10.35.216.167:5000/`.

Native recording:
`/media/imsel/4TBSSD/EMCH585_Artifacts/m364c_session_20261129/native`

Paired replay input:
`/media/imsel/4TBSSD/EMCH585_Artifacts/m364c_session_20261129/paired/manifest.json`
