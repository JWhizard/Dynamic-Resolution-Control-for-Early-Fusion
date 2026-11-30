# November 29 validation

The RGBT-Tiny diagnostic analysis independently reproduces saved fixed640 AP,
AP50 and pedestrian recall exactly. Five resolution caches support confidence,
size and sequence checks, with a separate maxDets sensitivity check. The
higher-detail follow-up completes four cases on all 4,419 validation pairs and
again reproduces fixed640 AP. Run-source snapshots preserve the entry-point and
tile-engine hashes. The initial diagnostic stage did not score holdout; the separate final audit below is now complete.

Command:

```bash
.venv/bin/python -m pytest -q \
  tests/test_high_detail.py tests/test_camera_session.py \
  tests/test_native_camera_import.py tests/test_reliability_policy.py \
  tests/test_owned_contention.py tests/test_rgbt_training.py \
  tests/test_rgbt_development_analysis.py tests/test_flir_bridge.py \
  tests/test_adaptive_study.py tests/test_family_evaluation.py \
  tests/test_sequence_controller.py tests/test_video_experiments.py
```

Result: **44 passed**. These are targeted checks, not a claim that missing
external-asset/CUDA tests in the historical full suite were repaired. New entry
points compile and the working-tree whitespace check passes.

The tile checks cover native-coordinate restoration, complete overlap coverage
after internal-margin rejection, and class-aware duplicate suppression. The
probing tests cover periodic timing, empty-feedback requests, group resets,
infeasibility, contention response and the no-probe ablation. One test caught and
corrected dwell logic that extended a nominal one-frame probe. A manual P2
transfer check preserves the four-channel stem and shared seven-class head,
transferring 708/902 tensors into strides 4/8/16/32. Training preflight repeats
stem, stride, channel and split checks before optimization.

The owned-cleanup check terminates its registered child and confirms that an
unregistered process remains alive. The isolated upstream memory worker compiles.
ApproxDet's scheduler and original detector graph run in the isolated CPU
environment; three proposal/scale settings produce finite outputs. Chanakya's
original policy API returns valid action indices for three synthetic states on
CPU. Neither is an original-case or multimodal baseline reproduction. The
ApproxDet case archive download failed and trained Chanakya policy files are not
bundled in the preserved source.

The M364C control and detection UIs respond on ports 8080 and 5000. Native recording
preserves 2,725 RGB and 2,737 thermal PNGs with hardware timestamp provenance and
strictly increasing per-stream clocks. One-to-one pairing within 50 ms retains
1,048 pairs; all referenced files exist and have recorded hashes. The importer
tests verify matching, crop geometry and the C++ integer grayscale coefficients.
Camera image overlays were visually inspected, without claiming a registration
or synchronized-exposure pass. Empty review templates are not attached as ground
truth. These checks preceded the completed replay/resource/refinement stages; their
subsequent final results and integrity checks are recorded below.

The initial five-page conference draft PDF and 19-slide review PDF were exported and
sample pages visually inspected. The editable Word file embeds its chart instead
of linking to a host-local image; a PDF round trip confirms the embedded image
renders. Both original GIF media payloads remain byte-identical in the updated
PowerPoint package. Older dated deliverables are preserved.

Separate remote source versions and SHA-256 manifests prevent running jobs from
silently adopting later code changes. Status watchers defer large archive I/O
until timed workstation stages finish, generate result reports and mark only
finite completed comparisons in the checklist. Final protocol freeze, fresh
holdout scoring, original-case baseline reproduction, human camera labels,
diverse captures and instructor/venue requirements remain open.

## Final evaluation and export audit

The six-case frozen holdout block completed once, with 4,294 ordered inputs per
case and ten conservative capture groups. The archived FINAL_PROTOCOL and FREEZE
bytes exactly match the repository copies. All declared output SHA-256 values,
ordered trace IDs, finite predictions, counts and native split hashes passed the
final audit. Ten group scores per policy support 1,000 paired group resamples.
No inference or method selection was repeated during this reporting audit.

The final comparison is probe16 AP 9.909% versus fixed640 11.223%, a -1.314 point
pooled AP change and +30.81% mean service. The paired macro group AP change is
-1.599 points [95% descriptive interval -2.632, -0.679]; macro group and pooled AP
are distinct estimands. These intervals omit training-seed and repeat-run timing
variation. Full results and audit proof are in results/processed/final_holdout_20261129/.

Additional checks: `pytest -q tests/test_final_holdout.py
tests/test_research_followup_schedule.py` passes **9 tests**. `python run.py`
rebuilds all twelve small study tables and eight figures and reproduces **25/25**
headline numbers, including both final AP values. New Python entry points compile.
A regression check verifies that a failed scheduled agent exits nonzero and saves
its return code, instead of reporting systemd success after a usage-limit failure.

The IEEE paper rebuilds successfully with latexmk (nine pages). The dated research
draft, Word file, portable HTML and both decks are re-exported from completed
results. Word embeds both charts with no file: image or document-link targets;
HTML embeds its images and uses repository links. Both original animated GIF
payloads remain unchanged. Final decks contain 28 and 25 slides, with stale
sealed-holdout speaker notes corrected. Final result pages and slides were rendered
and visually checked. The instructor template, author/presenter details, talk
trimming/video, raw-data hosting, submission and physical camera checks remain open.
