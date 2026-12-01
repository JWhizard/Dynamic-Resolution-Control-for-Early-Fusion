# Dynamic-Resolution Control for RGB/IR Early-Fusion Object Detection (M³FD)

Course research project on four-channel (B,G,R,IR) detection and causal input-resolution
control. The current study compares YOLO26n, Faster R-CNN and RetinaNet across M3FD,
KAIST, RGBT-Tiny and an unannotated indoor camera pilot. It measures accuracy, service,
streaming delivery where arrivals exist, and explicitly scoped energy. Fixed, adaptive,
no-probe and random controls preserve mixed and negative findings; the early
[`PROPOSAL.md`](Misc/PROPOSAL.md) describes the initial YOLO-only scope.

The final IEEE paper is [`Submission/Paper/EMCH585_IEEE_PAPER.pdf`](Submission/Paper/EMCH585_IEEE_PAPER.pdf)
and the presentations are in [`Submission/Presentations/`](Submission/Presentations/).
The final RGBT-Tiny evaluation has a separate
[`frozen protocol and evidence review`](Misc/docs/FINAL_PROTOCOL_REVIEW_20261129.md).
Its raw inputs, predictions and weights stay outside Git. Existing final run records
must be monitored and audited; routine reproduction must not launch the holdout again.
The camera pilot provides timing evidence without human-verified accuracy.

## Repository layout

| Folder | Contents |
|---|---|
| [`Submission/`](Submission/) | Final deliverables: `Presentations/` (all slide decks and their PDFs) and `Paper/` (final IEEE paper PDF, `latex/` source, earlier `drafts/`) |
| [`Code/`](Code/) | All source code: entry points, `experiments/`, `fusion/`, `src/`, `scripts/`, `tests/`, `configs/`, `splits/`, `dashboard/`, `figure_scripts/`, `deck/` |
| [`Figures/`](Figures/) | All figures and animations, including `data_plots/` (paper plots), `deliverables/` (deck media) and `datacapture_equipment/` photos |
| [`Models/`](Models/) | Runs, test results and outputs: `runs/` (checkpoints), `results/` (per-study processed results), `data/` (result tables) |
| [`Misc/`](Misc/) | Everything else: `docs/` (protocols, reviews, plans), course `instructions/`, proposal, FLIR setup notes |

`Code/` contains symlinks (`results`, `runs`, `data`, `figures`, `docs`, `paper`, `captures`) that point to
the folders above, so the code's repo-relative paths still resolve. **Run all commands from `Code/`.**
Unless noted otherwise, paths in the rest of this README are relative to `Code/`.

## Quick start: reproduce the results tables and figures

Needs only Python 3.10+, NumPy and Matplotlib. No datasets or GPU are required.

```bash
cd Code
python run.py        # rebuild data/*.csv from results/processed/, check headline numbers, plot figures
python result.py     # plot the accuracy, latency and energy figures into data/figures/
python run.py studies                      # list the full experiment pipelines
python run.py study rgbt-transfer -- ARGS  # run one full pipeline (needs datasets/hardware)
```

The IEEE-format paper source is in [`Submission/Paper/latex/`](Submission/Paper/latex/) (`Code/paper`). Every number and plot in it comes from
`paper/generated/`, which `python run.py` writes from `data/`. To rebuild the PDF:

```bash
python run.py paper && cd paper && latexmk -pdf main.tex   # needs pdflatex, TikZ, pgfplots
```

Result tables are in [`Models/data/`](Models/data/) and their plots in [`Figures/data_plots/`](Figures/data_plots/).
The datasets and the ~37 GB of raw experiment artifacts are linked from
[`Models/data/README.md`](Models/data/README.md). References are in
[`Submission/Paper/latex/references.bib`](Submission/Paper/latex/references.bib).

## AI assistance

OpenAI Codex and Anthropic Claude were used as coding assistants in this project: writing and
refactoring experiment, evaluation and plotting code, running and monitoring experiment queues,
and drafting documentation. Every reported number comes from logged measurements on the project
hardware (Jetson AGX Orin and the RTX 6000 Ada workstation), traceable through the hashes and
reports in `results/processed/`.

## Code layout (inside `Code/`)

| Path | What it is |
|---|---|
| `run.py`, `result.py` | Project entry point (rebuild tables, check headline numbers, run studies) and figure plotting |
| `src/reproduce/` | Code behind `run.py`/`result.py`: table export, headline-number checks, plots |
| `data/` | Small result tables and figures; links to datasets and raw artifacts |
| `experiments/` | Full study pipelines: training, KAIST video, RGBT-Tiny, Jetson TensorRT, contention, camera replay |
| `results/processed/` | Per-study summaries with a `REPORT.md` each |
| `prepare_m3fd_fourchannel.py` | 4-channel TIFFs + **sequence-grouped** 70/20/10 split (`splits/`) |
| `fusion/stem.py`, `fusion/trainer.py` | COCO stem inflation to B,G,R,IR; Ultralytics trainer with colour aug on 4-ch input and discrete {320,480,640} multi-scale |
| `train_early_fusion.py`, `configs/*.yaml` | One entry point per configuration (B0, B1, B2, specialists, MS) |
| `fusion/preprocess.py` | The single GPU inference path shared by evaluation and benchmarking |
| `live_dashboard.py`, `dashboard/` | Local live-camera dashboard for paired RGB/LWIR input and the sequence controller |
| `predict_cache.py`, `evaluate.py` | Per-image detection cache; pycocotools scoring of any per-image policy |
| `generate_oracle_labels.py` | Per-image oracle (B5) and matched random control (B4) |
| `scene_analyzer.py`, `controller_heuristic.py` | Scene features (+ microbenchmark), policies, CART controller (H) |
| `bench_latency_energy.py` | Batch-1 harness: per-stage CUDA-event timing, p50/p95/p99, peak memory, NVML energy; `--cpu-threads` constrained mode |
| `analysis.py` | Figures F1–F4 and tables T0/T1/A1 from `results/` |
| `run_m2.sh` | Milestone-2 pipeline after training |
| `tests/` | Stem equivalence, preprocessing vs Ultralytics, per-image AP vs pycocotools |

## Environment

Workstation: 4 × RTX 6000 Ada, Xeon w9-3495X, Linux 6.17. Actual toolchain: **PyTorch 2.10.0 / CUDA 12.8 /
Ultralytics 8.4.14**, Python 3.10. The proposal lists 2.5.1 / 12.1 / 8.4.79; those versions were not the
ones available. Milestone-2 runs used the `YOLO_Workspace` conda env as-is. It lacks scikit-learn and
nvidia-ml-py, so the controller uses a built-in CART and energy uses a ctypes NVML binding. Neither
package is required.

Data: `/mnt/12TB_Drive/whisenaj/Datasets/M3FD_Detection` (source) → `/mnt/12TB_Drive/whisenaj/Datasets/M3FD_4ch` (derived).

## Reproduce

```bash
python prepare_m3fd_fourchannel.py                       # split + TIFFs (~6 min)
for c in b0_rgb_640 b1_ir_640 b2_fusion_640 spec_fusion_480 spec_fusion_320 ms_fusion; do
  python train_early_fusion.py --config configs/$c.yaml --device 1; done   # ~95 min each
./run_m2.sh 1 1                                          # caches, oracle, controller, B4, benchmarks, figures
python analysis.py                                       # F1 (main result) from committed results/ only
```

Tests: `python tests/test_stem.py`, `python tests/test_per_image_ap.py`, `python tests/test_preprocess.py`.

## Final trained deployment model (2026-10-13)

The model to use for the project demo is the fixed-576 early-fusion detector:

- checkpoint: `runs/fixed576_lightweight_final_seed42/weights/best.pt`
- training config: `configs/fixed576_lightweight_final.yaml`
- size: 2,506,284 parameters, 5.12 MiB checkpoint
- grouped test result: 0.4207 mAP@50-95, 0.1508 AP-small, 0.7105 People recall at IoU 0.5/conf 0.25
- four-thread CPU: 23.05 ms mean, 25.87 ms p95, 43.4 FPS (3 repetitions x 419 test frames)
- SHA-256: `1018dd271f63aa21fa6405a45b1771c608244daa7ee9ca07baba863a7ec65b99`

It is fine-tuned from the multi-scale checkpoint at the measured best fixed operating point. Relative
to that checkpoint served at 576 px, fine-tuning adds 0.36 AP and 1.45 AP-small. Relative to serving
the original multi-scale checkpoint at 640 px, it adds 0.56 AP while reducing mean CPU latency from
27.79 to 23.05 ms (17%). The complete test row is in
`results/processed/fixed576_lightweight_final_test.csv`; the raw latency record is in
`results/raw/bench_fixed576_lightweight_final_seed42_fixed-576_test_cpu4_final.json`.

The stride-4 P2 alternative was also trained and evaluated (`configs/p2_lightweight_final.yaml`). It
did not improve accuracy and was slower, so it is retained as a negative ablation rather than used as
the deployment model.

## Live RGB/LWIR dashboard

The local dashboard consumes two already-registered OpenCV sources, fuses their frames in the trained
`B,G,R,IR` order, and runs the sequence controller with the multi-scale checkpoint. Sources can be USB
camera indices, video paths, or RTSP URLs. The inputs must have identical dimensions and deliver 8-bit
pixels; three-channel thermal video is converted to grayscale. Install the one UI-specific dependency
with `pip install -r requirements-ui.txt`, then run:

```bash
# Two USB/UVC cameras
python live_dashboard.py --rgb-source 0 --thermal-source 1

# Paired recordings, looped for a presentation
python live_dashboard.py --rgb-source rgb.mp4 --thermal-source thermal.mp4 --loop

# Network cameras
python live_dashboard.py --rgb-source rtsp://rgb-camera/stream \
  --thermal-source rtsp://thermal-camera/stream
```

Open `http://127.0.0.1:5000`. The dashboard shows the annotated RGB, thermal, or split view; current
resolution; rolling inference latency/FPS; class counts; synchronization skew; dropped frames; and
source health. It provides start/stop, confidence, dynamic/fixed-576, view, and snapshot controls.
Snapshots and their JSON metadata go to the ignored `captures/` directory.

The default dynamic policy is the preceding-detection sequence controller in
`results/processed/sequence/controller.json`, selecting from {480, 544, 576, 640} once every 16 frames.
It retains candidates down to confidence 0.10 for controller feedback regardless of the UI threshold.
The packaged multi-scale checkpoint is `runs/ms_fusion_seed42/weights/best.pt` (SHA-256
`79d21a315500db3e0d061ce273de5affe26e8b778055e50f9ceca22994a55cda`). Dynamic mode is an experimental
research demo: its measured test gain averaged +0.10 AP point and did not clearly beat the best fixed
operating point. The fixed-576 toggle provides a same-checkpoint comparison.

**Evaluator cross-check (B2, seed 42, test @640).** Ultralytics `val` gives mAP50-95 0.4427. The same
detections from our GPU path, scored with Ultralytics' AP code, give 0.4369. That 0.6-point pipeline
difference comes from antialiased bilinear resize vs cv2 INTER_AREA; mAP50 agrees to 0.001. Scored with
pycocotools (what we report), the same detections give 0.4274; that 1.0-point gap is the metric definition
(interpolation and maxDets=100). An earlier version assumed 1024×768 for every frame and under-reported by
5.8 points; that was caught by this check and fixed.

## Design refinements relative to the proposal

1. **Grouped split.** M³FD frames come from sequences, so under the proposal's stratified random split
   **48.2% of test frames have a near-duplicate in train** (thumbnail correlation > 0.95). Frames are
   grouped by connected components of thumbnail correlation > 0.85 (767 groups), and whole groups are
   split. The result is 2940/841/419 frames with 0% near-duplicate leakage (`splits/m3fd_grouped_seed42.json`,
   visual check in `splits/group_contact_sheet.jpg`).
2. **Native resolution is mostly 1024×768**, not 640×480. However, 274 of the 4,200 frames are smaller
   (400×280 to 880×520; 76 of the 419 test frames), and every box conversion uses per-frame sizes
   (`splits/image_sizes.json`). Small objects are area < 32² at native resolution: 14,073 of 34,407
   boxes (40.9%).
3. **Ultralytics 4-channel caveats handled:**
   - the pretrained stem is dropped on shape mismatch, so it is inflated in B,G,R,IR order;
   - RandomHSV skips non-3-channel images, so it is applied to channels 0–2;
   - `multi_scale` is continuous, so a discrete {320,480,640} draw is used per batch.
4. **Scene Analyzer.** The spectral feature is measured on native-resolution patches, because a 64-px
   thumbnail cannot contain frequencies above the 320-px Nyquist limit. M³FD has no scene tags, so
   day/night/adverse is a documented proxy (`scene_analyzer.SCENE_THRESH`, contact sheets in `splits/`).
5. **Oracle labels are computed on val, not train.** The detector memorises its training images.
6. **YOLO26 is NMS-free.** The last stage is timed as "postprocess" (confidence filter, rescale, D2H).
   The harness uses the deployment threshold of 0.25; mAP uses the standard conf=0.001 cache.
7. **No Orin yet.** The proposal's fallback constrained operating point (4 CPU threads, compute-bound) is
   reported alongside the GPU.

## Provenance

Each training run appends to `results/experiment_log.csv` (git SHA, source-code hash taken at launch, config,
seed, device) and snapshots its source into `runs/<run>/code/`. Each benchmark JSON in `results/raw/` records
the code hash, GPU state before and after (clocks, temperature, co-resident processes), torch/CUDA versions,
per-frame latencies and the resolution chosen per frame.

## Controllers (Milestone 2)

All controllers are fit on train or val and selected on val, then scored once on test. Every variant tried is
kept in `results/processed/policy_sweep_*.csv` and plotted in F6.

| Controller | Result (test, seed 42) |
|---|---|
| **v1: depth-3 classification tree** on oracle labels (`controller_heuristic.py`) | CV accuracy 0.41 = majority baseline. Scene features barely correlate with per-image resolution gain (\|ρ\| ≤ 0.16). |
| **Probe cascade** (`probe_features.py`, `controller_fit.py --kind probe`) | 320-px detections do carry the signal (ρ = 0.39), but the probe costs 44% of a 640 pass on CPU. With 192/256/320-px probes, every cascade loses to fixed-640 or to random. |
| **v2: cost-aware policy tree**, light features, fit on train (`controller_fit.py --kind scene --fit-split train --features lum_mean lum_std`) | Rule: `lum_mean <= 142 → 480 px, else 640 px`. AP 0.405 vs 0.403 ± 0.002 for a cost-matched random mix. Online CPU p95 31.9 ms vs 31.1 ms for fixed-640. |

The oracle (ε=0.05) reaches AP 0.423 at a mean CPU latency of 18.6 ms, vs 0.415 at 26.6 ms for fixed-640. The
headroom is real; scene-level control captures about +0.3 AP of the oracle's +3.5.

Controllers are fit against a frozen, pinned CPU cost model (`results/processed/cpu_cost_model.json`).
Deployment latency is re-measured in a single session by `bench_session.sh`: GPU 1 idle, CPU pinned to
cores 104–107 on this shared host.

Slides are built by `python3 scripts/build_m2_slides.py`, which writes `../Project_Presentation_whisenaj_M2.pptx`
and leaves the original deck untouched.

## Controller study, round 2 (2026-10-01)

See `docs/controller_improvement_plan.md` (motivation) and `docs/controller_results.md` (results).

- **The baseline is now the best-fixed hull**, not a random 320/480/640 mix. Fixed 576 px (AP 0.417, 23.5 ms
  CPU) beats 640 px (0.415, 28.0 ms).
- **About half the raw oracle gain was noise.** The cross-seed oracle leaves +0.6 to +1.8 AP of real headroom.
- **New pieces:**
  - `controller_v3.py`: cost-aware trees over {400, 480, 544, 576, 640} with denoised targets.
  - `controller_learned.py`: CNN and kNN controllers on 4-channel thumbnails, including their own measured CPU cost.
  - Cross-fitted labels from two half-train detectors (`configs/crossfit_ms_half*.yaml`).
  - `bootstrap_vs_hull.py`: fast, validated sequence bootstrap.
- **Result.** Learned controllers gain +0.4 to +0.9 AP when their compute is ignored. Once it is included,
  every controller ties the best fixed resolution.
- **Amortised sequence controller.** `fit_sequence_controller.py` fits a controller on cross-fitted,
  window-averaged targets. It uses preceding-frame detections already produced by the detector, holds
  each choice for 16 frames, and chooses from {480, 544, 576, 640}. Run it with
  `python fit_sequence_controller.py --interval 16`, then benchmark the exported artifact with
  `--policy sequence:results/processed/sequence/controller.json`.
- **3-seed table for all configurations:** `results/processed/T2_multiseed_all_test.csv`.
  - Fusion beats RGB-only by +2.8 ± 0.2 AP and IR-only by +7.7 AP.
  - The multi-scale model is +1.1 AP at 320 vs the 320 specialist, −0.1 at 480, and −0.7 at 640.

## Progress notes

- **2026-09-30** — Data prep, grouped split, and 4-channel pipeline done. Stem, preprocessing and
  evaluator tests pass. Ten detectors trained: six seed-42 configurations, plus seeds 123/456 for B2 and MS.
  - The evaluator cross-check found a frame-size bug (5.8 pts); it is fixed.
  - Controllers v1, v2 and the probe cascade were evaluated.
  - Benchmarks were run in one pinned session.
  - The Milestone-2 deck is built.
  - Orin not yet brought up.

## Jetson continuous-video evaluation

The local research extension adds ordered RGB/IR capture, video replay,
per-frame tail-latency/controller-overhead traces, Jetson INA3221 rail energy,
controlled inference-thread changes, CPU contention, synthetic modality stress,
and fixed/feedback/sequence baseline comparisons. Start with
[`docs/RESEARCH_EVALUATION.md`](Misc/docs/RESEARCH_EVALUATION.md).

```bash
.venv/bin/python -m experiments.pilot --manifest captures/research_flir_pilot/manifest.json \
  --output captures/new_orin_results --reps 2 --frames 120
.venv/bin/python -m experiments.report captures/new_orin_results
```

This is a short CPU pilot on one unannotated indoor FLIR clip. It does not
establish detection accuracy, natural-environment robustness, CUDA/TensorRT
performance, or generalization across detectors/datasets/hardware. The research
document specifies the additional evidence needed for each claim.


### November 13 GPU follow-up

A matching JetPack TensorRT backend now executes the exported project detector
on the Orin GPU while preserving CPU preprocessing. The new study includes
labeled KAIST night-preview transfer, five-run/12,000-frame replay endurance,
CPU/GPU/memory contention, causal streaming accuracy, guarded-policy ablations,
and cold/warm measurements. Frozen night transfer is weak; robustness and
cross-detector/platform claims remain unproven.

- [Measured GPU results](Models/results/processed/orin_followup_20261113/REPORT.md)
- [GPU setup and reproduction](Misc/docs/GPU_SETUP.md)
- [Report draft](Submission/Paper/drafts/REPORT_DRAFT.md)
- [Presentation draft](Submission/Presentations/EMCH585_PROGRESS_DRAFT.pptx)
- [Published-baseline/training plan](Misc/docs/BASELINE_REPRODUCTION_PLAN.md)

### November 16 held-out detector comparison

Faster R-CNN and RetinaNet completed provisional two-hour GPU training runs.
All three frozen checkpoints were scored at fixed 576 on the same 419 grouped
M3FD test pairs: AP 41.21% (YOLO26n multi-scale), 40.16% (Faster R-CNN),
and 30.37% (RetinaNet). Training budgets/preprocessing differ; adaptive-resolution
and cross-platform comparisons remain open.

- [Scores, protocol, limitations and reproduction](Models/results/processed/heldout_families_20261116/REPORT.md)

### November 16 cross-family adaptive-resolution follow-up

Completed 24 disk-replay GPU cases, 24 separate buffered-input GPU cases,
and 12 short Jetson CPU cost cases. The frozen scene controller has no consistent
accuracy/cost win across all three detectors. Disk PNG decoding dominates the
primary workstation service costs. New-family Jetson CPU results are slow;
new-family GPU deployment and longer continuous-video experiments remain open.

- [Adaptive results, plots, methods and limits](Models/results/processed/adaptive_families_20261116/REPORT.md)

### November 16 complete Jetson GPU deployment

Faster R-CNN and RetinaNet now run their complete detection graphs in native
TensorRT on the Orin GPU, retaining original CPU transforms. Both passed 68
primary numerical cases. A 72-run matrix compares all three GPU detectors
across four fixed resolutions and four adaptive policies, with three fresh
processes per case and measured controller/latency/named-rail energy costs.
49 targeted tests passed. The short indoor clip remains unannotated; stable
new-family tails and broader continuous-video robustness remain open.

- [GPU deployment results and plots](Models/results/processed/family_trt_20261116/REPORT.md)
- [Export, validation and reproduction](Misc/docs/FAMILY_TENSORRT.md)

### November 19 full-sequence labeled video evaluation

All 162 Jetson TensorRT cases completed across three frozen detectors and six
full KAIST day/night sequences: 16,873 unique RGB/thermal pairs and 455,571
source-frame evaluations across the policy/control matrix. Latest-due-input
replay processed 280,026 arrivals and dropped 175,545. The study extends earlier
30-second prefixes and does not use KAIST for model or policy fitting.

- [Per-sequence scores, costs and completion validation](Models/results/processed/kaist_long_video_20261118/REPORT.md)
- [Fixed/adaptive comparison, day/night accuracy, drops, latency and energy analysis](Models/results/processed/kaist_long_video_20261118/analysis_20261119/REPORT.md)
- [Dataset selection, frozen protocol and reproduction](Misc/docs/KAIST_VIDEO_PROTOCOL.md)
- [Project to-do list](Misc/docs/EMCH585_PROJECT_TODO.txt)

The analysis reports sequence-macro accuracy and pooled latency/age percentiles;
dataset-pooled COCO accuracy is not claimed. Separate day/night clips do not demonstrate
natural environment transitions, and named-rail energy includes host activity.

### November 23 RGBT-Tiny comparison and updated review drafts

The three frozen M3FD-trained models completed the full official RGBT-Tiny test
split (12,590 paired images, 30 sequence IDs) at fixed576. Original M3FD test
predictions were rescored on the shared bus/car/person classes. Shared-class
COCO AP is 54.730% / 51.904% / 43.793% on M3FD and 0.095% / 0.114% / 0.013%
on RGBT-Tiny for YOLO26n / Faster R-CNN / RetinaNet, respectively. This is
frozen transfer, not within-dataset training or an intrinsic dataset ranking.

- [Comparison, class metrics, object-scale audit and validation](Models/results/processed/rgbt_tiny_comparison_20261123/REPORT.md)
- [Matched-input Orin/workstation costs and energy measurement scopes](Models/results/processed/platform_comparison_20261123/REPORT.md)
- [Updated report PDF](Submission/Paper/drafts/EMCH585_REPORT_REVIEW_20261123.pdf)
- [Editable Word report](Submission/Paper/drafts/EMCH585_REPORT_REVIEW_20261123.docx)
- [Updated slides with recorded daytime/nighttime GIFs](Submission/Presentations/EMCH585_PROGRESS_REVIEW_20261123.pptx)
- [Slide PDF](Submission/Presentations/EMCH585_PROGRESS_REVIEW_20261123.pdf)
- [Current checklist](Misc/docs/EMCH585_PROJECT_TODO.txt)

The 18 platform runs use identical predecoded inputs and three fresh processes
per model/platform. Backends differ, and NVML GPU energy and Orin host rail sums
have different scopes. The official RGBT-Tiny split has disjoint sequence IDs,
but eight DJI filename prefixes occur in both partitions. The later target study
quarantines related prefixes and exact duplicates before making its new split.
No target fitting ran in this frozen-transfer comparison.

### November 29 completed target and resource studies

Target-trained YOLO26n and its nine development comparisons completed after the
frozen-transfer study. Fixed 640 achieves 15.511% seven-class validation AP, but
pedestrian recall remains 1.046% at confidence 0.25. Confidence sweeps and sequence
diagnostics show that reducing thresholds alone does not fix the failures.
Larger inputs and overlapping tiles do not improve overall AP for this checkpoint.

The serialized software studies completed: 54 actual CPU/GPU resource cases across
three detector families, two bounded stock/P2 refinement arms, and eight probing-policy
development cases. Each refinement used a 12-epoch/45-minute optimization cap. The new M364C
ten-minute pilot preserves hardware timestamp provenance, but its sparse retained
pairs do not establish synchronized exposure, registration or camera accuracy.
All 12 camera timing replays completed. The final target protocol was then frozen
before six one-time holdout cases: fixed640 AP 11.223%, selected probe16 AP 9.909%.
The development improvement did not carry over; no further tuning follows holdout.
See [final results](Models/results/processed/final_holdout_20261129/REPORT.md).

- [Failure analysis and figures](Models/results/processed/rgbt_tiny_diagnostics_20261129/REPORT.md)
- [Higher-detail action results](Models/results/processed/rgbt_detail_20261129/REPORT.md)
- [Model refinement comparison](Models/results/processed/rgbt_refinement_20261129/REPORT.md)
- [Controller development](Models/results/processed/reliability_development_20261129/REPORT.md)
- [Frozen holdout results](Models/results/processed/final_holdout_20261129/REPORT.md)
- [Research execution and monitoring protocol](Misc/docs/RESEARCH_FOLLOWUP_20261129.md)
- [Camera recording and pairing report](Models/results/processed/camera_session_20261129/REPORT.md)
- [Conference research draft PDF](Submission/Paper/drafts/CONFERENCE_PAPER_DRAFT_20261129.pdf)
- [Editable conference draft](Submission/Paper/drafts/CONFERENCE_PAPER_DRAFT_20261129.docx)
- [Updated review slides](Submission/Presentations/EMCH585_PROGRESS_REVIEW_20261129.pptx)
- [Claim review](Misc/docs/CLAIM_REVIEW_20261129.md) and [targeted validation](Misc/docs/VALIDATION_20261129.md)

Live local progress is in `TODO/RESEARCH_QUEUE_STATUS.json`. Published-baseline
compatibility checks remain distinct from full reproduction, and varied camera
scenes, human labels, submission requirements and an available external meter
still require input or equipment.
