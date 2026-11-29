# Failure Modes of Resolution Control for RGB Thermal Object Detection

Research draft, November 29, 2026. Venue, authorship, submission format and final
experimental claims remain to be confirmed. New controller results and fresh
holdout evaluation are pending.

## Abstract

Adaptive input resolution can reduce detection cost, but its usefulness depends
on both the detector and the workload. We examine these dependencies in a
four-channel RGB–thermal detection system with YOLO26n, Faster R-CNN and RetinaNet.
Frozen source-trained models transfer poorly from M3FD to a shared-class
RGBT-Tiny evaluation. A separate target-trained YOLO26n reaches 15.51% seven-class
COCO AP on a grouped development partition, yet pedestrian recall is only 1.05%
at confidence 0.25. Lowering confidence to 0.001 increases recall to 15.93% while
producing 54,190 false positives. Performance differs sharply across capture
groups, and increasing input resolution does not consistently improve accuracy.
The existing adaptive controls show no clear advantage over the strongest fixed
reference in this workload. These results motivate a study of failure detection
and budget-aware probing, evaluated against fixed policies and transparent cost
accounting. Current findings are developmental; a reserved group-disjoint holdout
will support confirmation after the method and protocol are frozen.

## Introduction

RGB–thermal fusion offers complementary appearance and thermal inputs, while
resolution control adjusts their inference cost. A controller that uses previous
detections as scene feedback can receive an incomplete view of the scene when
small targets are missed or assigned low confidence. Low detection counts can
then resemble genuinely empty scenes. Establishing this failure mechanism
requires more than showing weak detector accuracy: the controller must be tested
with feedback/probing ablations and the strongest comparable fixed alternatives.

The research questions are: how do detector errors change across datasets and
capture groups; when does a resource budget create a useful resolution tradeoff;
and can periodic probing reduce missed-target feedback failures at a measured
cost? The implemented evaluation system preserves model/input hashes, common
native-coordinate scoring, causal streaming alignment where arrival times exist,
and explicit separation of profiling, service and energy scopes.

The evidence currently supports an empirical study of these dependencies. A
novel-controller contribution requires the additional validation, ablations and
untouched-data evaluation now planned; novelty and superiority are not assumed.

## Related work

[AdaScale](https://proceedings.mlsys.org/paper_files/paper/2019/hash/b3ac5aacb06c91fda1af776a677100ab-Abstract.html)
studies adaptive image scaling for video detection, including cases where a
smaller scale improves accuracy.
[ApproxDet](https://arxiv.org/abs/2010.10754) combines adjustable detection and
tracking branches with content/contention models and latency-constrained
scheduling. [Chanakya](https://proceedings.neurips.cc/paper_files/paper/2023/hash/ae2d574d2c309f3a45880e4460efd176-Abstract-Conference.html)
learns runtime decisions from content and system context using a streaming
perception objective. These systems establish the relevance of joint content
and resource adaptation. The question here concerns its behavior when detector
feedback is unreliable on very small multimodal targets.

[RGBT-Tiny](https://arxiv.org/abs/2406.14482) provides paired visible/thermal
annotations for seven target classes and emphasizes very small objects. Our
scores use COCO IoU AP; they are not interchangeable with the release's SAFit
metric or its reported benchmark numbers.

## Data and experimental protocol

M3FD supplies 4,200 paired images with a grouped 2,940/841/419 split. Three frozen
source-trained detector families consume B,G,R,IR. Their training recipes and
budgets differ, so comparisons describe these checkpoints rather than controlled
architecture superiority. A separate KAIST study uses six selected full day/night
sequences with 16,873 unique pairs, nominal 20 Hz arrivals, skipped-input counting
and latest-completed-box causal scoring. Previously viewed prefixes make that
study exploratory transfer evidence.

The local RGBT-Tiny release contains 46,701 pairs: 34,111 official training and
12,590 official test pairs. Frozen transfer uses bus, car and person on both
datasets, preserving original native annotations. The already examined official
test is not treated as untouched confirmation data.

Target training uses conservative recording-prefix groups from the official
training partition. Prefixes shared with the old official test and exact decoded
pair overlaps are quarantined; exact duplicate candidate groups are merged.
The resulting partitions contain 20,218 training pairs in 46 groups, 4,419
validation pairs in ten groups, and 4,294 reserved holdout pairs in ten groups.
Another 5,180 training pairs are excluded. These rules do not prove geographic or
weather independence.

The first target model fine-tunes the source YOLO26n into a seven-class detector.
It uses seed 42, multi-scale 480/544/576/640 training, batch 16 and validation
checkpoint selection. Training stops after 29 epochs; epoch 9 provides the best
checkpoint. The development comparison scores five fixed sizes and four local
adaptive controls. No target holdout image or annotation is used for this
diagnostic analysis or method selection.

COCO AP uses IoU 0.50:0.95 and maxDets 100. Pedestrian recall uses IoU 0.5 and
confidence 0.25. Exact native-coordinate scoring independently reproduces the
saved AP, AP50 and pedestrian recall. Offline service includes decoding,
transfer, inference and policy updates. It is distinct from real-time delivery
or output age. NVML measures GPU-device energy; Jetson named rails include host
and background load, so their energy values do not support a direct ratio.

## Results

### Frozen transfer

| Frozen model | M3FD shared-class AP % | RGBT-Tiny shared-class AP % |
|---|---:|---:|
| YOLO26n | 54.730 | 0.095 |
| Faster R-CNN | 51.904 | 0.114 |
| RetinaNet | 43.793 | 0.013 |

These fixed576 evaluations share the bus/car/person mapping. In their shared
labels, 80.26% of RGBT-Tiny boxes have area below 16² native pixels, compared with
8.25% in M3FD. Object scale, viewpoint, scene content and annotation conventions
change together; the transfer gap cannot be assigned to object size alone.

### Target training does not resolve pedestrian failures

At fixed640, seven-class development AP is 15.511%. Bus AP is 53.669%, car AP
19.952%, pedestrian AP 0.372%, and drone AP 0.125%. These seven-class validation
scores must not be directly compared as gains over three-class frozen test AP.

Of 10,229 pedestrian labels, 107 match at confidence 0.25, with 338 false
positives. At confidence 0.001 there are 1,629 matches and 54,190 false positives.
Increasing evaluator maxDets from 100 to 300 raises low-threshold recall only to
16.79% and leaves recall at confidence 0.25 unchanged. Native boundary clipping
affects 105 pedestrian labels, too few to explain the overall miss rate.

The median validation pedestrian box is 7×10 pixels. All pedestrian boxes have
area below 16², but recall does not simply improve with area within this narrow
range. The largest pedestrian sequence contains 6,521 labels and has zero matches
at confidence 0.25; only 50 match at confidence 0.001. Two other pedestrian
sequences reach 45.40% and 41.72% recall at the lower threshold. Capture differences
therefore deserve investigation alongside scale and localization.

![Pedestrian confidence tradeoff at IoU 0.5 and maxDets 100](figures_20261129/pedestrian_confidence.png)

### Existing controls and higher detail

The frozen sequence controller scores 14.847% AP, compared with 15.511% for
fixed640. Deadline and AIMD score approximately the same as fixed640 and select
640 on more than 99% of frames. All five original fixed settings meet the 25 ms
p95 budget in this development workload. One shuffled run per policy does not
establish latency or energy superiority.

A further predeclared comparison holds the checkpoint and validation images
fixed while changing the inference action:

| Action | AP % | Pedestrian recall at 0.25 % | p95 service ms |
|---|---:|---:|---:|
| Fixed640 | 15.511 | 1.046 | 10.19 |
| Fixed960 | 12.020 | 2.620 | 9.98 |
| Fixed1280 | 3.555 | 0.616 | 11.50 |
| Four overlapping tiles at640 | 6.228 | 1.251 | 27.33 |

Upsampling and tiling do not provide a general accuracy improvement for this
checkpoint. Fixed640 reproduces its earlier AP exactly; its changed timing is
another reason to retain the single-run cost limitation. The results motivate a
bounded detector-refinement comparison rather than assuming that larger inputs
are a safe fallback.

## Controller development and resource tests

The probing prototype requests a higher-detail action periodically, after a run
of empty pedestrian feedback, or after sufficient current-frame pixel change.
It checks measured cost estimates against a budget, records unserved probes and
resets state at sequence boundaries. Probes replace the normal inference action
for that frame; their inference and feature costs remain in service time.
Tests verify periodic behavior, empty-feedback recovery attempts, budget
infeasibility and the no-probing ablation. Effectiveness remains unmeasured.

The queued detector study compares a stock continuation and a stride-four P2
candidate from the same seven-class checkpoint, each capped at 12 epochs or
45 minutes. A subsequent development-only study selects the detector by fixed640
validation AP and compares three probe intervals, fixed alternatives, a
no-probing ablation and random actions matching the selected validation action
mix. Distribution matching does not guarantee measured cost matching.

A separate 54-case M3FD validation block measures actual CPU and GPU workloads
across all three source detector families, with three fresh processes per
condition; contention is active only in the middle third of the 841 frames.
Two busy CPU processes left middle-third service essentially unchanged
(fixed576: 45.3→45.5 ms for YOLO26n, 49.7→49.7 ms for Faster R-CNN and
51.1→51.2 ms for RetinaNet). An owned GPU matrix workload raised it to 48.6,
63.4 and 68.0 ms respectively, so the two heavier families slowed by 28–33%
while YOLO26n slowed by 7%. Service includes native image decoding and was
45–51 ms even without contention, so the frozen 25 ms budget was exceeded on
every middle-third frame. Under that infeasible budget the guarded control
selected its smallest action almost throughout, lowering middle-third AP by
1.13 (YOLO26n), 1.39 (Faster R-CNN) and 2.51 (RetinaNet) points relative to
fixed576. Its middle-third service saving was at most 0.6 ms without contention
and 2.4 ms under GPU contention, and YOLO26n was slightly slower. A budget-aware controller therefore needs
a feasible budget and a cost model covering the whole pipeline, not only
inference. GPU energy in this block includes the contender and is not isolated
detector energy. The original 162-case KAIST block uses a 4→1→4
preprocessing-thread trace, which is a different intervention.
[Contention report](../../results/processed/contention_20261129/REPORT.md).

## Camera study and limits of current evidence

A new ten-minute M364C recording contains 2,725 RGB and 2,737 thermal PNGs. All
saved timestamps are identified as hardware-derived. Independent five-FPS save
gating retains only 1,048 unique pairs within 50 ms, spanning 600.14 seconds.
Timestamp proximity does not prove synchronized exposure; applying the existing
calibration does not prove correct registration. This capture provides timing
and replay inputs, without human ground truth or independent environment coverage.

Twelve fresh-process replays of the 1,048 retained pairs ran on the Jetson at
fixed576: three offline runs per detector family and three wall-clock YOLO26n
runs at the recorded arrival times. Offline mean service was 34.3 ms for
YOLO26n, 76.5 ms for RetinaNet and 108.3 ms for Faster R-CNN (mean run p95
43.3, 86.3 and 121.2 ms), with named-rail host energy of 0.68, 2.59 and 3.66 J
per processed frame. The wall-clock YOLO26n replays skipped no arrivals, with
43.2 ms mean service and 54.4 ms mean run p95. Their 10.2 J per frame includes
idle waiting between sparse arrivals and is not comparable with offline energy.
All runs reuse one scene, so they support no stable-p99 or accuracy claim.
[Camera replay report](../../results/processed/camera_replays_20261129/REPORT.md).

Current findings do not establish a universal adaptive advantage, detector
state-of-the-art performance, stable tail latency, or faithful end-to-end
ApproxDet/Chanakya reproduction. The original ApproxDet graph and scheduler pass
an isolated CPU compatibility check; its supplied case archive could not be
retrieved. Its original TX2 performance models are not workstation profiles.
Human-checked camera labels, diverse captures, complete published-baseline
comparisons and the reserved final holdout remain necessary for stronger claims.

## Code, data and AI assistance

Code, result tables and figures:
[github.com/JWhizard/Dynamic-Resolution-Control-for-Early-Fusion](https://github.com/JWhizard/Dynamic-Resolution-Control-for-Early-Fusion).
`python run.py` rebuilds the result tables from the saved study summaries, checks
the headline numbers in this paper and plots the figures; dataset and raw-artifact
links are in `data/README.md`.

OpenAI Codex and Anthropic Claude were used as coding assistants: writing and
refactoring experiment, evaluation and plotting code, running and monitoring
experiment queues, and drafting documentation. Every reported number comes from
logged measurements on the project hardware.

## Evidence

- [Development failure analysis](../../results/processed/rgbt_tiny_diagnostics_20261129/REPORT.md)
- [Higher-detail comparison](../../results/processed/rgbt_detail_20261129/REPORT.md)
- [Target training protocol](../RGBT_TINY_TRAINING_PROTOCOL.md)
- [Research follow-up protocol](../RESEARCH_FOLLOWUP_20261129.md)
- [Current project checklist](../EMCH585_PROJECT_TODO.txt)

The final manuscript should integrate completed resource, refinement and probing
results, then add the single frozen holdout evaluation. Instructor/venue
requirements, author details and final claim review precede submission.
