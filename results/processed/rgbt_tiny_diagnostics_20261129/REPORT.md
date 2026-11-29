# RGBT Tiny development failure analysis

The target-trained YOLO26n still misses most pedestrians, even at fixed 640.
Low confidence contributes, but reducing the confidence threshold alone produces
many false positives and leaves most labeled pedestrians unmatched. Performance
also varies sharply between recording groups. The next experiment should improve
the detector and establish a useful resource constraint before fitting a controller
that depends on reliable detection feedback.

This analysis uses the 4,419 validation pairs and saved predictions from the
November 23 training study. The 4,294-pair fresh holdout remains unopened. All AP
values below are percentages, computed with native-coordinate pycocotools.

## Training and evaluation checks

Training completed 29 epochs in approximately 47 minutes. Validation fitness
peaked at epoch 9 at 16.192% mAP50–95; the last epoch scored 12.831%, despite
training box loss falling from 2.755 to 1.746. Early stopping retained the better
checkpoint. This pattern is consistent with limited generalization; the study
does not isolate whether optimization, capacity or capture differences caused it.

The selected checkpoint SHA-256 matches its saved record. It has four input
channels, the expected seven-class ordering and detection strides 8/16/32.
Independent scoring reproduces the saved fixed-640 AP, AP50 and pedestrian recall
exactly. Prediction coordinates and scores are finite, and class IDs are valid.
The target pedestrian ID is 3; source-controller feedback remapping does not alter
the predictions used for scoring.

Of 45,249 validation boxes, 221 extend outside the image; 105 are pedestrians.
Training and Ultralytics validation use clipped boxes, while this evaluation
retains original geometry. Those 105 boxes are only 1.03% of pedestrian labels,
so boundary clipping cannot explain the overall 98.95% miss rate at confidence
0.25. Native annotation area equals box width times height. Selected RGB/thermal
example files match the manifest hashes. These checks do not replace a complete
human annotation or registration audit.

## Class results

All rows use fixed 640. Precision and recall use IoU 0.5, confidence 0.25 and
COCO maxDets 100 per image and class.

| Class | Training boxes | Validation boxes | AP50–95 % | AP50 % | Recall % |
|---|---:|---:|---:|---:|---:|
| Ship | 16,630 | 2,660 | 25.554 | 45.768 | 44.89 |
| Car | 124,100 | 24,469 | 19.952 | 45.589 | 42.83 |
| Cyclist | 29,851 | 4,709 | 2.130 | 7.943 | 5.90 |
| Pedestrian | 75,039 | 10,229 | 0.372 | 1.709 | 1.05 |
| Bus | 8,046 | 541 | 53.669 | 78.989 | 70.61 |
| Drone | 6,106 | 450 | 0.125 | 0.391 | 0.00 |
| Plane | 8,182 | 2,191 | 6.777 | 18.789 | 21.86 |

The seven-class mean AP is 15.511%. Pedestrians are not scarce in the training
labels: they occur in 5,714 frames across 19 groups. Nevertheless, the validation
pedestrian labels come from only three groups. Frame and box counts therefore
overstate the amount of independent capture evidence. Drone validation covers
just one group.

![Class accuracy, confidence sensitivity and policy costs](diagnostics.png)

## Confidence does not explain all missed pedestrians

At the original confidence threshold, the model matches 107 of 10,229 pedestrian
labels and produces 338 false positives. Lower thresholds recover more matches
but rapidly reduce precision.

| Confidence | True positives | False positives | Recall % | Precision % |
|---|---:|---:|---:|---:|
| 0.25 | 107 | 338 | 1.05 | 24.04 |
| 0.10 | 331 | 1,954 | 3.24 | 14.49 |
| 0.05 | 544 | 4,685 | 5.32 | 10.40 |
| 0.01 | 1,100 | 23,917 | 10.75 | 4.40 |
| 0.001 | 1,629 | 54,190 | 15.93 | 2.92 |

The sweep uses the existing predictions, whose detector confidence floor is
strictly greater than 0.001. It does not select a replacement threshold. Duplicate
detections count as false positives; matching remains one to one.

A separate best-overlap diagnostic explains where to inspect the failures. The
rows below are mutually exclusive descriptions of saved boxes, not experimentally
identified causes or estimates of how many objects a new method could recover.

| Pedestrian label outcome at fixed 640 | Labels |
|---|---:|
| Matched at confidence 0.25 | 107 |
| Correct-class overlap at IoU ≥0.5 only below confidence 0.25 | 1,612 |
| High-confidence overlap exists but loses one-to-one matching | 1 |
| IoU ≥0.5 overlap exists only with another predicted class | 799 |
| Best pedestrian overlap is IoU 0.1 to below 0.5 | 1,016 |
| No saved pedestrian box reaches IoU 0.1 | 6,694 |

Best-overlap candidates can compete for the same label or detection and can lie
outside the first 100 predictions per class. The 1,612 candidate overlaps should
therefore not be read as 1,612 additional true positives.

The evaluator's per-class candidate limit has little effect on this conclusion.
There are more than 100 saved pedestrian predictions in 387 frames. Increasing
maxDets from 100 to 300, with all other saved predictions unchanged, raises recall
at confidence 0.001 from 15.93% to 16.79%, while false positives rise to 64,783.
Recall at confidence 0.25 is unchanged. The detector itself emits at most 300
candidates across classes, and 400 frames reach that limit; recovering anything
beyond that detector output would require new inference. Standard reported
scores retain maxDets 100.

## Tiny boxes and capture differences

The median pedestrian width and height are 7 and 10 native pixels in validation,
and 5 and 9 pixels in training. Every pedestrian label in both partitions has
area below 16² pixels. At input 320, a typical validation pedestrian shrinks to
approximately 3.5 by 5 pixels. This makes localization and feature resolution
plausible bottlenecks, but size alone does not explain the results. COCO AP-small
uses the much broader area range below 32² pixels; its aggregate value is not a
substitute for inspecting these tiny pedestrian labels separately.

At fixed 640 and confidence 0.25, recall is 2.39% for pedestrian area below 8²
pixels and 0.034% for areas from 8² to below 16². Larger boxes do worse in this
sample, so a simple size-only explanation would be misleading. Size, background,
viewpoint and recording group are confounded.

| Pedestrian sequence | Frames | Pedestrian labels | Matches at 0.25 | Recall at 0.25 % | Recall at 0.001 % |
|---|---:|---:|---:|---:|---:|
| DJI_0115_2 | 290 | 870 | 0 | 0.00 | 45.40 |
| DJI_0139_2 | 400 | 2,838 | 107 | 3.77 | 41.72 |
| DJI_0167_1 | 550 | 6,521 | 0 | 0.00 | 0.77 |

The largest pedestrian sequence contributes 63.75% of pedestrian labels and has
no matches at the original threshold. Even at confidence 0.001, only 50 of its
6,521 pedestrian labels match. Low confidence is a much larger part of the
failure in DJI_0115_2 than in DJI_0167_1. Variation also affects other classes:
ship-only DJI_0069_1 scores 55.41% AP, while ship-only DJI_0317_2 scores 0.011%.
Per-sequence AP averages the classes with labels in that sequence; different
class mixtures prevent interpreting every sequence AP difference as a pure
environment effect. Of 4,419 validation frames, 704 have no annotations and remain
in evaluation, where predictions can contribute false positives.

![Pedestrian recall by sequence](pedestrian_sequences.png)

![Selected visible and thermal validation crops](examples.png)

Examples are selected deterministically: one missed pedestrian near the median
missed-label area from each pedestrian sequence, then contrasting matched,
low-confidence and wrong-class-overlap cases. They illustrate the saved results
and are not a random audit of the dataset. The same visible-coordinate box is
overlaid on both modalities for inspection; this is not a registration estimate.

## Resolution and controller results

| Policy | AP50–95 % | Pedestrian recall at 0.25 % | Mean service ms | p95 service ms |
|---|---:|---:|---:|---:|
| Fixed 320 | 4.021 | 0.00 | 7.13 | 8.36 |
| Fixed 480 | 10.088 | 0.14 | 7.00 | 8.07 |
| Fixed 544 | 12.009 | 0.76 | 7.30 | 8.44 |
| Fixed 576 | 14.236 | 0.91 | 7.12 | 9.08 |
| Fixed 640 | 15.511 | 1.05 | 7.07 | 8.37 |
| Sequence | 14.847 | 1.06 | 7.36 | 8.62 |
| Guarded | 14.853 | 1.08 | 7.09 | 8.18 |
| Deadline | 15.513 | 1.05 | 7.17 | 8.37 |
| AIMD | 15.506 | 1.05 | 7.06 | 8.30 |

Fixed 640 is the validation-selected reference. The sequence controller uses 544
on 3,657 of 4,419 frames and loses 0.664 percentage points of AP relative to fixed
640. Deadline and AIMD use 640 on 99.68% and 99.91% of frames respectively, so
their near-identical accuracy mainly reflects choosing the same resolution.

All fixed settings meet the 25 ms p95 budget in this workload. Mean service times
span only 7.00–7.30 ms for the fixed policies and do not consistently decrease
with input size. The runs provide no clear need to reduce resolution on this
workstation under these conditions. One run per policy, shuffled execution order
and no repeated uncertainty estimate do not establish a latency or energy
advantage. The measurements are offline serial service, not camera drop rates or
output age. The existing controls are local baselines, not faithful published
system reproductions.

## Next experiment decisions

1. Keep fixed 640 as the development reference. Retain the predeclared threshold
   for comparisons; do not treat the low-confidence sweep as an accuracy fix.
2. Inspect detector improvements on training and validation only. A controlled
   comparison of a finer feature level, larger inputs or tiled crops is motivated
   by the tiny labels. Compare one change at a time and measure its full cost;
   none has been tested by this analysis. Review the failing capture groups and
   representative labels before starting a large training sweep.
3. Establish a workload where resource constraints actually bind, such as measured
   contention or Jetson deployment, before making an adaptive-efficiency claim.
   The present workstation baseline does not establish that setting.
4. Design probing/fallback logic to detect failure without assuming that low
   pedestrian detections mean an empty scene. Freeze the detector, method,
   thresholds, budgets and baseline selection before unlocking the holdout.

## Reproduction and saved evidence

Run the analysis from the repository with the pinned local environment:

```bash
.venv/bin/python -m experiments.analyze_rgbt_development \
  --artifacts /media/imsel/4TBSSD/EMCH585_Artifacts/rgbt_tiny_yolo_20261123/artifacts \
  --output /path/to/new_diagnostic_directory
```

The output directory must be new. The script opens only training and validation
annotations/manifests and saved development predictions. Input and source hashes
are recorded in `provenance.json`. Compact results, figures, the selected-checkpoint
audit and the original nine-case summary accompany this report. Full per-label
diagnostics and cached example images reside under
`/media/imsel/4TBSSD/EMCH585_Artifacts/rgbt_tiny_diagnostics_20261129_verified`.

Four targeted analysis tests check non-prefix sequence indexing against a fresh
COCO evaluation, one-to-one confidence matching, tiny-box geometry and candidate
cap sensitivity. Together with the four existing training tests, all eight pass.
