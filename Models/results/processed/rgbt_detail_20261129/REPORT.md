# Higher detail RGBT Tiny development comparison

Larger inputs and overlapping tiles do not improve overall accuracy for the
current seven-class checkpoint. Fixed 640 remains the development reference.
These four outcomes are retained, including negative results.

| Action | Seven-class AP % | Pedestrian AP % | Pedestrian recall at 0.25 % | Mean service ms | p95 service ms |
|---|---:|---:|---:|---:|---:|
| Fixed 640 | 15.511 | 0.372 | 1.046 | 9.34 | 10.19 |
| Fixed 960 | 12.020 | 0.644 | 2.620 | 9.09 | 9.98 |
| Fixed 1280 | 3.555 | 0.161 | 0.616 | 10.37 | 11.50 |
| Four overlapping tiles at 640 | 6.228 | 0.121 | 1.251 | 25.43 | 27.33 |

The exact mean costs and all per-class metrics are in `summary.json`. This
comparison uses the same frozen checkpoint and all 4,419 validation pairs. It
does not open the fresh holdout, fit a model, or tune thresholds. The new fixed 640
AP reproduces the previous score exactly. Timing changes between the two
single-pass studies are not interpreted as a performance improvement.

The tile action uses four 384×320 overlapping native crops, each inferred at 640.
It rejects detection centers within 32 pixels of internal tile boundaries, then
merges with class-aware NMS at IoU 0.5 and retains 300 outputs. Crop/merge, input
decoding, transfer and synchronization are included in service. Fixed inputs use
the existing native-coordinate inference adapter. COCO maxDets remains 100 per
class; recall uses pedestrian ID 3, IoU 0.5 and confidence 0.25.

All actions received ten warmups on a training frame before shuffled validation
execution. One run per action gives no repeat-run uncertainty or stable-tail
claim. The four-tile p95 exceeds the declared 25 ms budget. GPU NVML energy excludes
CPU/host energy. Enlarging the image changes the model's operating scale; these
results do not isolate the cause of its losses.

The next queued study compares a stock continuation and a stride-four P2 warm
start, each with a twelve-epoch/45-minute cap. It preserves the grouped
train/validation/holdout partition and checks the transferred stem and class
head. The fresh holdout remains sealed.

`run_source/evaluate_rgbt_detail.py` preserves the exact entry-point version used
for these four cases, matching the plan hash. The current entry point additionally
supports selecting an explicit action list for later refinement evaluations.
Full predictions/costs remain on the workstation under
`/mnt/12TB_Drive/whisenaj/EMCH585_training/research_followup_20261129/detail`.
