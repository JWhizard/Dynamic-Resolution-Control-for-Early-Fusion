# Data

This folder holds the small result tables behind every figure and headline number in the
report and slides. The datasets and raw experiment artifacts are too large for Git, so they
are linked below instead of stored here.

## What is in this folder

| File | Contents | Built from |
|---|---|---|
| `m3fd_heldout.csv` | COCO AP, AP50 and AP-small of the three detectors on the 419-pair M3FD test split | `results/processed/heldout_families_20261116/` |
| `kaist_policies.csv` | Person AP, drops, service time and energy for every fixed/adaptive policy on six KAIST sequences (all/day/night) | `results/processed/kaist_long_video_20261118/analysis_20261119/` |
| `rgbt_tiny_transfer.csv` | Shared-class (bus, car, person) AP of frozen models on M3FD vs RGBT-Tiny | `results/processed/rgbt_tiny_comparison_20261123/` |
| `rgbt_tiny_scale.csv` | Share of objects smaller than 16×16 and 32×32 px in each dataset | `results/processed/rgbt_tiny_comparison_20261123/` |
| `rgbt_tiny_detail.csv` | Target-trained YOLO26n AP, pedestrian recall and latency at 640/960/1280 px and 4 tiles | `results/processed/rgbt_detail_20261129/` |
| `platform_cost.csv` | Matched-input service time and energy, Jetson AGX Orin vs RTX 6000 Ada | `results/processed/platform_comparison_20261123/` |
| `contention.csv` | Service time, p95 and AP in the contention window under quiet/CPU/GPU load | `results/processed/contention_20261129/` |
| `camera_replay.csv` | Service time, p95, skipped arrivals and energy for replays of the M364C recording | `results/processed/camera_replays_20261129/` |
| `rgbt_tiny_pedestrian.csv` | Pedestrian matches, false positives, recall and precision vs confidence (fixed 640) | `results/processed/rgbt_tiny_diagnostics_20261129/` |
| `rgbt_refinement.csv` | Original/stock/P2 fixed640 validation AP, per-class AP, pedestrian recall and scoped costs | `results/processed/rgbt_refinement_20261129/` |
| `rgbt_controller_development.csv` | All eight validation cases, including three probe periods, no-probe and random | `results/processed/reliability_development_20261129/` |
| `rgbt_final_holdout.csv` | Six frozen cases on 4,294 fresh holdout pairs, same selected detector | `results/processed/final_holdout_20261129/` |
| `controller_traces/*.csv` | Per-frame chosen resolution, service time, thread count and labeled/detected people for two full KAIST runs (YOLO26n guarded, RetinaNet AIMD) | raw KAIST run files, via `src/reproduce/export_paper_media.py` |
| `figures/` | Plots of the tables above, written by `python result.py` | — |

The paper's example frames (`paper/figures/*.jpg` with boxes in `paper/figures/samples.json`) are
also exported by `src/reproduce/export_paper_media.py`, which is the only step that needs the raw
artifact archive.

Percentages are stored with six decimals. Each study folder under `results/processed/` has a
`REPORT.md` that explains the protocol, the metrics and the caveats behind its numbers.

Rebuild and check everything with:

```bash
python run.py          # rebuild these tables, check headline numbers, plot figures
python result.py       # plot only
```

## Datasets (download from the original sources)

| Dataset | Use in this project | Source | License |
|---|---|---|---|
| M3FD | Training and held-out test (4,200 RGB/thermal pairs) | https://github.com/JinyuanLiu-CV/TarDAL | See source |
| KAIST Multispectral Pedestrian | Frozen transfer, six full day/night sequences | https://github.com/SoonminHwang/rgbt-ped-detection | CC BY-NC-SA 4.0 |
| RGBT-Tiny | Frozen transfer and target training | https://github.com/XinyiYing/RGBT-Tiny | See source |

Preparation scripts: `prepare_m3fd_fourchannel.py`, `experiments/prepare_kaist_video.py`,
`experiments/prepare_rgbt_training.py`. The exact splits used are in `splits/`.

## Raw experiment artifacts (about 37 GB)

Per-frame predictions, timings, power-rail samples, TensorRT engines, logs and the M364C
camera recording.

**Download link:** _not yet published_ (add the hosting link here once the archive is uploaded)

Each study's `raw_index.json` under `results/processed/` lists the artifact files and their
hashes, so a downloaded copy can be checked against the summaries in this repository.

The November 29 final holdout has a create-only protocol/freeze and output SHA-256
manifest, plus paired uncertainty over ten conservative capture groups. Its raw
archive is private/local; the completed evaluator must not be rerun as a routine
reproduction step. `python run.py export` rebuilds its small table from the committed
summary without accessing holdout images or labels. Camera frames and empty human
review templates are never distributed as verified ground truth.
