# Published baseline reproduction status

The implemented feedback/guarded policies are local diagnostic controls. They
must not be relabeled AdaScale, ApproxDet, or Chanakya.

Verified source snapshots downloaded November 13, 2026:

- [Chanakya upstream](https://github.com/microsoft/Chanakya), commit
  `fbb121697f944a5ce5a4edeceba5ce88ae76fc09`, local source at
  `/media/imsel/4TBSSD/EMCH585_Artifacts/baselines/Chanakya`.
  Its supplied environment pins Python 3.7 and older dependencies; inspect and
  isolate its environment rather than replacing the working Jetson stack.
- [ApproxDet upstream](https://github.com/purdue-dcsl/ApproxDet), commit
  `d3c745a8d70a35dddcab0d6f4173a51c682d043a`, local source at
  `/media/imsel/4TBSSD/EMCH585_Artifacts/baselines/ApproxDet`.
  Its published setup targets TX2, TensorFlow 1.14 and old NumPy. It explicitly
  requires device-specific profiling/modeling for another platform.
- [AdaScale paper](https://proceedings.mlsys.org/paper_files/paper/2019/hash/b3ac5aacb06c91fda1af776a677100ab-Abstract.html)
  remains a candidate content-adaptive comparison. Do not substitute a similarly
  named OOD/classification repository for the video-detection method.

Original-case reproduction remains incomplete. Workstation authentication and
three-family GPU training/evaluation are complete. CPU compatibility checks are
recorded below; original-case data, compatible full GPU/tracking execution and
comparable multimodal integration remain open.

November 23 progress: the upstream ApproxDet model bundle was downloaded and
its seven regular model assets extracted into a separate artifact directory.
The archive SHA-256 and member inventory are in
`results/processed/baseline_preparation_20261123/status.json`. This is asset
preparation, not a successful baseline execution. The upstream contention
cleanup uses pattern-wide `pkill`; replace it with cleanup restricted to owned
processes before execution on shared hardware. Original ImageNet-VID case data,
compatible runtime validation and reprofiled multimodal integration remain open.

## November 29 compatibility checks

- An isolated workstation CPU environment runs the original ApproxDet graph at
  three proposal/scale settings and loads its original scheduler/profile assets.
  Versions are Python 3.7.12, TensorFlow 1.15.5, NumPy 1.16.4, scikit-learn 0.21.3
  and OpenCV 4.1.1. This compatibility environment differs from the original
  TensorFlow 1.14 TX2 deployment and is not a mobile performance reproduction.
- The supplied ImageNet-VID case archive could not be retrieved on November 29.
  Its download failure is retained in the artifact directory. The user confirmed
  no existing copy/access is available. Original-case execution is blocked by
  missing data. The compatibility input is a project validation RGB frame, with
  no original-case accuracy claim.
- The isolated source copy now replaces pattern-wide cleanup with an owned-child
  implementation. The original file and pinned source remain preserved. No
  upstream GPU contention worker has been launched on the shared workstation.
- Chanakya's unmodified policy constructor/action API passes a CPU check with
  three synthetic states and a random network. Captum 0.7.0 is isolated in a
  separate dependency directory. No trained policy checkpoint is bundled in the
  preserved source; original-case data, detector/tracker assets, trained policy
  and comparable hardware profiles remain necessary.

Evidence: `results/processed/approxdet_compatibility_20261129/status.json` and
`results/processed/chanakya_compatibility_20261129/status.json`.

## Remaining execution steps

The compatibility checks do not complete these steps:

1. Inspect each upstream license, model/data assets and environment. Reproduce
   an original provided case before porting it to the multimodal detector.
2. Keep an isolated, pinned workstation environment for older dependencies.
   Verify compatibility on the actual available GPU/driver rather than assuming
   the original TX2 CUDA/TensorFlow instructions work on RTX/Ada hardware.
3. Document any restricted action space or detector/interface replacement.
   Distinguish a policy adaptation from reproduction of the complete system.
4. Fit performance models and learned policies on train/validation data only.
   Account for probing/profiling, tracking, policy evaluation, memory and switches.
5. Use the same registered inputs, declared class subset, splits, arrival trace,
   detector weights and deployment budget wherever a comparison permits them.
   Report incompatibilities instead of quietly granting unequal capabilities.
6. Evaluate latency/energy and causal streaming accuracy on held-out sequences.
   Include fixed frontiers and negative/tied results with run/sequence uncertainty.

Prepared additional-family training entry point:

```bash
python -m experiments.train_families --family fasterrcnn \
  --device cuda:AVAILABLE_GPU --data-root /path/to/M3FD_Detection \
  --output /new/run/path --epochs 100 --max-hours 2
python -m experiments.train_families --family retinanet \
  --device cuda:AVAILABLE_GPU --data-root /path/to/M3FD_Detection \
  --output /different/new/run/path --epochs 100 --max-hours 2
```

Replace `AVAILABLE_GPU` after inspecting workstation utilization. These commands
must run on the authorized workstation. The entry point rejects CPU training.
The recipes use the existing grouped M3FD split, preserve B,G,R,IR channel order,
reserve model label zero and map the six project classes to 1–6. Validation AP
selects `best.pt`; test images are not loaded. The time limit is checked between
batches; a final validation pass can extend elapsed time. These recipes ran on
the workstation: Faster R-CNN completed 62 full epochs plus a partial epoch 63,
and RetinaNet completed 60 full epochs. Frozen validation-best checkpoints were
evaluated on M3FD and KAIST; RGBT-Tiny transfer was added November 23. Training
budgets remain unmatched to the YOLO recipe. A trained checkpoint uses the common experiment adapter
`--adapter experiments.detector_families:create --weights best.pt --device cuda:N`.
