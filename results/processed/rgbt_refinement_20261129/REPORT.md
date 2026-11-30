# Bounded detector refinement: validation only

All three checkpoints have four input channels, seven classes and verified hashes. Original/stock strides are 8/16/32; P2 strides are 4/8/16/32. Exact scoring covers the same 4,419 validation pairs; split and source audits are saved in the final protocol. Original timing below comes from the subsequent controller-development fixed640 case; the other timings come from their exact-scoring runs. These are separate single-run measurements.

| Checkpoint | AP % | AP-small % | Pedestrian recall % | Mean ms | p95 ms | NVML GPU J/frame |
|---|---:|---:|---:|---:|---:|---:|
| original | 15.511 | 16.569 | 1.046 | 9.04 | 10.06 | 0.873 |
| stock | 15.286 | 16.306 | 0.939 | 9.30 | 10.13 | 0.825 |
| p2 | 6.458 | 6.818 | 0.909 | 10.37 | 11.23 | 1.131 |

The original model wins the frozen highest-fixed640-validation-AP rule. Stock continuation and P2 do not improve overall AP. Per-class AP is exported in metrics.csv. Both refinement arms use exploratory seed42, a 12-epoch/45-minute optimization cap and validation checkpoint selection; architecture-only causal conclusions are unsupported. Stock stopped after eight optimization epochs; the completion-report failure was mechanically recovered without retraining. P2 training and exact scoring finished successfully.

Service includes native decoding, transfer and inference; warmup/scoring are excluded. NVML measures GPU-device energy, omitting CPU/host energy. Raw checkpoint/training/preflight evidence remains outside Git at `/media/imsel/4TBSSD/EMCH585_Artifacts/research_followup_20261129`.
