**Historical rc0 queue. Current work resumed under rc2:** [live progress](../rc2-20261112/STATUS.md).

# Resumed pre-RL study

State: **stopped_on_error**. Stage: gemm.

| Task | Complete | Interrupted | First correct | Graded |
|---|---:|---:|---:|---:|
| gemm | 11/20 | 1 | 11 | 9 |
| attention | 0/20 | 0 | 0 | 0 |

Compaction arms completed: 0/6.

Checked UTC: 2026-11-12T02:38:46.912233+00:00.
Latest generation: fresh/gemm/seed-417/optimize/inference/generation-042.json.

November 11 recovery: the private Docker service is supervised in tmux. GEMM 405 reached first correctness but its optimization was interrupted by sandbox loss; it remains ungraded and is not counted as a completed optimization. Seed 406 had no model generation before its failed startup and resumes with the same seed. See [recovery evidence](recovery-20261111/README.md).

This report is refreshed locally once per minute. No automatic chat notification.
Old-runtime results remain in the November 3 cohort. No RL training is running.
