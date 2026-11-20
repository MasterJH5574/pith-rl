# Docker outage recovery — November 11, 2026

The private Docker daemon disappeared during GEMM 405 optimization. Qwen had
already produced a correct public-factory kernel in 6,363 generated tokens, with
a median latency of 0.00914592 ms. The old controller then passed Docker connection
errors back as tool observations: 57 saved command logs contain the connection
failure. The optimization exhausted its turns, and seed 406 failed during sandbox
startup. This was an infrastructure interruption, not a numerical kernel failure.

The daemon had been launched through a transient agent tool session, unlike the
detached experiment queue. Its precise exit cause is not established by the saved
logs. The service lifetime and error handling both needed repair.

## Repair and validation

- The owned private daemon now runs under a detached tmux supervisor with an
  exclusive process lock. It restarts on exit. A deliberate shutdown restored
  service in **8.04 seconds**, and a fresh sandbox worked afterward. No rollout
  was running during this test. [Fault-injection evidence](fault-injection.json)
- Failed commands and artifact reads now verify container health outside the
  model-controlled shell. Lost sandboxes raise an infrastructure exception and
  stop generation immediately. Ordinary command failures remain model feedback.
  CPU evaluation startup failures also stop the episode instead of consuming
  repair turns. [Exact controller changes](controller-changes.patch)
- The group runner now archives the actual workspace at first correctness,
  before starting optimization. A real save/restore round trip passed.
- **81 tests passed**, including eight new infrastructure regressions and five
  existing resume tests. Early test-discovery invocation errors are retained in
  separate logs; the explicit module invocation passed. [Test output](controller-tests.log)
- One independent recheck of 405's exact verified source passed CPU safety and
  **all nine GPU numerical cases** after daemon recovery. This validates the
  repaired evaluation path; it is not a replacement terminal score for 405.
  [Recheck output](recheck.log) · [Full report](gpu-recheck.json)

## Resumption and evidence preservation

The queue resumed at **15:55 UTC (10:55 am ET)** on November 11, using idle physical
GPU `GPU-f8a4f1df-8b46-4cbf-3244-a33b90e06aa9`. The active code snapshot is
`../checkout-recovery-20261111`; the original `../checkout` is unchanged. Only
sandbox error handling and first-correct workspace saving changed. The recorded
cohort manifest matches exactly: model, prompt, sampling, image, budgets and reward
are unchanged. [Manifest check](spec-check.json) · [Code hashes](checkout-sha256.json)

Seed 406's failed startup had no model generation. Its directory is preserved in
[the startup archive](seed-406-startup-attempt/infrastructure-error.json), and the
same seed resumes. Seed 405's original outcome and trace are untouched, with a
separate [interruption annotation](../fresh/gemm/seed-405/interruption.json).
Its missing workspace checkpoint prevents an exact optimization continuation;
it remains ungraded, and full-group normalization remains withheld. It is not
silently replaced by another sibling or treated as an ordinary completed run.

The original plan continues: remaining GEMM siblings, three matched compact/full
continuation pairs, then the separate attention group. No RL integration or
probability-replay study is started. [Live progress](../STATUS.md)

The daemon supervisor, queue and one-minute monitor use tmux sessions
`tirx-docker-supervisor`, `tirx-rc0-queue`, and `tirx-rc0-monitor`. They outlive the
agent tool session, but do not automatically restart after a host reboot. Saved
runtime and evidence remain on permanent disk. The supervisor restores service;
it does not pretend a lost in-memory workspace survived an outage.
