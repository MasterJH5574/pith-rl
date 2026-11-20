# rc0 migration and resumed pre-RL study — November 10, 2026

The standalone compiler is built from `v0.1.0-rc0` (`ba2310de3`) on permanent disk.
The harness is PR #41 at `e2a2892e4`, including its rebuilt native frontend.
The kcoral service on port 8901 reports the same compiler/FFI versions; three
selected compiler package files match byte-for-byte. [Build manifest](builds.json)
· [Service identity](judge-metadata.json).

Use `/raid/user_data/ruihangl/pith-rl-runtime/rc0-20261110/activate-tirx.sh` for
local compiler/tools work. Full TVM remains in its separate November 4 environment:
upstream full TVM still pins TIRx `0.1.0a4`, so forcing rc0 into it would violate
its supported dependency contract. The rollout uses standalone rc0 exclusively.

## Validation completed

- 56 upstream native tests passed across race detection, synchronization,
  input shape checking, bounds, and asynchronous publication.
- 17 local checker regression tests passed, including safe shared-memory handoff,
  missing/divergent barriers, actual out-of-bounds accesses, API errors, and
  conservative vectorized-loop normalization. GPU code uses original IR.
- 68 controller/reward/source-boundary tests and five resume tests passed on the final code.
  Together with the checks above, 146 automated tests passed.
- Scalar GEMM, tcgen05 GEMM and attention passed the full CPU-safety-to-GPU pipeline.
  Each GPU suite has nine numerical cases. Four deliberately incorrect GPU
  controls were rejected (transpose, window length, and missing GEMM/attention outputs).
- rc0 removed `Module.time_evaluator`. A shared-stream CUDA-event batch timer now
  replaces it. Calibration uses separate requests, new task version IDs and the
  existing log1p/median-three reward formula. Old results are not relabeled.
- The public factory needs an explicit backend architecture on CPU. The pinned
  factory loader now supplies the task's sm_100a target in both sandboxes.

Seven distinct positive kernels passed safety checks and all nine GPU numerical
cases: scalar GEMM, the timing-reference tcgen05 GEMM, attention, the public factory,
and the three ported archived GEMM incumbents. The latter each passed three fresh
GPU rechecks. The actual inference environment's kcoral client was also tested.

**The new public zoo directly supports 128³ GEMM**, and its unchanged factory passed
with tcgen05. The old zoo did not support that shape directly. First-correct yield
in this new cohort therefore measures an easier reference-reuse setting; it cannot
be read as an isolated model-capability or compiler improvement. Optimization and
the attention task remain useful tests.

[Final images](images-final.json) · [CPU/unit tests](final-unit-tests.log) ·
[Checker regressions](controller-checker-tests.log) · [Legacy regression ports](diagnostics-tests.log) ·
[GPU controls](evaluator-test.log) · [Negative controls](negative-gpu-tests.log) ·
[Public factory](public-factory-fixed/result.json) · [Calibration and reward checks](reward-check.json).

The fixed rc0 reference times are 0.03903744 ms for GEMM and 0.07753600 ms for
attention. These calibrate the existing reward formula, with the timer/worker/oracle
identities checked. They are not a claim of identical performance to the old runtime.

## Resume plan

Preserve the old cohort's two completed and two interrupted episodes unchanged.
The queue has started a separately versioned rc0 GEMM group at unused seeds 405–424. Twenty matched
siblings allow normalization without mixing compiler, knowledge-base or timing
versions. This does not repair or replace missing outcomes in the historical group.
Then run three matched full-history/compacted optimization pairs and the separate
20-episode attention group. The three archived first-correct kernels received
explicit API ports and fresh validation; both arms receive identical ports and a
migration notice. Their original histories and files remain sealed.

RL integration, policy updates, task synthesis and further trainer probability
replay remain deferred. [Original handoff](../HANDOFF.md).

## Running work and saved runtime

[Live status](STATUS.md) · [Machine-readable monitor](monitor-status.json) ·
[Queue state](queue-status.json) · [Frozen code hashes](checkout-sha256.json).
The queue and read-only monitor run in tmux sessions `tirx-rc0-queue` and
`tirx-rc0-monitor`. Status refreshes each minute; there is no chat push notification.
A worker error stops the queue for inspection instead of replacing a sibling.
November 11: the private Docker outage interrupted seed 405 after first correctness.
Recovery resumes Qwen3.8-27B through our controller at seed 406 (its earlier startup
failed before any generation). Seed 405 remains ungraded; the group cannot yet
produce advantages. The original checkout and trace remain sealed.
[Diagnosis, fixes and restart tests](recovery-20261111/README.md) ·
[Recovery code hashes](recovery-20261111/checkout-sha256.json).

Compiler/harness wheels, native environment, package locks, build logs and both
exported task images are under `/raid/user_data/ruihangl/pith-rl-runtime/rc0-20261110`.
Source `setup/tirx-b200/runtime-env.sh` for the new default native tools and images.
The inference environment and weights are unchanged. Prior snapshots remain intact.
