# Cleanup and validation — October 29, 2026

Read the [short findings report](../../../examples/tirx_agent/README.md),
[review/reproduction guide](../../../setup/tirx-b200/README.md), and
[recommendations](../../../setup/tirx-b200/NEXT.md). No new model rollout, API spend
or RL training was initiated. Existing measured cohorts retain their original
source/images; this cleanup is not a new reliability measurement.

## Code changes

- Removed the retired guided GEMM evaluator path: `exploration` / `factory`
  booleans, mandatory candidate tcgen05 and fixed geometry, starter-change
  eligibility, and K-loop comparison diagnostics. `b200_worker.main(size=...)`
  now always implements the current unrestricted task. The timing reference's
  own instruction-integrity check remains; it does not constrain candidates.
- Removed `source_contract.py`, its guided-only tests, and the redundant
  `exploration_worker.py`. Preserved the active DSL/factory restrictions and
  updated worker uploads, the base build recipe and operator fixtures.
  Missing-wait/phase fixtures no longer go straight to the GPU: synchronization
  validity belongs to the independent CPU harness, not a prescribed source AST.
- Replaced the evaluator's `factory_size` mode with ordinary `task` and `size`.
  Both flat and 2D native buffers, supported factories and tensor-map host setup
  remain accepted. Unknown tasks and unsupported attention sizes fail early.
- Removed DeepSeek Harness's obsolete connection-only `--smoke` branch. Its
  retained path runs the full episode and terminal evaluation.
- API, Codex and audit launchers now honor the selected `DOCKER_HOST` instead of
  overriding it with the damaged `/tmp` daemon. API subprocesses use
  `B200_PYTHON` or the invoking interpreter; existing cache/judge-lock overrides
  are respected. The proxy default is consistently port 8913.
- Added [runtime pins](../../../setup/tirx-b200/runtime.json). The current GEMM
  image derives from the validated recovered attention runtime, changing only
  its task guide and task environment variable. Historical manifests/images
  are not rewritten. Saved implementations now also retain the runtime JSON.
- Removed the stale “contribution eligibility” wording from the evaluation tool
  description. Task prompts, neutral profile, budgets, numerical tolerances,
  reward function and stop-at-first-correct policy are unchanged.

Kept model reasoning/thinking, sharding, prefill/expert chunking, context probes,
budgets and explicit image/profile overrides: these still support model/runtime
selection. The generic episode-loop controls and unvalidated Slime integration
remain separate from the fixed production rollout defaults. Historical readers
still recognize old report fields; old experiment launch options are not restored.

## Validation

- [54 CPU tests passed](tests.log): episode/reward/alignment behavior, source
  boundaries, numerical negatives, task prompts/defaults, attention semantics.
- [10 real GPU fixtures passed](gpu-smoke/results.json): correct unchanged,
  renamed and unrolled references are eligible; wrong layouts/incomplete outputs
  fail numerically, and dtype/host/input-write violations fail appropriately.
- [Four full CPU-checker + GPU rechecks passed](recheck-summary.json): a saved
  scalar Qwen GEMM, its tcgen05 factory adaptation, the public 1024 GEMM factory,
  and a saved DeepSeek attention kernel. Each passed nine GPU numerical cases.
  These are operator fixtures, not new model-generated successes. The
  [script](recheck_current.py) and per-source [reports](rechecks/) are retained.
- The inference environment emits a pre-existing missing `_virtualenv` startup
  warning; it did not prevent imports or tests. Local model inference and the
  external Codex/DeepSeek Harness CLIs were not rerun during cleanup.

The [image build log](gemm-image-build.log) includes an aborted oversized build
context and a rootless ownership error before the successful 10 KB context build.
No old image tag was replaced. [Resolved image metadata](gemm-image.json) records
the new identity. To rebuild without sending the whole repository:

```sh
tar --owner=0 --group=0 -cf - setup/tirx-b200/Dockerfile.gemm \
  setup/tirx-b200/docs/EXPLORATION.md | \
  docker build --network=none -f setup/tirx-b200/Dockerfile.gemm -t YOUR_NEW_TAG -
```

## Preserved history and review

[Before](before-cleanup.tar.gz) and [after](after-cleanup.tar.gz) snapshots contain
the active code/setup documents. [Changes](changes.json) lists file identities,
[code diff](code.diff) shows implementation changes, and [checksums](SHA256SUMS)
cover the snapshots and validation summaries. The root evidence index/reward
summary now link to current findings; the stale evidence summary is preserved as
[previous-EVIDENCE.md](previous-EVIDENCE.md). Raw trajectories and dated study
reports were not deleted or rewritten. The October 26 frozen-baseline runner
still rejects changed source hashes by design; use its archived checkout.
