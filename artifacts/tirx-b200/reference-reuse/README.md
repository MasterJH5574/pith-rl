# Why reference reuse stalled, and what changed

The models did attempt reuse. The reference is useful, but it is not a drop-in
answer for the fixed 128×128 row-major A@B task. The setup introduced avoidable
obstacles before the models could test their adaptations.

## What the trajectories establish

**gpt-oss Medium/46** reads the BF16 GEMM at turns 7–10, then creates a wrapper
around `make_kernel('bf16',128,128,128)`. Turn 14 is rejected by our single-entry
source contract. Turn 15 attempts the reference import directly and fails with
`ModuleNotFoundError: torch`. It subsequently tries a fake Torch module and
repeats factory-export attempts; those are not valid submissions. It eventually
gives up. This is attempted direct reuse derailed by an interface mismatch and
a missing development dependency, not refusal to use the reference.
[Actions and observations](../gptoss-20261024/runs/gptoss-no-starter-46-medium/actions.md),
[final wrapper](../gptoss-20261024/runs/gptoss-no-starter-46-medium/last_kernel.py).

**GLM Low/48** reads the same implementation at turns 4, 6, 7 and 8. Its first
draft uses the reference's instruction/pipeline patterns, adapting the clustered
design toward one CTA. The host-prelude/ABI structure is rejected. Its later
draft is rejected for a nested helper, followed by further syntax/API repairs.
It eventually emits native PTX, then fails alignment checks at context exhaustion.
The recorded behavior is adaptation of reference code, not invention with no
reference. Removing source restrictions alone is insufficient: the first draft
also fails native tracing on an unannotated parameter when the old source gate
is bypassed. [Actions](../glm53-20261024/runs/glm53-no-starter-48-progress/actions.md),
[independent native error](../glm53-20261024/contract-diagnostic/stdout.log).

**Qwen** also reads the reference, but its no-starter trials never produce a
candidate. Source reads establish access, not understanding or ability to finish
an adaptation. The available trials cannot identify a single cause of this gap.
[All seven trials' reference reads](../../kda-trace-analysis/followup/audit.json).

The old prompt said public examples were allowed but also instructed the model
to develop its own implementation. That was an unnecessary ambiguity. It is a
plausible source of hesitation, not an experimentally isolated cause. Missing
dependencies and actual source-contract rejections are directly observed.

## Why a literal copy is not the answer to this task

The [public source](../../kda-trace-analysis/followup/reference-fp16_bf16_gemm.py)
computes A@B.T with B stored as (N,K), whereas our task supplies B as (K,N).
Its default two-CTA clustered schedule uses `M//512` and `N//256` tiles; at
128×128 both counts are zero. Registered square shapes begin at 1024. It also
constructs host tensor maps rather than exposing only our three raw buffers.

Those are concrete reasons to adapt the reference instead of copying the whole
module unchanged. They do not justify making the model reconstruct instruction
spellings, pipeline idioms or epilogues from scratch. The setup should make reuse
easy and make incompatibilities visible early.

## Implemented changes

- Added CPU-only Torch 2.10.0+cpu and pinned dependencies to the development
  image. The [official CPU installation channel](https://pytorch.org/get-started/previous-versions/#v2100)
  supplies this build. This enables real imports and CPU numerical models without
  CUDA access. Inference and GPU evaluator environments are separate.
- Added an image-build check that imports and traces the actual installed zoo
  GEMM at 1024×1024×1024. New episode preflights record Torch version and the
  reference source hash, so an old/incomplete image fails visibly.
- Reworded the task to encourage copying compatible code and making the smallest
  adaptation when needed. There is no originality requirement. Missing packages
  are environment failures; fake modules are explicitly discouraged.
- Added a short reuse guide describing the nearest reference, an executable
  import/trace probe, and the exact shape/layout/ABI differences. This is setup
  guidance, not a prewritten 128×128 solution.
- Allowed undecorated trace-time DSL helpers, at module or nested scope, and
  list comprehensions with protected-name checks. Reused helpers undergo the
  same import/call/mutation restrictions as the entry kernel. The original GLM
  turn-36 draft now passes source validation and reaches native compiler feedback.

The fixed three-buffer ABI and CPU-before-GPU correctness gate remain. This
change does not add arbitrary factory exports, host launchers or multi-kernel
submissions. Those require loader/checker/runner support beyond permitting
Python syntax. In particular, a reference factory with zero tiles does not
become an acceptable answer just because its import now works.

## Validation and scope

[Unit-test log](unit-tests.log) covers the existing controller/numerical tests
and source-boundary tests, including helper reuse and rejected host operations,
input mutation and name shadowing. The tests were run with the pinned harness
environment; the system Python lacks the numerical-test dependencies.

[CPU integration driver](validate.py) runs as UID 65534 in a read-only, offline
container with no GPU. It imports the zoo module, computes a CPU prototype,
compiles its 1024 specialization, checks the zero tile counts at 128, reruns
both native checkers on the existing working task reference, and checks that
helper extraction in the archived GLM source preserves PTX emission and its
known alignment failure. The early GLM draft is still expected to fail native
compilation; passing source validation is not presented as correctness.

Reproduce with:

```bash
export DOCKER_HOST=unix:///tmp/ruihangl-b200/docker-run/docker.sock
python3 artifacts/tirx-b200/reference-reuse/validate.py
/tmp/ruihangl-b200/harness-env/bin/python -m unittest \
  examples.tirx_agent.test_b200 examples.tirx_agent.test_core \
  examples.tirx_agent.test_b200_numerics
```

The image integration driver is intentionally manual: it depends on the local
Docker image and archived B200 fixtures, rather than the repository's generic CI
matrix. No GPU experiment or new model rollout is part of this validation.
These checks establish repaired capabilities in the environment; they do not
establish improved model success rates. A subsequent rollout must be labeled
with the new prompt, image ID and contract, rather than mixed into the old seven
trial results.
