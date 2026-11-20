# Follow-up: context limits, reference availability and interface restrictions

This audit checks the local checkpoints, archived model actions and the actual
`tirx-rollout:b200-exploration` filesystem. No model inference or GPU evaluation
was run, and the rollout implementation was not changed.

## The 24,477-token episode was stopped by our controller

The GLM Low/48 result accounts for exactly:

| Component | Tokens |
|---|---:|
| Initial prompt/template | 901 |
| Generated model tokens | 24,477 |
| Tool observations and their framing | 40,158 |
| Total | **65,536** |

Its recorded termination is `context_limit`, after 45 generations out of 64
allowed turns. It did not submit a finished kernel. The controller appends every
generation and observation to one context, without compaction. Each observation
can use up to 4,096 tokens. The per-generation cap was separately set to 8,192.
Hitting a generation length cap also terminates the current controller episode;
it does not automatically continue an unfinished response.

Local checkpoint configuration fields are larger than our selected run limits:
gpt-oss has `max_position_embeddings=131072`; GLM's nested `text_config` has
`max_position_embeddings=1048576`. These are configuration values, not a
demonstration that our current inference backend can run those lengths within
available memory. GLM bring-up already encountered memory failures; chunked
prefill addressed a transient-memory problem, not a validated million-token run.
Our 32k–65k episode caps must not be presented as intrinsic model limits.

Sources: [GLM result](../../tirx-b200/glm53-20261024/runs/glm53-no-starter-48-progress/result.json),
[controller](../../../examples/tirx_agent/core.py),
[inference cap](../../../examples/tirx_agent/inference.py),
and [config fields/hashes](audit.json).

## The GEMM reference exists, and every no-starter trial read it

All seven completed no-starter trials issue reads of
`tirx_kernels/gemm/fp16_bf16_gemm.py`. [The audit](audit.json) preserves the
specific commands and action indexes; this statement does not mean every model
received every source line without observation truncation.

- GLM Low/48 reads it at turns 4, 6, 7 and 8, plus the TIRx-lite guide at turn 5.
- gpt-oss Medium/46 reads it at turns 7–10, then tries to reuse its factory.
- Qwen focused/44 reads it at actions 4, 7 and 8.
- Qwen/42 and gpt-oss High/45 also explicitly query the PTX ISA manual.

The [779-line reference snapshot](reference-fp16_bf16_gemm.py) matches the
file in the exploration image by SHA-256. It supports FP16/BF16 on B200 and
contains tcgen05, TMEM, TMA, pipelines and warp specialization. The corpus also
contains NVFP4 GEMM, distributed GEMMs and grouped/block-scaled GEMM ports.

It is a close algorithmic reference, not a drop-in solution for our ABI/shape:

1. Its physical B is `(N,K)` and its check computes `A @ B.T`; our B is row-major
   `(K,N)` and the task is `A @ B`.
2. It uses two-CTA clustered tiles and registered square sizes 1024–16384.
   With the default configuration, `NUM_CONSUMER=2`,
   `NUM_M_TILES=M//512` and `NUM_N_TILES=N//256`; both are zero at 128×128.
   Direct factory reuse at our shape is therefore not a validated solution.
3. Its factory, nested helpers, host prelude and tensor-map setup do not fit
   our one-inline-function authoring contract.
4. The module imports Torch. The CPU exploration image lacks Torch; gpt-oss's
   actual import attempt at turn 15 failed with `ModuleNotFoundError`.

The public PTX manual, kernel source, API guide and 27 Colfax article files are
present. However, the materialized external repository directory contains only
`tirx-kernels`; it lacks the FLA/CUTLASS checkouts seen in the real coding run.
Our corpus build exports only `README.md` and `tirx_kernels`, omitting the
repository's `.agents/sketch` design-note tree. Offline episodes cannot fetch
missing material. “The whole knowledge base was equivalently available” would
therefore be inaccurate, even though the main GEMM reference was available.

## GLM already attempted the low-level first draft

At turn 22, GLM writes a draft with tcgen05 MMA, TMEM, TMA and a host prelude.
The first rejection is our source-contract boundary. An earlier independent
probe bypassed that boundary and still hit a genuine TIRx error: an unannotated
kernel parameter. At turn 36, another version is rejected for a nested helper.
After further edits it emits tcgen05 PTX at turn 44, then hits alignment errors
at turn 45, when the context is exhausted.

Sources: [first draft](../../tirx-b200/glm53-20261024/contract-diagnostic/initial-kernel.py),
[native error after bypassing the contract](../../tirx-b200/glm53-20261024/contract-diagnostic/stdout.log),
[full actions](../../tirx-b200/glm53-20261024/runs/glm53-no-starter-48-progress/actions.md).

Thus “our models do not study or attempt low-level programming” is contradicted
by the traces. What remains unproven is successful integration and repair under
our chosen model, interface and budget. The real Claude run's much larger
budget and successful probes are observed differences, not a controlled proof
that any one factor explains success.

## What can be changed

The interface gap is an implementation choice we can close. A consistent
development path would support kernel factories/helpers, host descriptor and
scratch setup, and a bundle of native kernels. That requires coordinated changes
to submission loading, checker inputs/coverage and the GPU runner; deleting the
AST restriction alone would leave these other assumptions intact. Keep the
trusted judge and require every computation, including preprocessing kernels,
to be included in the validated/timed invocation.

Dependency completeness and corpus completeness are separate fixes: make the
advertised reference imports usable for CPU tracing/prototyping, and provide
design notes/external repositories that documentation tells models to read.
Neither requires handing the model a solved GEMM in its prompt.

Context should likewise be treated as an experiment setting: validate longer
contexts in the actual serving backend, reduce repeated document output, and
support continuation with preserved code/failure state. Compaction for RL needs
explicit accounting of sampled tokens, log probabilities and loss masks.

These changes remove demonstrated obstacles. They do not establish that an
unmodified zoo kernel satisfies our task or that additional context guarantees
success. A matched rerun is needed to measure the effect.
