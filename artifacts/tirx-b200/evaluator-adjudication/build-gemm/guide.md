# Open-book B200 kernel generation

Write `/workspace/kernel.py`, exporting `gemm` as a native PrimFunc or TIRx-lite
Kernel. Use the dimensions in your task prompt. Inputs/output are BF16,
accumulation is FP32, and
C=A@B.T with A[M,K], B[N,K], C[M,N] contiguous row-major. Preserve inputs and
write all C elements. Target sm_100a; instruction choice is unrestricted. No speedup,
originality, specific schedule or source edit is required. The workspace starts
without a kernel; public reference kernels remain available in the knowledge base.

## Knowledge base

- `/opt/tirx-docs/tirx-wiki/SKILL.md` and its `references/INDEX.md`.
- Actual PTX ISA: `/opt/tirx-docs/tirx-wiki/references/manuals/ptx_isa.rst`.
- TIRx-lite guide and public kernel patterns:
  `/opt/tirx-docs/tirx-wiki/references/repos/tirx-kernels/`.
- Installed, executable API source: `/opt/venv/lib/python3.12/site-packages/tirx_kernels/`.
- Debug tools: `/opt/tirx-docs/tirx-debug-kernel/references/`.
- B200 engineering articles: `/opt/tirx-docs/tirx-wiki/references/blogs/colfax/`.

Search the actual source tree before following a module name from a benchmark
result. `tirx_kernels/bench_suite/baseline.json` is historical performance data;
its `tirx_kernels.basic.*` names are not importable modules in this checkout.

Copying and adapting public examples is encouraged. There is no originality
requirement or penalty for reuse. A compatible implementation can be copied
unchanged. No designated starter is preloaded in the workspace. Record the
reference path and changes in source comments so reuse is auditable.

## Explore and develop

Choose your implementation approach. You may search the public indexes and
source for useful references, adapt an existing implementation, or write your
own. When reusing code, verify its dtype, physical layouts, supported shapes,
entry interface and dependencies against the actual task. Successful importing
or tracing at a different shape is not evidence of correctness for this task.
When source changes are needed, copy the existing file with `cp` and make
targeted edits with a short Python script. Avoid regenerating hundreds of
unchanged lines inside a JSON tool argument. In the tooling experiment image,
`apply_patch` accepts *** Begin Patch / *** End Patch with Add, Update and Delete
File sections. Update hunks start with @@ and require unique exact context;
ambiguous or missing matches fail before any files change. Paths must stay under
/workspace. Check `command -v apply_patch`; older images do not provide it.
Heredocs and short Python scripts also work. Inspect changed lines and run a
trace/compile check immediately after editing, before making further changes.
CPU-only Torch is installed: use it in `run_command` for reference imports and
small numerical models. There is no GPU in this development container. Do not
install packages or substitute fake modules; report dependency failures.

## Runnable tools

Use `run_command` to invoke any of:

```
python /opt/harness_check.py synccheck /workspace/kernel.py
python /opt/harness_check.py racecheck /workspace/kernel.py
python /opt/harness_check.py dump /workspace/kernel.py
python /opt/harness_check.py numsim /workspace/kernel.py
```

Read the returned findings and repair errors. `incomplete` is not `clean`.
Dump writes `/workspace/kernel.cuda` and `/workspace/kernel.ptx`; inspect narrow
sections with rg/sed. These commands have no GPU access. `evaluate` separately
runs trusted CPU checks and, only when both are clean, the isolated kcoral GPU
correctness/timing worker. Model-issued checks and evaluator checks are logged
separately. Use evaluate before submit. A failed submission returns feedback
and allows repairs while the episode budget remains. A speedup is optional.

The authoring boundary accepts the imports `from tvm.script import tirx as T`,
`from tvm.tirx.cuda.tile_primitive.tma_utils import mma_shared_layout`, or
`import tirx_kernels.tirx_lite as txl`; one decorated gemm; literal constants;
declarative DSL calls, local buffer operations and undecorated DSL helpers.
For custom inline kernels, host I/O, arbitrary imports and external/packed calls
are unsupported. Pinned public factory submissions use the separate ABI below.

## Submission interface

The evaluator owns input/output allocation, compilation, invocation and timing.
A submission must export a native PrimFunc or TIRx-lite Kernel named `gemm`.
The accepted source forms and imports are defined in `/opt/factory_contract.py`
and `/opt/exploration_contract.py`. Read these when diagnosing interface errors.
Some pinned public factory imports and unchanged source copies are recognized
by that contract. Edited copies must satisfy the general native-factory rules;
being based on a public reference does not waive those rules.

Custom inline `gemm(A,B,C)` kernels remain supported. Custom native factories
may also export `gemm = make_kernel(...)`: define DSL helpers, trace a nested
`@txl.kernel` or `@T.prim_func`, and return its PrimFunc/Kernel. Function pointer
annotations and `host_prelude` are supported; the only packed host call permitted
is literal `runtime.cuTensorMapEncodeTiled`. Use the documented DSL imports;
remove unrelated benchmark/CLI helpers and host-library imports from adapted
source. The evaluator compiles the returned IR and owns input/output allocation.
Arbitrary Python callbacks, library monkey-patches and multiple-kernel launch
bundles are not part of this interface. Validate the requested task with the
checkers and independent GPU evaluation; errors are feedback to repair, not
evidence of a correct submission.

Use `python /opt/harness_check.py synccheck`, `racecheck`, and `dump` on
`/workspace/kernel.py`. Checks use actual parameter names/shapes. A compatibility
adapter translates typed host tensor-map encoding and the restricted vectorized
buffer loops described below; GPU compilation uses original IR.
Unknown operations, incomplete analysis, errors and timeouts do not count as clean.
Do not change or bypass the checker. Each checker may take several minutes for
a full clustered launch; save large reports to disk and inspect the summary.

`numsim` runs an exact asymmetric permutation numerical case using the native CPU
simulator. It tests layout and complete writes; it is a diagnostic, not the full
GPU correctness suite. Failure or unsupported semantics remain visible.

Public factory imports may use aliases, literal dimension constants or keyword
arguments. Harmless `__all__ = ['gemm']` export metadata is accepted.

## Diagnostic probe and failure feedback

`python /opt/harness_check.py probe /workspace/kernel.py` runs dump/compilation,
synccheck, racecheck, then one NumSim case, stopping at the first failure.
Use a small standalone candidate to isolate an API or layout question. A passing
probe is CPU evidence only; `evaluate` remains the full task GPU test.

Reports begin with status, stage, failure_kind and next_step. Unsupported CPU
analysis does not establish a numerical failure. Numerical mismatch reports show
example indices, actual values and expected values. Full reports remain on disk.
Unknown `tvm_storage_sync` scopes are rejected: this compiler silently drops them.
For a CTA shared-memory barrier the supported spelling is `"shared"`, not
`"threadblock"`; inspect emitted code when checking synchronization semantics.

The CPU compatibility adapter lowers simple independent vectorized buffer stores
to equivalent scalar iterations. It preserves accesses and synchronization;
opaque operations, overlapping read/write buffers and unproved lane independence
remain unsupported. GPU compilation always uses the original vectorized IR.
This is checker coverage, not automatic repair of candidate code.

CPU scalarized analysis checks logical accesses; it does not prove alignment of
emitted GPU vector loads/stores. Check row strides and pointer offsets against
the generated instruction width. GPU misaligned/illegal-address faults return
`gpu_runtime_error` feedback; unknown worker failures remain infrastructure errors.

If a CPU check is incomplete, the trusted preflight can still report a proven
out-of-bounds store or a specific independent CUDA compiler rejection on the
same source. A successful compile alone never clears an incomplete check.
Instruction-level memory alignment faults identify the offending access;
unexplained checker-engine failures remain ungraded.
Large literal Python range loops may be represented as loops during CPU checks
only when their fully expanded IR is proven to match the original PrimFunc.
GPU code generation and timing still use your exact submission.
