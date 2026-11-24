# B200 M-grouped FP8 GEMM (contiguous layout)

Write `/workspace/kernel.py` exporting `grouped_fp8_gemm(A, SFA, B, SFB, M_INDICES, D)` as a native
Function or TIRx-lite Kernel, including supported native factory construction.
A is uint8 [16384,1024] (FP8 E4M3 codes) with float32 power-of-two scales SFA
[16384,8], one per row and 128 K. B is uint8 [4,512,1024], one E4M3 weight per
group, with float32 power-of-two scales SFB [4,4,8], one per 128x128 block.
M_INDICES int32 [16384] gives each row's group (-1 for padding) in DeepGEMM's
contiguous layout: one group per 128-row block. D is BF16 [16384,512],
D[r] = A[r] @ B[M_INDICES[r]].T after scaling, accumulated in FP32.
Your task prompt states the exact semantics and the accepted error.
Preserve inputs and write every row of D whose M_INDICES is not -1. No instruction family, speedup or
originality is required. There is no starter or designated example.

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

The authoring boundary accepts the imports `from tvm_tirx.script import tirx as T`,
`from tvm_tirx.backend.cuda.layout import mma_shared_layout`, or
`import tirx_kernels.tirx_lite as txl`; one decorated grouped_fp8_gemm; literal constants;
declarative DSL calls, local buffer operations and undecorated DSL helpers.
For custom inline kernels, host I/O, arbitrary imports and external/packed calls
are unsupported. Pinned public factory submissions use the separate ABI below.


## Submission ABI

Export a native `grouped_fp8_gemm(A,SFA,B,SFB,M_INDICES,D)` or
`grouped_fp8_gemm = native_factory(...)`.
Supported imports are `from tvm_tirx.script import tirx as T`,
`import tirx_kernels.tirx_lite as txl`, and the documented shared-layout helper.
Literal constants and native DSL helpers are supported. The evaluator compiles
one native kernel; production Python tensor computation and arbitrary host
callbacks are unsupported. CPU Torch is available for diagnostic prototypes.
A complete copied reference may need its host benchmark code removed or a native
factory export added. The old three-buffer GEMM factory is not this task's ABI.

Use `python /opt/harness_check.py synccheck`, `racecheck`, `dump`, or `numsim`
with `/workspace/kernel.py`. NumSim checks one random unequal-groups case;
GPU evaluation independently tests random, extreme, boundary and changed inputs.
CPU checks must be clean before GPU evaluation. The numerical tolerance is the
one your task prompt states, against an independent float64 CPU reference.

## Diagnostic probe and failure feedback

`python /opt/harness_check.py probe /workspace/kernel.py` runs dump/compilation,
synccheck, racecheck, then one NumSim case, stopping at the first failure.
Use a small standalone candidate to isolate an API or layout question. A passing
probe is CPU evidence only; `evaluate` remains the full task GPU test.

Reports begin with status, stage, failure_kind and next_step. Unsupported CPU
analysis does not establish a numerical failure. Numerical mismatch reports show
example indices, actual values and expected values. Full reports remain on disk.
Use the installed rc0 APIs. Export `@T.function` with `T.Tensor` parameters,
then declare launch geometry with `T.device_entry(launch=T.cuda.LaunchConfig(...))`.
For TIRx-lite use `@txl.kernel()` with `txl.Tensor` parameters and an explicit
`txl.device_entry` inside the body. The former `@T.prim_func`, `T.Buffer`,
`txl.gptr` and launch arguments on `@txl.kernel` are removed in this version.
Use documented `T.cuda.cta_sync()` / PTX barriers for synchronization.

The native rc0 checker does not support vectorized For nodes yet. Our adapter
scalarizes only simple, independent stores into ordinary contiguous tensors.
It rejects opaque calls, unproved aliases and read/write overlap. Large literal
loops are refolded only when fully expanding the result reproduces the original
IR. GPU compilation always uses your original function. Unsupported analysis,
engine failures and timeouts remain ungraded; compilation alone cannot establish
safety. GPU numerical checks still require clean synchronization and race checks.
GPU alignment faults return feedback. Other infrastructure errors remain distinct
from an incorrect kernel. Check generated instruction widths and pointer alignment.
