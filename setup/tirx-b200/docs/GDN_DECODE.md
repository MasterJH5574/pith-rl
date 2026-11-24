# B200 single-token gated delta net decode

Write `/workspace/kernel.py` exporting `gdn_decode(Q, K, V, A, B, A_LOG, DT_BIAS, S)`
as a native Function or TIRx-lite Kernel, including supported native factory
construction. Q, K, V are BF16 [32,16,128]; A, B are BF16 [32,16]; A_LOG and
DT_BIAS are FP32 [16]. S is contiguous FP32 [32,16,128,132], updated in place:
S[n,h,v,0:128] is state row v (k contiguous), column 128 receives o[v] and
columns 129..131 are padding to leave untouched. Per (n,h), in FP32: L2-normalize
q (times 1/sqrt(128)) and k with eps 1e-6 inside the root,
g = exp(-exp(A_LOG) * softplus(A + DT_BIAS)), beta = sigmoid(B), decay the state
by g, u = state.k, state += beta * (V - u) outer k, o = state.q.
Your task prompt states the exact semantics and the accepted error.
Preserve inputs and write every output element. No instruction family, speedup or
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
`import tirx_kernels.tirx_lite as txl`; one decorated gdn_decode; literal constants;
declarative DSL calls, local buffer operations and undecorated DSL helpers.
For custom inline kernels, host I/O, arbitrary imports and external/packed calls
are unsupported. Pinned public factory submissions use the separate ABI below.


## Submission ABI

Export a native `gdn_decode(Q,K,V,A,B,A_LOG,DT_BIAS,S)` or `gdn_decode = native_factory(...)`.
Supported imports are `from tvm_tirx.script import tirx as T`,
`import tirx_kernels.tirx_lite as txl`, and the documented shared-layout helper.
Literal constants and native DSL helpers are supported. The evaluator compiles
one native kernel; production Python tensor computation and arbitrary host
callbacks are unsupported. CPU Torch is available for diagnostic prototypes.
A complete copied reference may need its host benchmark code removed or a native
factory export added. The old three-buffer GEMM factory is not this task's ABI.

Use `python /opt/harness_check.py synccheck`, `racecheck`, `dump`, or `numsim`
with `/workspace/kernel.py`. NumSim checks one random case;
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
