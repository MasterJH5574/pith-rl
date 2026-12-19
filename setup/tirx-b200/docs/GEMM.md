# Open-book B200 kernel generation

Write `/workspace/kernel.py`, exporting the entry your task prompt names as a
native Function or TIRx-lite Kernel. Your task prompt states the operation, its
shapes, dtypes and layouts, and the accepted error. Preserve inputs and write
every output element. Target sm_100a; instruction choice is unrestricted. No
originality, specific schedule or source edit is required. The workspace starts
without a kernel; public reference kernels remain available in the knowledge base.

## Knowledge base

- `/opt/tirx-docs/tirx-wiki/SKILL.md` and its `references/INDEX.md`.
- Actual PTX ISA: `/opt/tirx-docs/tirx-wiki/references/manuals/ptx_isa.rst`.
- TIRx-lite guide and public kernel patterns:
  `/opt/tirx-docs/tirx-wiki/references/repos/tirx-kernels/`.
- Installed, executable API source: `/opt/venv/lib/python3.12/site-packages/tirx_kernels/`.
- API index (every public txl, txl.ptx and T name): `/opt/tirx-docs/TIRX_API_INDEX.md`.
- Debug tools: `/opt/tirx-docs/tirx-debug-kernel/references/`.
- B200 engineering articles: `/opt/tirx-docs/tirx-wiki/references/blogs/colfax/`.

The TIRx-lite README
(`/opt/tirx-docs/tirx-wiki/references/repos/tirx-kernels/tirx_kernels/tirx_lite/README.md`)
is the API reference for `txl`; import it in `run_command` Python as kernel source
does (`import tirx_kernels.tirx_lite as txl`). `txl.ptx` instructions are built on
attribute access and have no Python source for `inspect` to show. The debug skill
(`/opt/tirx-docs/tirx-debug-kernel/SKILL.md`) describes the check tools:
synccheck, racecheck, NumSim and dump. The PTX ISA manual documents every PTX
instruction, including the conversions between number formats. Installed
kernels call a PTX instruction as `txl.ptx.<family>.<modifiers>`, one
attribute per dot-separated part: a mnemonic of several words is one family
joined by underscores (`st.bulk` is `st_bulk`), a Python keyword takes a
trailing underscore (`and_`), and `::` is written `__` (`shared__cta`). The
subscript form takes the PTX spelling after the family name:
`txl.ptx["fence.proxy.async.shared::cta"]`, `txl.ptx["shfl_sync.bfly.b32"]`
(not `txl.ptx["shfl.sync.bfly.b32"]`).

Search the actual source tree before following a module name from a benchmark
result. `tirx_kernels/bench_suite/baseline.json` is historical performance data;
its `tirx_kernels.basic.*` names are not importable modules in this checkout.

No designated starter is preloaded in the workspace. If you use public source,
record its path and your changes in source comments.

## Explore and develop

Choose your implementation approach. The public indexes and source are
searchable. When using code from elsewhere, verify its dtype, physical layouts,
supported shapes, entry interface and dependencies against the actual task.
Successful importing or tracing at a different shape is not evidence of
correctness for this task. Make targeted edits to existing files, for example
with a short Python script, rather than regenerating hundreds of unchanged
lines inside a JSON tool argument. Inspect changed lines and run a
trace/compile check immediately after editing, before making further changes.
CPU-only Torch is installed: use it in `run_command` for reference imports and
small numerical models. There is no GPU in this development container. Do not
install packages or substitute fake modules; report dependency failures.
Each command starts with an empty `/tmp`; only `/workspace` persists.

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
runs trusted CPU checks and then the isolated kcoral GPU
correctness/timing worker; a defect found by a CPU check fails the kernel. Model-issued checks and evaluator checks are logged
separately. Submit ends the episode; it does not evaluate.

The authoring boundary accepts the imports
`from tvm_tirx.backend.cuda.lang import SMEMPool`,
`from tvm_tirx.backend.cuda.layout import mma_shared_layout`,
`from tvm_tirx.script import tirx as T` and
`import tirx_kernels.tirx_lite as txl`, one decorated entry, and any other
Python but the routes /opt/exploration_contract.py denies: other imports, and
imports inside functions; names starting with `__` and attributes starting with
`_`; binding `SMEMPool`, `T`, `mma_shared_layout` and `txl` again, assigning an
attribute of one, and writing an input; the host-call and channel names `Call`,
`Op`, `call_cpacked`, `call_extern`, `call_ffi_kernel`, `call_intrin`,
`call_llvm_intrin`, `call_llvm_pure_intrin`, `call_packed`, `call_pure_extern`,
`compile`, `extern`, `external_kernel`, `func_call`, `jit`, `libinfo`,
`llvm_intrin`, `macro` and `printf`, `call_cpacked*` and `*_lowered`; the
libraries' Python modules `T.cuda.layout`, `T.frame`, `T.ir`, `T.ir_builder`,
`T.op`, `T.opencl`, `T.parser_protocol`, `T.tile`, `T.utils`, `txl.entry`,
`txl.idioms.T`, `txl.ring`, `txl.scheduler`, `txl.smem.T` and
`txl.smem.warnings` (and the same under `txl`), and `T`, `txl`, `T.cuda`,
`txl.cuda`, `txl.smem` or `txl.idioms` used as a value; the builtins
`__import__`, `breakpoint`, `compile`, `copyright`, `credits`, `delattr`,
`eval`, `exec`, `exit`, `getattr`, `globals`, `help`, `license`, `locals`,
`open`, `quit`, `setattr` and `vars` and the exceptions `BaseException`,
`BaseExceptionGroup`, `GeneratorExit`, `KeyboardInterrupt` and `SystemExit`; the
frame and code attributes in its INTROSPECTION_ATTRIBUTES and `co_*`; `yield`,
`await` and `async`; calling the result of a `T`/`txl` call other than
`txl.kernel(...)` or `T.function(...)`; `check_ir=False`, `allowed_func_calls`
and `**` options of `txl.kernel` and `T.function`; `LaunchConfig` arguments
other than `block`, `cluster`, `dynamic_smem_bytes`, `grid`, `preferred_cluster`
and `programmatic_stream_serialization`; inside a `@T.function`, the names
`Axis`, `Tx`, `script`, `tirx`, `tvm` and `tvm_tirx` unless the file defines
them; a `T.let[...]` type other than a `T`/`txl` name, a dtype string, a
module-level string constant or a value's `.dtype`. The source is at most 100
KB. Native factory submissions use the separate ABI below.

## Submission interface

The evaluator owns input/output allocation, compilation, invocation and timing.
A submission must export a native Function or TIRx-lite Kernel under the entry
name and with the parameters your task prompt gives.
A failed source check names the rule it breaks and, where it can be located,
the offending line.
Code adapted from a public reference must satisfy the same native rules; being
based on a public reference does not waive them.

Inline kernels define the entry directly. Native factories may instead export
`<entry> = native_factory(...)`: define DSL helpers, trace a nested
`@txl.kernel` or `@T.function`, and return its Function/Kernel. Function pointer
annotations and `host_prelude` are supported; the only packed host call permitted
is literal `runtime.cuTensorMapEncodeTiled`. Use the documented DSL imports;
benchmark/CLI helpers and host-library imports are unsupported. The evaluator compiles the returned IR and owns input/output allocation.
Arbitrary Python callbacks, library monkey-patches and multiple-kernel launch
bundles are not part of this interface. Validate the requested task with the
checkers and independent GPU evaluation; errors are feedback to repair, not
evidence of a correct submission.

Use `python /opt/harness_check.py synccheck`, `racecheck`, and `dump` on
`/workspace/kernel.py`. Checks use actual parameter names/shapes. The rc0 native checkers inspect the function, with the conservative adapter below.

Unknown operations, incomplete analysis, errors and timeouts do not count as clean.
Do not change or bypass the checker. Each checker may take several minutes for
a large launch; save large reports to disk and inspect the summary.

`numsim` runs one numerical case of the task using the native CPU simulator.
It tests layout and complete writes; it is a diagnostic, not the full
GPU correctness suite. Failure or unsupported semantics remain visible.

Harmless `__all__` export metadata naming the entry is accepted.

## Diagnostic probe and failure feedback

`python /opt/harness_check.py probe /workspace/kernel.py` runs dump/compilation,
synccheck, racecheck, then one NumSim case, stopping at the first failure.
It prints one JSON object, also saved as `/workspace/probe-report.json`: `status`,
`stage` and `failure_kind` at the top level, and each step's own result under
`report.steps` (`dump`, `synccheck`, `racecheck`, `numsim`); the steps after the
first failure are absent. A single check prints its result with `report` when it
ran, or with `error` when it stopped.
Use a small standalone candidate to isolate an API or layout question. A passing
probe is CPU evidence only; `evaluate` remains the full task GPU test.

The CPU checks model these float32 scalar math intrinsics: `txl.exp`,
`txl.exp2`, `txl.log`, `txl.log2`, `txl.log1p`, `txl.sqrt`, `txl.rsqrt`,
`txl.tanh`, `txl.pow`, `txl.erf`, `txl.sigmoid`, `txl.fabs`, `txl.max`,
`txl.min`, `txl.Select` and `txl.if_then_else`, and the PTX math instructions
(`ex2`, `lg2`, `rcp`, `sqrt`, `rsqrt`, `tanh`, `div`, `fma`).
Unsupported CPU analysis does not establish a numerical failure. Full reports
remain on disk.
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
IR. GPU compilation always uses your original function. A CPU check that is
unsupported or does not finish does not block evaluate, whose GPU tests decide;
compilation alone cannot establish safety. Review-level findings do not block it
by themselves; a finding that proves a defect does.
GPU alignment faults return feedback. Other infrastructure errors remain distinct
from an incorrect kernel. Check generated instruction widths and pointer alignment.

A synccheck or racecheck result has a `status` (`passed` or `failed`) and the
checker's own `report.verdict`: `clean`, `review`, `error` or `incomplete`.
`review` findings are possible defects that the checker does not count as proof,
such as a read of bytes nothing wrote before it (`uninitialized_read`): by
themselves they fail neither the check nor evaluate, whose GPU tests decide.
Each one still names an access to inspect: fix it, or confirm that the access is
intended (for example padding that is read and then discarded). `incomplete`
means the analysis did not finish; it is not `clean`.
