# B200 variable-length Kimi Delta Attention prefill

Write `/workspace/kernel.py` exporting
`kda_prefill(Q, K, V, A, B, A_LOG, DT_BIAS, CU_SEQLENS, S0, OUT)` as a native
Function or TIRx-lite Kernel, including supported native factory construction.
Three sequences of 1000, 2048 and 1048 tokens are packed into 4096 tokens
(CU_SEQLENS int32 [4] = [0, 1000, 3048, 4096]). Q, K, V are BF16 [4096,16,128]
(token, head, dim); A is BF16 [4096,16,128] (one gate input per key channel); B
is BF16 [4096,16]; A_LOG is FP32 [16]; DT_BIAS is FP32 [16,128]; S0 is FP32
[3,16,128,128], each sequence's initial state (row v, k contiguous). OUT is uint8
[19922944]: BF16 outputs O [4096,16,128], then the FP32 final states
[3,16,128,128]. Per sequence and head, in FP32, from S0 and token by token:
L2-normalize q (times 1/sqrt(128)) and k with eps 1e-6 inside the root,
g[k] = exp(-exp(A_LOG) * softplus(A[k] + DT_BIAS[k])) per key channel k,
beta = sigmoid(B), decay state column k by g[k], u = state.k,
state += beta * (V - u) outer k, O = bf16(state.q).
Your task prompt states the exact semantics and the accepted error.
Preserve inputs and write every output element. No instruction family or
originality is required. There is no starter or designated example.

## Knowledge base

- `/opt/tirx-docs/tirx-wiki/SKILL.md` and its `references/INDEX.md`.
- Actual PTX ISA: `/opt/tirx-docs/tirx-wiki/references/manuals/ptx_isa.rst`.
- TIRx-lite guide and public kernel patterns:
  `/opt/tirx-docs/tirx-wiki/references/repos/tirx-kernels/`.
- Installed, executable API source: `/opt/venv/lib/python3.12/site-packages/tirx_kernels/`.
- API index (every accepted txl, txl.ptx and T name): `/opt/tirx-docs/TIRX_API_INDEX.md`.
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

## Submission ABI

Export `kda_prefill` from `/workspace/kernel.py` in one of two forms. Its kernel takes `(Q, K, V, A, B, A_LOG, DT_BIAS, CU_SEQLENS, S0, OUT)`
in this order and writes only `OUT`.
- Inline form: a module-level `def kda_prefill(Q, K, V, A, B, A_LOG, DT_BIAS, CU_SEQLENS, S0, OUT)` decorated with `@txl.kernel()` or `@T.function`.
  Other functions are undecorated helpers that run while it is traced. Module-level assignments
  bind names, not tuples, to literals, earlier constants, `txl.SwizzleMode` members, and containers
  or arithmetic and bitwise operations of them.
- Factory form: no module-level `def kda_prefill`, but one module-level assignment `kda_prefill = make(...)`,
  where `make` is any function defined in the file (written `native_factory(...)` elsewhere; it is
  not a library function). It runs on import, traces a nested `@txl.kernel()` or `@T.function`
  kernel with the parameters above and returns that Kernel or Function, which the evaluator compiles.

Both forms accept only these imports, at module level: `from tvm_tirx.script import tirx as T`,
`import tirx_kernels.tirx_lite as txl`, `from tvm_tirx.backend.cuda.layout import mma_shared_layout`
and `from tvm_tirx.backend.cuda.lang import SMEMPool`. Calls are limited to `T.*` and `txl.*`
(including `txl.ptx[...]`), functions defined in the file, `mma_shared_layout`, `SMEMPool`, `range`,
`min`, `max`, `int`, `float`, `len`, the offset function returned by `.encode`, and the methods
`.alloc`, `.arrive`, `.commit`, `.encode`, `.init`, `.mma_desc`, `.move_base_to`, `.offset_of`,
`.permute`, `.ptr_to`, `.rearrange`, `.reinterpret`, `.reshape`, `.scope`, `.slice`, `.view`,
`.wait`, `.role`, `.register_scope`, `.worker`, `.remote_view`, `.emit`, `.advance`,
`.run_scheduler`, `.advance_coords`, `.consume`, `.consume_wg`, `.mark_done_if_drained`, `.valid`
and `.reset`. The factory form also accepts `tuple`, `list`, `str`, `bool`, assignments to a
defined function's `__annotations__`, and one host call,
`T.call_packed("runtime.cuTensorMapEncodeTiled", ...)` (or `txl.call_packed`) with that literal
first argument (a tensor-map encode). Refused: other methods (`.append`, ...), `while`, `lambda`,
`class`, `try`/`raise`, `del`,
`global`/`nonlocal`, `async`, set or dict comprehensions, generator expressions, names starting with
`__`, attributes starting with `_`, other attribute assignments, rebinding an import, and the
attributes `evaluate`, `macro`, `compile`, `jit`, `extern`, `call_extern`, `call_intrin`,
`llvm_intrin`, `call_cpacked` and `call_packed` otherwise. In the inline form, other assignments
target new local names, tuples of them, or
subscripts of `OUT` or of local buffers; parameters,
imports, the entry and helpers cannot be rebound, and helper names are distinct from each other and
from those names. The source is at most 100 KB; a literal `__all__` is accepted.

Use `python /opt/harness_check.py synccheck`, `racecheck`, `dump`, or `numsim`
with `/workspace/kernel.py`. NumSim checks one random case;
GPU evaluation independently tests random, extreme, boundary and changed inputs.
CPU checks must be clean before GPU evaluation. The numerical tolerance is the
one your task prompt states, against an independent float64 CPU reference.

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
