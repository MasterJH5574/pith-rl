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
correctness for this task. Make targeted edits to existing files with
`edit_file` rather than regenerating hundreds of unchanged lines. Inspect changed
lines and run a trace/compile check immediately after editing, before making
further changes.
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
When NumSim's outputs differ from the expected ones, `report.mismatches` gives, for
each output, the failed elements per axis and a sample of them.
Dump writes `/workspace/kernel.cuda` and `/workspace/kernel.ptx`; inspect narrow
sections with rg/sed. These commands have no GPU access. `evaluate` separately
runs trusted CPU checks and then the isolated kcoral GPU
correctness/timing worker; a defect found by a CPU check fails the kernel. Model-issued checks and evaluator checks are logged
separately. Submit ends the episode; a kernel changed since its last evaluation is
evaluated once first.

## Submission ABI

Export `kda_prefill` from `/workspace/kernel.py` in one of two forms. Its kernel takes `(Q, K, V, A, B, A_LOG, DT_BIAS, CU_SEQLENS, S0, OUT)`
in this order and writes only `OUT`.
- Inline form: a module-level `def kda_prefill(Q, K, V, A, B, A_LOG, DT_BIAS, CU_SEQLENS, S0, OUT)` decorated with `@txl.kernel()` or `@T.function`; its
  parameters go by position and may have other names. Other functions are helpers that run while it is
  traced.
- Factory form: no module-level `def kda_prefill`, but one module-level assignment `kda_prefill = make(...)`,
  where `make` is any function defined in the file (written `native_factory(...)` elsewhere; it is
  not a library function). It runs on import, traces a nested `@txl.kernel()` or `@T.function`
  kernel with the parameters above and returns that Kernel or Function, which the evaluator compiles.

Both forms accept only these module-level imports:
`from tvm_tirx.backend.cuda.lang import SMEMPool`,
`from tvm_tirx.backend.cuda.layout import mma_shared_layout`,
`from tvm_tirx.script import tirx as T`, `import math` and `import tirx_kernels.tirx_lite as txl`.
Any other Python is accepted but the routes /opt/exploration_contract.py denies: other imports, and
imports inside functions; names starting with `__` and attributes starting with `_`; assigning into
`SMEMPool`, `T`, `math`, `mma_shared_layout` and `txl` or replacing library code in any other way,
and writing an input; class patterns in a `match`; the host-call, channel and parse-later names in
its DENIED_NAMES, `call_cpacked*` and `*_lowered`; the host routes the libraries hold in its
HOST_LEAVES, wherever read; the builtins `__import__`, `compile`, `delattr`, `eval`, `exec`, `exit`,
`getattr`, `globals`, `help`, `locals`, `open`, `quit`, `setattr` and `vars` and the exceptions
`BaseException`, `BaseExceptionGroup`, `GeneratorExit`, `KeyboardInterrupt` and `SystemExit`; the
generator and coroutine attributes `ag_code`, `ag_frame`, `cr_code`, `cr_frame`, `gi_code` and
`gi_frame`; a `stream=` other than `None`; inside a `@T.function`, the names `Axis`, `Tx`, `script`,
`tirx`, `tvm` and `tvm_tirx` unless the file defines them. A kernel may encode any number of TMA
tensor maps on the host, with no extra parameter: `txl.cu_tensor_map_encode_tiled(...)`, or in the
factory form `T.call_packed("runtime.cuTensorMapEncodeTiled", ...)` (no other packed function). That
form may assign `__annotations__`. The source is at most 100 KB; a literal `__all__` is accepted.

Use `python /opt/harness_check.py synccheck`, `racecheck`, `dump`, or `numsim`
with `/workspace/kernel.py`. `numsim` is a test you can use: it runs one random case;
GPU evaluation independently tests random, extreme, boundary and changed inputs.
A defect that a CPU check proves fails the kernel; when evaluate's check does not
finish, the GPU tests still run, but a kernel that passes them is not scored.
The numerical tolerance is the
one your task prompt states, against an independent float64 CPU reference.

## Diagnostic probe and failure feedback

`python /opt/harness_check.py probe /workspace/kernel.py` runs `dump` (compilation),
`synccheck`, `racecheck`, then one `numsim` case, stopping at the first failure.
It prints one JSON object, also saved as `/workspace/probe-report.json`: `status`, `stage`,
`failure_kind` and the result of each step that ran under `report.steps`.
A synccheck or racecheck that stops on an error proving no defect does not end the
probe. Each result has `report`, and `reason`: why it did not pass. While it runs, stderr
names the running step and the file holds the finished ones.
For an API or layout question in a small kernel, `--entry NAME` makes
dump, synccheck, racecheck or probe (then without NumSim) check the file's
kernel NAME, whatever its parameters, not the submission. A passing probe is
CPU evidence only.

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
IR. GPU compilation always uses your original function. evaluate runs synccheck
and racecheck. If one is unsupported or does not finish there, the GPU tests still
run, but a kernel that passes them is not scored. Compilation alone cannot establish safety.
Review-level findings do not block evaluate by themselves; a finding that proves a
defect does.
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
