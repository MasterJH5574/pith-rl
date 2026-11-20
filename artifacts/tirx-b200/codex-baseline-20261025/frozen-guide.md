# Open-book B200 kernel generation

Write `/workspace/kernel.py`, exporting `gemm` as a native PrimFunc or TIRx-lite
Kernel. Use the dimensions in your prompt: 1024 cubed for reference reuse,
128 cubed for adaptation. Inputs/output are BF16, accumulation is FP32, and
C=A@B.T with A[M,K], B[N,K], C[M,N] contiguous row-major. Preserve inputs and
write all C elements. Target sm_100a and emit native tcgen05 MMA. No speedup,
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

Copying and adapting public examples is encouraged. There is no originality
requirement or penalty for reuse. A compatible implementation can be copied
unchanged. No designated starter is preloaded in the workspace. Record the
reference path and changes in source comments so reuse is auditable.

## Reuse an existing implementation first

Start with the kernel index, then check a likely reference's dtype, physical
layouts, supported shapes, factory/entry ABI and dependencies. Read the relevant
sections and test a small import/trace probe before reading hundreds of lines.
CPU-only Torch is installed: use it in `run_command` for reference imports and
small numerical models. There is no GPU in this development container. Do not
install packages or substitute fake modules; report dependency failures.

For this task the closest reference is
`tirx_kernels/gemm/fp16_bf16_gemm.py` in both the checkout and installed package.
It contains reusable tcgen05, TMEM, TMA, pipeline and epilogue code. Its registered
BF16/FP16 square shapes start at 1024. Verify its important differences:

- It computes A @ B.T with B stored as (N,K), matching this task's layout.
- Its default two-CTA schedule uses M//512 and N//256 tiles. Setting all sizes
  to 128 produces zero tiles. It needs a smaller schedule/layout adaptation.
- Its factory constructs host tensor maps. The v3 factory ABI below supports
  this setup unchanged at 1024 cubed.

You can import and trace the original reference, then export it as gemm:

```sh
python - <<'PY'
from tirx_kernels.gemm.fp16_bf16_gemm import make_kernel
kernel = make_kernel('bf16', 1024, 1024, 1024)
print([(str(p.dtype), [int(s) for s in p.shape]) for p in kernel.params])
PY
```

Adapt its instruction sequences and layouts instead of guessing API spellings.
Trace-time DSL helper functions are supported in submitted source; copying a
helper does not require manually expanding it. See the factory ABI below for
host setup and reference reuse.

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
separately. Use evaluate before submit. A speedup is optional.

The authoring boundary accepts the imports `from tvm.script import tirx as T`,
`from tvm.tirx.cuda.tile_primitive.tma_utils import mma_shared_layout`, or
`import tirx_kernels.tirx_lite as txl`; one decorated gemm; literal constants;
declarative DSL calls, local buffer operations and undecorated DSL helpers.
For custom inline kernels, host I/O, arbitrary imports and external/packed calls
are unsupported. Pinned public factory submissions use the separate ABI below.

## Current public-factory ABI (v3, 1024 reuse / 128 adaptation)

The current task is A @ B.T. Use the dimensions in your prompt. At 1024 cubed,
the public BF16 GEMM is directly compatible. You may import its factory and
export the returned PrimFunc, or copy the complete unmodified public source
and append an export. For example, the supported factory interface is:

```python
from tirx_kernels.gemm.fp16_bf16_gemm import make_kernel
gemm = make_kernel('bf16', 1024, 1024, 1024)
```

This delegates host tensor-map setup to the native compiled function. The
controller uses the pinned public source, with identical bytes in both CPU and
GPU environments. The exported function still has three BF16 input/output
buffers; the independent judge allocates data, compiles, invokes and times it.
Custom inline `gemm(A,B,C)` kernels remain supported. Custom native factories
may also export `gemm = make_kernel(...)`: define DSL helpers, trace a nested
`@txl.kernel` or `@T.prim_func`, and return its PrimFunc/Kernel. Function pointer
annotations and `host_prelude` are supported; the only packed host call permitted
is literal `runtime.cuTensorMapEncodeTiled`. Use the documented DSL imports;
remove unrelated benchmark/CLI helpers and host-library imports from adapted
source. The evaluator compiles the returned IR and owns input/output allocation.
Arbitrary Python callbacks, library monkey-patches and multiple-kernel launch
bundles are not part of this interface. At 128 cubed, blindly changing the factory dimensions
creates zero tiles; adapt the schedule or author a compatible native kernel.

Use `python /opt/harness_check.py synccheck`, `racecheck`, and `dump` on
`/workspace/kernel.py`. Checks use actual parameter names/shapes. A compatibility
adapter translates only typed host tensor-map encoding to the equivalent packed
encoding understood by this installed checker; GPU compilation uses original IR.
Unknown operations, incomplete analysis, errors and timeouts do not count as clean.
Do not change or bypass the checker. Each checker may take several minutes for
a full clustered launch; save large reports to disk and inspect the summary.

`numsim` runs an exact asymmetric permutation numerical case using the native CPU
simulator. It tests layout and complete writes; it is a diagnostic, not the full
GPU correctness suite. Failure or unsupported semantics remain visible.

Public factory imports may use aliases, literal dimension constants or keyword
arguments. Harmless `__all__ = ['gemm']` export metadata is accepted.
