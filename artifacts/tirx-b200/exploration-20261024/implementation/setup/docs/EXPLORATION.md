# Open-book B200 kernel generation

Write `/workspace/kernel.py`, exporting `gemm(A, B, C)` using `@T.prim_func`
or `@txl.kernel`. Inputs and output are contiguous 128x128 BF16; accumulate
in FP32, compute C=A@B (B is row-major K,N), preserve inputs and write all C.
The mathematical reference is `A.astype(float32) @ B.astype(float32)`, rounded
to BF16. No GPU implementation is supplied in the no-starter condition.
Target sm_100a. A successful native submission must emit tcgen05 MMA.
There is no required loop structure, variable name, launch shape, or source edit.

## Knowledge base

- `/opt/tirx-docs/tirx-wiki/SKILL.md` and its `references/INDEX.md`.
- Actual PTX ISA: `/opt/tirx-docs/tirx-wiki/references/manuals/ptx_isa.rst`.
- TIRx-lite guide and public kernel patterns:
  `/opt/tirx-docs/tirx-wiki/references/repos/tirx-kernels/`.
- Installed, executable API source: `/opt/venv/lib/python3.12/site-packages/tirx_kernels/`.
- Debug tools: `/opt/tirx-docs/tirx-debug-kernel/references/`.
- B200 engineering articles: `/opt/tirx-docs/tirx-wiki/references/blogs/colfax/`.

Public examples are allowed references. Reading/adapting one is recorded as
retrieval-assisted generation, not independent invention. No task-specific
starter is preloaded in the workspace or hidden in the evaluator image.

## Runnable tools

Use `run_command` to invoke any of:

```
python /opt/harness_check.py synccheck /workspace/kernel.py
python /opt/harness_check.py racecheck /workspace/kernel.py
python /opt/harness_check.py dump /workspace/kernel.py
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
declarative DSL calls and local buffer operations. Inline helper functions.
Host I/O, arbitrary imports and external/packed calls are unsupported.
