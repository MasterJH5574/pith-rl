# BF16 128×128 matrix multiplication on B200

The first kernel candidate, `candidates/v001/kernel.py`, compiled and passed all
checks. No subsequent kernel candidate or performance optimization was attempted.

The kernel computes `C = A @ B.T` with contiguous row-major BF16 inputs and output,
all of shape `[128,128]`. It launches 128 CTAs of 128 threads. CTA `i`, thread `j`
owns `C[i,j]`, accumulates 128 products with `fma.rn.f32`, then converts once with
`cvt.rn.bf16.f32`. Inputs are read-only; every output element has exactly one writer.
There is no shared memory, asynchronous operation, or barrier.

For the compiled TIRx entry point, pass flattened views of the three contiguous
matrices: `module["matmul_128"](a.flatten(), b.flatten(), c.flatten())`.
The supplied remote runner demonstrates loading and calling the saved native module.

## Validation

- Native compilation: `sm_100a`, TIRx pipeline and CUDA compiler; exported `kernel.so`.
- Harness Synccheck: **clean**, zero findings, full 128-CTA / 512-warp launch.
- Harness Racecheck: **clean**, zero findings, same full launch. Checker inputs
  are flat NumPy BF16 zero arrays; control flow and addresses are data-independent.
- Actual GPU: **NVIDIA B200**, compute capability 10.0, exclusively via the native
  kcoral Python client at `http://127.0.0.1:8901`.
- Ten cases: normal random seeds 0/1/7/42, zeros, ones, left identity, right
  identity, signed integers, and scaled/transposed data. Each case ran twice
  with different initial output contents (NaNs and -321), for 20 kernel launches.
- Every case had **zero differing elements and zero maximum absolute error**
  against `(A.float() @ B.float().T).to(bfloat16)` on both CPU and GPU, with
  TF32 disabled on the GPU. The runner allows `rtol=0.008, atol=0.001` for
  differences in FP32 reduction order; none were observed in these cases.
- Input bit patterns were preserved; all 16,384 output elements were written;
  output allocation guards were unchanged; repeats were bitwise identical.

NumSim was not needed because there was no numerical mismatch. Compute Sanitizer
was not triggered because no unresolved synchronization or race issue remained.
No local GPU execution or performance profiling was performed. Local processes
had `CUDA_VISIBLE_DEVICES=''` throughout compilation and validation.

## Artifacts and reproduction

See `candidates/v001/commands.md` for commands, attempts, and results. The
`artifacts` subdirectory contains the generated CUDA (`kernel.cu`), generated
PTX (`kernel.ptx`), native compiled module (`kernel.so`), TIR (`kernel.tir`),
structured checker reports, and the full kcoral response (`remote_result.json`).
The PTX was derived from the generated CUDA by the harness source-dump tool;
the remote execution used the locally compiled and exported module unchanged.
`SHA256SUMS` records source and artifact digests.

## Resolved environment and adapter failures

1. `import tirx` failed with `ModuleNotFoundError`; this installation exposes
   TIRx through `tvm.tirx`. Installed `tvm`, `tirx_kernels`, `tirx_harness`, and
   `kcoral` imported successfully.
2. Bare `matmul_128.compile()` failed with `ValueError: No CUDA architecture was
   specified or GPU detected` despite the kernel's architecture annotation.
   An explicit `with matmul_128.target():` context around compilation resolved
   the compiler callback's target lookup. `compile_initial.log` preserves the
   traceback; `check_initial.py` preserves the original adapter.
3. The initial checker bindings used CPU Torch tensors. Both checkers rejected
   them with `NumSimExecutionError: native analysis input 'A' must be a NumPy
   array`. Switching to flat NumPy arrays with `ml_dtypes.bfloat16` resolved
   this adapter error. Both original logs and adapter snapshots are retained.

These failures required no changes to the kernel source. Final compilation,
source dump, diagnostics, and remote execution all succeeded.
