# BF16 128 × 128 matmul on B200

The first compiled, correct kernel is **[candidates/v003/kernel.py](candidates/v003/kernel.py)**.
It computes `C = (A.float() @ B.float().T).to(torch.bfloat16)` with FP32
accumulation. All buffers are distinct contiguous row-major BF16 `[128,128]`.
There are 128 CTAs of 128 threads: CTA `i`, thread `j` computes `C[i,j]`
by reducing `A[i,k] * B[j,k]` over all 128 `k`. Each output has one writer;
inputs are read-only. No shared memory, barriers, atomics, or tensor cores.
No performance optimization or benchmarking was performed.

Native compilation used the TIRx pipeline and NVRTC for `sm_100a`, with an
actual cubin launched on **NVIDIA B200, compute capability 10.0**, through the
native kcoral Python client at `http://127.0.0.1:8901`. Local CUDA devices were
hidden in every execution/check command; all GPU work ran remotely.

## Results and artifacts

- [Correctness results](artifacts/v003/correctness.json): 13 cases, **zero
  differing elements** against CPU Torch FP32 matmul rounded to BF16. Five
  independent random seeds, zeros, ones, both identity orientations, signed
  integers, cancellation, and small/large scales; 16,384 outputs per case.
  Both inputs were preserved, every NaN-poisoned output was overwritten, and
  guards on both sides of C were unchanged. The same random case also passed
  a rerun after filling C with 19. The runner's acceptance threshold is
  `rtol=0.008, atol=1e-5`; observed errors were exactly zero in every case.
- [Native compilation/execution log](logs/v003-remote.log) and
  [request metadata](artifacts/v003/remote_execution.json).
- Generated [CUDA](artifacts/v003/kernel.cu), [PTX](artifacts/v003/kernel.ptx),
  and the executed [cubin](artifacts/v003/kernel.cubin), all from the first
  successful compilation callback. PTX was generated from that same CUDA.
- [Compute Sanitizer memcheck](artifacts/v003/memcheck.json): exit 0,
  **ERROR SUMMARY: 0 errors**; same 13 cases and same-case rerun passed.
- Local harness Synccheck/Racecheck both aborted with missing `sym.Analyzer`;
  neither returned a verdict. Remote recovery failed because `tirx_harness`
  is not installed there. [Bug report and executed minimal reproducer](bugs/checker-environment-mismatch.md).
- [Manifest](artifacts/v003/sha256.json) identifies the successful kernel,
  validation runner, and native artifacts.

## Candidate history

| Candidate | Outcome | Evidence |
|---|---|---|
| v001 | Tracing failed: fixed shape passed to callable-only `shape=` | `logs/v001-trace.log` |
| v002 | Shape syntax corrected; installed TIRx-lite/TVM API mismatch during tracing | `logs/v002-trace.log`, `bugs/tirx-lite-environment-mismatch.md` |
| v003 | Direct TIRx version; first native compilation succeeded and all GPU cases passed | `logs/v003-remote.log` |

The first remote runner attempt used an obsolete target string rejected by
remote TVM **before compilation**. The runner was corrected to a target dict;
the kernel was unchanged. Original runner, log, and request metadata are
preserved as `artifacts/v003/remote_validate_attempt1.py`,
`logs/v003-remote-attempt1.log`, and
`artifacts/v003/remote_execution_attempt1.json`.

## Reproduction commands

Run from this workspace with the requested interpreter. The saved logs and
JSON files contain the outputs of these executed commands. Re-running the
runners overwrites their current result files; copy them first if retaining
another run.

```sh
# Trace each preserved candidate (v001/v002 fail as described above).
CUDA_VISIBLE_DEVICES='' /tmp/ruihangl-b200/harness-env/bin/python -c 'import runpy; print(runpy.run_path("candidates/v001/kernel.py")["matmul_128"].func)'
CUDA_VISIBLE_DEVICES='' /tmp/ruihangl-b200/harness-env/bin/python -c 'import runpy; print(runpy.run_path("candidates/v002/kernel.py")["matmul_128"].func)'
CUDA_VISIBLE_DEVICES='' /tmp/ruihangl-b200/harness-env/bin/python -c 'import runpy; print(runpy.run_path("candidates/v003/kernel.py")["matmul_128"])'

# Local harness checks; both abort in this environment.
CUDA_VISIBLE_DEVICES='' /tmp/ruihangl-b200/harness-env/bin/python check.py synccheck
CUDA_VISIBLE_DEVICES='' /tmp/ruihangl-b200/harness-env/bin/python check.py racecheck

# Native remote compilation, GPU validation, and artifact capture.
CUDA_VISIBLE_DEVICES='' /tmp/ruihangl-b200/harness-env/bin/python remote_validate.py v003

# Remote CPU-only harness recovery attempt (package missing remotely).
CUDA_VISIBLE_DEVICES='' /tmp/ruihangl-b200/harness-env/bin/python remote_checks.py

# Actual remote GPU Compute Sanitizer validation.
CUDA_VISIBLE_DEVICES='' /tmp/ruihangl-b200/harness-env/bin/python remote_sanitize.py
```

The standalone `matmul_128` PrimFunc can be compiled with
`tvm.compile(matmul_128, target=tvm.target.Target({'kind': 'cuda', 'arch': 'sm_100a'}), tir_pipeline='tirx')`
and invoked as `compiled(A, B, C)` on the remote GPU. See the complete native
client adapter in [remote_validate.py](remote_validate.py).
