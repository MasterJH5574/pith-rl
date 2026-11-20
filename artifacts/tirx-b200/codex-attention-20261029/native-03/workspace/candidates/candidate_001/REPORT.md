# First correct kernel: candidate_001

The sole kernel candidate is unchanged from the interrupted process. It compiled
natively using nvcc for `sm_100a` and executed on **NVIDIA B200** through the native
kcoral Python client at `http://127.0.0.1:8901`. No local CUDA device was used.
No further candidate or performance optimization was attempted after correctness.

## Implementation

- Source: [kernel.py](kernel.py), from scratch in TIRx-lite; traced IR: [kernel.tir](kernel.tir).
- Four CTAs, 32 threads each; one thread owns each of 128 rows.
- Each row reads only keys/values at `max(0,i-16) <= j <= i`.
- BF16 loads widen exactly to FP32. Dot products use FP32 FMA and scale by 1/8.
- Subtract the maximum allowed score, exponentiate using `ex2.approx.ftz.f32`
  with the log2(e) factor, and normalize in FP32. Invalid offsets have zero weight.
- Value accumulation uses FP32 FMA; output converts with round-to-nearest BF16.
- No shared memory, atomics, barriers, or inter-thread communication.
- Source SHA256: `7c2bb620ab920895e760670d1bedcd5e9544c4c0d16d557013f717332a697c78` (also checked in the remote report).

## Native compilation and generated code

Compilation: **PASS**, nvcc, target `sm_100a`; reported compile duration
0.955 seconds. Execution environment: TVM 0.27.0,
Torch 2.14.0+cu132, CUDA 13.2.

- [Generated CUDA](generated/attention.cu)
- [Generated PTX](generated/attention.ptx), generated from that CUDA with nvcc
- [Compilation / GPU command and output](native_gpu_attempt2.log)
- [Remote execution metadata](remote_execution.json), request `17cab718-4f5a-49d9-bbe0-3c1e7dfd5706`
- Source dump used the installed harness helper, copied unchanged into the
  remote job because the worker does not have the harness package installed.
  The helper is preserved in [validation_versions/dump_kernel.py](validation_versions/dump_kernel.py).

## Numerical validation

**PASS: 10 cases, 20 launches**, every output element checked at
`abs(actual-reference) <= 0.01 + 0.01*abs(reference)`.
Reference inputs first round to BF16; the independent CPU reference uses dense
float64 QK matmul, a full causal/window mask, stable softmax, float64 value matmul,
and final BF16 rounding. Uniform cases additionally cross-check direct window means.

Each case runs with output initialized to NaN and again to -999. Every output
was finite; Q/K/V remained bitwise unchanged; guard regions before/after the
contiguous output stayed intact. This includes all rows, especially 0, 15, 16,
17, and 127. Boundary impulses test tokens entering/leaving the window.
Extreme cases cover scores from -147456 through +131072, all-negative scores,
positive ties, alternating signs, and large random scores.

| Case | Maximum absolute error | Result |
| --- | ---: | --- |
| random_0 | 0 | PASS (2 launches) |
| random_1 | 0 | PASS (2 launches) |
| random_42 | 0 | PASS (2 launches) |
| random_20261029 | 1.49011612e-08 | PASS (2 launches) |
| uniform_zero_boundary | 8.94069672e-08 | PASS (2 launches) |
| uniform_nonzero_boundary | 8.94069672e-08 | PASS (2 launches) |
| extreme_mixed_sign | 1.86264515e-08 | PASS (2 launches) |
| extreme_all_negative | 0 | PASS (2 launches) |
| extreme_positive_ties | 8.94069672e-08 | PASS (2 launches) |
| extreme_random | 0 | PASS (2 launches) |

- [Numerical report](numerical_report.json)
- [Case metadata](cases.json), [exact BF16 inputs and reference bits](cases.npz)
- [Actual GPU output bits for every launch](outputs.npz)
- Reproducible oracle: [../../make_cases.py](../../make_cases.py)
- Remote adapter: [../../validate_remote.py](../../validate_remote.py)

## TIRx diagnostic results

- **Synccheck: CLEAN**, zero findings, full 4-CTA/4-warp launch.
  [Report](synccheck.json), [exact command/output](synccheck_numpy.log).
- **Racecheck: CLEAN**, zero findings, full launch,
  63304 semantic memory accesses reported.
  [Report](racecheck.json), [exact command/output](racecheck_numpy.log).
- Both use CPU NumPy BF16 bindings for seed 20261029. All branches/addresses
  depend only on row/loop indices, so the checked full launch includes every
  boundary and does not have input-value-dependent synchronization paths.
- There are no incomplete or review verdicts. NumSim and Compute Sanitizer were
  not run: there were no remaining numerical mismatches or synchronization/race
  findings requiring the debug skill's follow-up tools. No performance check
  or benchmark was requested or run.

## Interrupted and failed validation attempts

The kernel itself had no compilation failure or numerical failure.
Validation setup failures are retained rather than hidden:

1. `synccheck.log` and `racecheck.log`: interrupted initial attempts; only command
   headers, no verdict. They are not counted as passes.
2. `synccheck_resume.log` and `racecheck_resume.log`: adapter passed Torch tensors;
   harness raised `NumSimExecutionError: native analysis input 'Q' must be a NumPy array`.
   Corrected only the adapter to use NumPy BF16 and reran the same seed/full launch;
   both then passed. Original adapter retained in `validation_versions/check_candidate_v1.py`.
3. `make_cases.log`: exact equality between two independent uniform-score oracles
   rejected float64 cancellation residuals up to 1.67e-16. Changed only that
   auxiliary oracle cross-check to absolute tolerance 1e-12; user kernel tolerance
   remains atol=rtol=0.01. Passing rerun: `make_cases_v2.log`; old script preserved.
4. `native_gpu.log` / `remote_execution_attempt1.json`: remote worker lacked
   `tirx_harness`, so the job failed before kernel compilation. Uploaded the installed
   standalone source-dump helper with the job. Passing rerun: `native_gpu_attempt2.log`.
   Original adapter retained in `validation_versions/validate_remote_v1.py`.

All required checks are now complete. These were adapter/environment issues,
not checker defects; no tool bug or unresolved failure remains.

## Reproduction

Run from the workspace using
`/var/tmp/ruihangl-codex-attention-20261029/native-env/bin/python`:

```text
python make_cases.py
python check_candidate.py synccheck
python check_candidate.py racecheck
python validate_remote.py
```

The logs listed above contain the actual absolute interpreter commands, UTC
start times, captured outputs, exit codes, and elapsed times. The wrapper is
[../../run_logged.py](../../run_logged.py). Reruns overwrite the corresponding
JSON/artifacts; use new log paths to retain each subsequent run.
