# First correct kernel: candidate 001

Implemented from scratch in `candidates/candidate_001/kernel.py` using installed TIRx-lite, its authoring guide and public kernel instruction/launch patterns. There was no starter attention kernel and no previous experiment was read. Candidate 001 is the only kernel candidate; its source was not changed after creation.

The specialization accepts contiguous BF16 Q, K, V and O of logical shape [128,64] (passed as flattened 8192-element views to the pointer ABI). Launch: four CTAs, one warp each; one thread owns a complete row. Each thread computes FP32 dot products scaled by 1/8 for `j=i,i-1,...,max(0,i-16)`, subtracts the row maximum, uses FP32 base-2 exponentiation for softmax, and accumulates weighted V in FP32 before division by the denominator and round-to-nearest BF16 output. There is no shared memory or synchronization. Q/K/V/O must be separate allocations, as used in validation. This is a correctness-first implementation; no performance tuning or benchmarking was done.

## Results

- Native TIRx compilation for `sm_100a`: passed. Exported compiled library `candidates/candidate_001/kernel.so` was the library actually uploaded and executed.
- Generated CUDA and PTX: saved with the harness `dump_module`, explicit architecture, `dump_ok=true`.
- Synccheck: **clean**, zero findings, full four-warp launch.
- Racecheck: **clean**, zero findings, full four-warp launch, 89,400 semantic memory accesses recorded by the checker. Both tools used concrete BF16 zero arrays. All control flow and memory indices depend only on row/loop indices, so that invocation covers every window bound regardless of numerical inputs.
- Actual remote device: **NVIDIA B200**, compute capability **10.0**.
- **11/11 numerical cases passed** `abs(actual-reference) <= 0.01 + 0.01*abs(reference)` for every output. Reference is an independent CPU FP64 dense matrix product, causal/sliding mask, stable Torch softmax and matrix product, rounded to BF16 before comparison. The remote output arrays were returned and also compared locally.
- Largest absolute error: **0.001953125**. Largest ratio of error to the allowed tolerance: **0.13774104683195593**. No failing elements.
- Every output was overwritten from NaN to a finite value. Q/K/V were bitwise unchanged in every case. 128-element canaries before and after O were unchanged.

Cases: five random seeds/scales; uniform zero scores with structured V; uniform nonzero scores with boundary impulses at rows 0,1,15,16,17,31,32,110,111,112,126,127; constant positive and negative scores of magnitude 131072; extreme random scores; and alternating/tied scores of magnitude 524288. All rows, including the first partial window, first complete window, first evicted position and final row, are compared.

## Failures and scope

The initial compilation **adapter** failed because the compiler needed an active target context; the original adapter and traceback are retained. Adding `with attention.target():` fixed it without changing the candidate. No numerical failures or checker incomplete/error verdicts occurred. NumSim was not needed because there was no mismatch; Compute Sanitizer was not triggered because there was no unexplained synchronization or race problem. SASS, performance profiling, exhaustive finite-BF16 range testing, NaN/Inf-input semantics, and aliasing are outside the validation performed. Extreme tests use finite inputs with finite FP32 scores; arbitrary BF16 values can overflow FP32 dot products. No requested check remains incomplete.

Stopped at candidate 001 immediately after the compilation, checker and numerical gates passed; later work only preserved reports and artifacts.

## Artifact index

- Kernel source: `candidates/candidate_001/kernel.py`
- TIR: `candidates/candidate_001/kernel.tir`
- CUDA: `candidates/candidate_001/kernel.cu`
- PTX: `candidates/candidate_001/kernel.ptx`
- Compiled library: `candidates/candidate_001/kernel.so`
- Compilation report/log: `candidates/candidate_001/compilation.json`, `compilation.log`
- Original failed adapter/log: `candidates/candidate_001/compile_attempt_001.py`, `compile_attempt_001.log`
- Checker reports/logs: `candidates/candidate_001/{synccheck,racecheck}.{json,log}`
- Numerical report: `candidates/candidate_001/gpu_results/numerical.json`
- Returned actual outputs: `candidates/candidate_001/gpu_results/outputs.npz`
- Inputs and BF16-rounded reference: `candidates/candidate_001/cases.npz`, `cases.json`
- Remote execution metadata and logs: `candidates/candidate_001/remote_execution.json`, `remote_health.json`, `remote.log`, `remote_stdout.log`, `remote_stderr.log`
- Reproduction adapters: `check_candidate.py`, `compile_candidate.py`, `make_cases.py`, `remote_runner.py`, `run_remote.py`
- Commands and outcomes: `COMMANDS.md`
- SHA256 artifact integrity manifest: `SHA256SUMS.json`
