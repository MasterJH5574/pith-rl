# First correct candidate: candidate_01

The single kernel candidate was authored from scratch in `kernel.py` and was never revised. It compiled natively for `sm_100a` and passed actual GPU correctness on an NVIDIA B200 (compute capability 10.0), accessed only through the native kcoral Python client at `http://127.0.0.1:8901`. No local CUDA device was used. Work stopped after this first correct kernel; no performance optimization or timing campaign was performed.

## Implementation

128 CTAs, one 32-thread warp per row. Lanes below the row's valid window length calculate one Q/K dot product each, with serial FP32 FMA accumulation over 64 BF16 components, then scale by 1/8. The scores occupy 17 FP32 shared-memory slots. A CTA barrier precedes score consumption. Each lane computes the window maximum, accumulates `exp(score - maximum)` and two weighted V components in FP32, divides by the denominator, rounds to BF16 and stores two disjoint output columns. The window starts at `max(0, row - 16)` and ends at the current row. Only initialized score slots and valid input indices are accessed. The generated code reserves 68 bytes of dynamic shared memory. Inputs must be distinct from the output; the tests use separate contiguous BF16 [128,64] allocations.

## Numerical evidence

[numerical.json](reports/numerical.json) and [numerical.log](reports/numerical.log): **9/9 passed**, all 8192 outputs per case checked with `abs(actual-reference) <= 0.01 + 0.01*abs(reference)`. All outputs were initially NaN and were finite afterward. Every input was compared with its GPU-side clone and preserved exactly.

The independent CPU reference uses FP64 dense QK matrix multiplication, an explicit causal sliding-window mask, Torch softmax, dense multiplication by V, and final BF16 rounding. Inputs are already BF16. Uniform cases are also cross-checked with direct per-window V averages. The GPU kernel uses FP32 throughout accumulation.

| Case | Maximum absolute error |
| --- | ---: |
| Random seed 42 | 0.00006103515625 |
| Random seed 7 | 0 |
| Random seed 123 | 0.0000002384185791015625 |
| Random seed 2026 | 0 |
| Uniform zero scores, row/column-coded V | 3.469446951953614e-18 |
| Uniform scores +131072 | 3.469446951953614e-18 |
| Uniform scores -131072 | 3.469446951953614e-18 |
| Extreme peaked scores, alternating earliest/latest allowed maximum | 0 |
| Extreme scores with tied maxima | 3.469446951953614e-18 |

The largest error consumed 0.00605 of its allowed tolerance. The report explicitly records rows 0, 1, 15, 16, 17, 18, 126 and 127, while checking every row. Tiny uniform-case residuals arise from dense FP64 softmax/matmul cancellation around exact zero; direct averages and kernel outputs agree within the required tolerance.

[remote_execution.json](reports/remote_execution.json) records the completed native-client GPU request `ec34af5a-d2c2-403c-bd62-fc45978a5ddf`, with no remote error or stderr. [server_health.json](reports/server_health.json) records the target and installed remote versions. The saved GPU output archive also contains the actual GPU name and capability.

## Diagnostic evidence

- [Synccheck JSON](reports/synccheck.json), [log](reports/synccheck.log): **clean**, zero findings; full 128-CTA launch; 128 verifier states/transitions; complete within the checker's documented bounds, no incomplete conditions.
- [Racecheck JSON](reports/racecheck.json), [log](reports/racecheck.log): **clean**, zero findings; full launch; 118712 semantic memory accesses; global/shared/TMEM ordering and bounds checked by the native engine.

Both checkers used random seed 42 and a NaN-filled output. Memory addresses, predicates, loop bounds and synchronization depend only on CTA/lane indices, not tensor values, so this invocation exercises every window length and the complete memory/synchronization control flow. These are bounded harness analyses, not claims of exhaustive hardware scheduling verification. No numerical mismatch or unexplained synchronization defect remained, so the skills' conditional NumSim and device Compute Sanitizer escalation paths were not needed or run. There are no unresolved failures or incomplete requested checks.

## Compilation and artifacts

- Source: [kernel.py](kernel.py)
- Pre-lowering TIRx: [kernel.tir](artifacts/kernel.tir)
- Generated CUDA: [kernel.cu](artifacts/kernel.cu)
- Generated PTX: [kernel.ptx](artifacts/kernel.ptx)
- Executed native library: [kernel.so](artifacts/kernel.so)
- Additional source-dump artifacts: [kernel.cubin](artifacts/kernel.cubin), [kernel.sass](artifacts/kernel.sass), [kernel.ptxas.log](artifacts/kernel.ptxas.log)
- Compilation: [compilation.json](reports/compilation.json), [compilation.log](reports/compilation.log)
- Reproducible cases and references: [inputs_and_reference.pt](artifacts/inputs_and_reference.pt)
- Saved actual GPU outputs: [gpu_outputs.pt](artifacts/gpu_outputs.pt)
- Commands, attempts and outcomes: [commands.md](commands.md)
- Content hashes: [manifest.json](manifest.json)

The native library was compiled by the TIRx CUDA callback (NVRTC). `tirx_harness.dump_kernel.dump_module` extracted its generated CUDA and used explicit `sm_100a` NVCC/ptxas to produce the separately saved PTX/cubin/SASS. The exported `.so` is the artifact actually executed remotely. Source-dump ptxas reported 44 registers, one barrier, no spills and no stack allocation.

## Resolved adapter failures

All failed adapter versions and logs are retained. None required changing the kernel.

1. Synccheck and Racecheck rejected CPU Torch bindings because the harness accepts NumPy arrays. Converting already BF16-rounded values to `ml_dtypes.bfloat16` NumPy arrays fixed both; the same seed/full launch then passed.
2. The first compile adapter passed the target but did not enter its context. The NVRTC callback failed with `No CUDA architecture was specified or GPU detected`. Entering the explicit target context, following the installed runner pattern, fixed native compilation with local GPUs hidden.
3. A CPU-only reference self-check demanded bitwise equality between dense uniform softmax and exact averaging. The maximum discrepancy was 3.47e-18 near zero. The check now uses the requested tolerance; this failure occurred before GPU execution.
4. GPU execution completed, but local restricted deserialization rejected Torch's `TorchVersion` metadata object. The final adapter allows this specific metadata type to read the saved result and emits version strings for future requests. Numerical validation reused the saved successful GPU request, without a second GPU launch.
