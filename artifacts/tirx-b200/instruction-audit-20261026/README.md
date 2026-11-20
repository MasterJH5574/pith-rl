# Instruction use and planned-test availability

Audit of the current unrestricted 128³ BF16 NT GEMM study. Counts refer to
verified correct episode outputs, not all attempts or deduplicated implementations.

| Model / harness | Correct outputs | With tcgen05 |
|---|---:|---:|
| Qwen3.8-27B / own controller (both profiles) | 3 | 0 |
| DeepSeek Flash / own controller, neutral | 5 | 0 |
| DeepSeek Flash / Codex | 4 | 0 |
| DeepSeek Flash / DeepSeek Harness | 5 | 0 |
| DeepSeek Flash / own controller, minimal neutral | 4 | 0 |
| DeepSeek Flash / own controller, short diagnostic | 5 | 0 |

No Qwen-through-Codex or Qwen-through-DeepSeek-Harness condition was run in
this study. The latter harness comparison used DeepSeek Flash throughout.
All 23 successful API outputs also lack mma.sync, WGMMA and WMMA in the
matching generated CUDA. [Source hashes and generated-code audits](deepseek-instructions.json)
match fresh independent correctness reports. [Qwen audit](../baseline-cleanup-20261026/qwen-instructions.json).

The task stops at first correctness and requires no speedup. At 128³, scalar
implementations can beat the particular native-MMA timing reference: measured
Codex outputs took 3.34–11.46 us and DeepSeek Harness outputs 3.46–19.48 us,
versus roughly 39 us for that reference. This does not establish best possible
performance or inability to use tensor cores. Larger GEMM and an optimization
phase would test performance incentives without imposing an instruction mandate.

## Availability for planned tests

[Timestamped availability](availability.json) and [GPU inventory](gpu-inventory.csv):
GPUs 0–5 have resident vLLM processes. GPU 6 has no listed job but a fresh
CUDA allocation failed (devices busy or unavailable). Therefore the local Qwen
reliability batch cannot start under the idle-device policy.

The separate B200 evaluation service was idle and passed a real CUDA computation
inside its normal isolated worker: [probe](judge-compute-probe.json).
DeepSeek API inference needs no local inference GPU; its next attention pilot
still requires implementation/validation of the attention evaluator adapter.
The initial availability probe used an unsupported entry filename and was rejected
before GPU execution; it is retained in judge-availability.json. The second probe
used the supported trusted probe entry and passed. No model rollout was launched.
