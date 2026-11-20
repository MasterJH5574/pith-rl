# Continued optimization: completed runs

All experiments finished November 1, 2026, at **8:18 p.m. America/New_York**.
Both model batches exited successfully. All six acquisition episodes reached first
correctness; all **12 optimization continuations** finished with an independently
rechecked correct incumbent. This includes two Qwen branches that retained their
original kernel, so completion/correctness does not mean optimization succeeded.

Each pair forks the same first-correct workspace and full conversation, with up
to 32,768 additional generated tokens per arm. One arm receives latency feedback;
the other also receives NCU hardware counters. There is no instruction mandate,
cross-episode memory, or context compaction in these trials.

| Model / replicate | First correct, µs | Latency feedback, µs (speedup) | Profiling feedback, µs (speedup) |
|---|---:|---:|---:|
| deepseek-301-resumed | 6.959 | 2.527 (2.75×) | 2.050 (3.40×) |
| deepseek-302 | 19.491 | 3.147 (6.19×) | 2.234 (8.73×) |
| deepseek-303 | 78.508 | 2.061 (38.08×) | 2.075 (37.84×) |
| qwen-301-resumed | 1174.777 | 5.763 (203.84×) | 1169.635 (1.00×) unchanged source |
| qwen-302 | 71.405 | 5.602 (12.75×) | 2.982 (23.94×) |
| qwen-303 | 3.421 | 3.164 (1.08×) | 3.422 (1.00×) unchanged source |

Speedups are relative to each episode's first-correct kernel, not an optimized
reference. Tiny timing differences for unchanged source are not improvements.

## Observations

- **DeepSeek:** all six continuations improved latency. Five final kernels use
  `mma.sync`; none uses `tcgen05.mma`. All three first-correct kernels lacked these
  MMA instructions. Continued optimization therefore produced tensor-core
  implementations without an instruction requirement.
- **Qwen:** all three latency-only branches improved their incumbent. One profiling
  branch improved; two retained their starting kernel. None of its six final
  kernels uses either MMA instruction family.
- **Profiling is not a consistent win:** DeepSeek's profiling arm is faster in two
  pairs and approximately tied in the third. Qwen's profiling arm is faster in
  one pair and slower in two. With three pairs per model and one small GEMM shape,
  this is exploratory evidence, not proof of a general profiling benefit or harm.
- The last Qwen profiling trace attempted `mma.sync`, received simulator and GPU
  numerical failures, and reverted to its verified SIMT kernel. Failure to retain
  an MMA kernel does not mean it never attempted one.
- DeepSeek submitted within 17,687–28,446 additional generated tokens. Five Qwen
  branches exhausted 32,768 tokens; the last profiling branch submitted at 31,099.
  None terminated at the context limit. Local token/observation alignment checks
  passed for all Qwen acquisition and continuation phases.

The instruction audit matches generated CUDA to the evaluated source hash and
checks inline PTX; it is not a SASS audit. Exact results, generated token counts,
alignment records, and evidence paths are in [completed-results-audit.json](completed-results-audit.json).
The [learnings and next experiments](LEARNINGS.md) summarize the trace review;
the rollout execution itself is complete.

## Execution provenance

A workspace-restoration error interrupted the initial 301 attempts before any
continuation sampling. The exact saved acquisitions were resumed into separate
directories after fixing restoration; originals, failure evidence, and hashes
remain intact. They were not resampled. See
[the amendment](durable-runtime-amendment.json) and each resumed run's
`acquisition-origin.json`. The DeepSeek proxy is stopped; its cost ledger remains.
The inference workers have exited.

## Compaction study

The parallel study completed an offline audit of 24 older Qwen traces and checked
illustrative handoff packets. It has **not tested compacted rollouts**, semantic
fidelity, kernel-quality gains, or generation-cost savings. Its artifacts are in
[compaction-study-20261101](../compaction-study-20261101/). No compaction outcome is
counted among these optimization trials.
