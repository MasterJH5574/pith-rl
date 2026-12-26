# Activating a registry task (SiLU-and-mul, add-RMSNorm, MXFP8, NVFP4, GDN decode/verify/prefill, KDA decode/prefill, grouped FP8 GEMM, GEMM family, GQA attention, MXFP8/NVFP4 GEMM, variable-length GQA prefill, MLA decode)

A registry task (`setup/tirx-b200/tasks/<task>.json`, status `cpu_only`) has its prompt, CPU
oracle, judge worker and guide in this checkout. A run refuses it until the steps below are done
(`task_registry.require_runnable`). The single-head attention task is retired (`tasks/index.json` `retired`): it cannot run, and its recorded results
stay readable by task ID.

Steps 1–3 are CPU only (3 is optional), step 4 uses the judge once, step 5 uses it for nine requests per task.
Status (November 23): the v1 shapes (256/512 rows) were calibrated at 3.6–4.9 µs, too close to
launch overhead, so silu_and_mul, add_rmsnorm and mxfp8_quantize moved to larger v2 shapes
(1536×8192, 1536×4096, 2048×4096), chosen so the judge's per-request oracle work stays near
25 s of its 90 s CPU budget. They are `cpu_only` again until the v2 IDs are calibrated; the v1
entries stay in harness-calibration.json as history. NVFP4 keeps 512×4096 (its oracle is
already about that cost there). Their v2 warm gate times (3612866.1275/.1279/.1283, with the
specifications mounted) are 162.2, 51.1 and 74.4 s, so silu_and_mul's budget is 649 s and the
others stay at 600 s. Step 4 (3612866.1860) passed with the relaxed NVFP4 oracle, and step 5
(3612866.1884/.1912/.1933/.1956, control median) calibrated all four; all four are active.

GDN decode (`gdn_decode`, `gdn_decode_fp32_b200_32_16_128_v1`, November 24) is `cpu_only` with
steps 1–3 done; only step 5 remains (step 4 is for the quantization tasks). Shape: 32 sequences ×
16 heads, q/k/v dimension 128, FP32 state [32,16,128,132] updated in place (column 128 holds the
output, columns 129..131 padding canaries), chosen without reference to any model's configuration.
The state moves 32 MiB in and 32 MiB out per call, about 1.8× the bytes of silu_and_mul v3 (9.7 µs),
so the reference should sit well above launch overhead, while the control's warm CPU gate
(3727406.51: 104.1, 104.4 and 104.1 s) keeps the budget at the 600 s floor. The judge's oracle work
is about 9 s per request (8 cases, measured with Torch on the CPU standing in for the GPU), under
the 25 s target. A batch of 64 would roughly double both (a budget near 830 s), so 32 was kept.
Tolerance: 2^-14 × a forward error bound built from the term magnitudes of the update; measured against that bound (seeds 0–2, every case),
Torch float32 reaches 1.9e-7 of it, butterfly and sequential float32 reductions 5.0e-7 and the same
with every exp/log/rsqrt/reciprocal perturbed by 2^-21 1.1e-6, so 2^-14 (6.1e-5) leaves at least
55× margin; the control under NumSim uses 0.8% of the allowed state error. Calibrate with
`calibrate_registry_task.sh gdn_decode` and the candidate executor
`/mnt/weka/home/hao.kang/pith-rl/task-gdn/workspace/candidate-executor/executor.json`
(`TIRX_ENROOT_CONFIG`), promoted from this checkout after the budget was recorded.

M-grouped FP8 GEMM (`grouped_fp8_gemm`, November 24, `cpu_only`): 4 groups, M 16384 (DeepGEMM's
contiguous layout, 128-row blocks), N 512, K 1024, E4M3 with power-of-two 1x128 / 128x128 scales.
Steps 1–3 are done: its control (a tcgen05 block-scaled port of DeepGEMM's kernel) is clean, its
warm gate is 109.8 s (3727406.98), so the budget is 600 s. Step 5 remains; step 4 does not apply.
GEMM family (November 27; active December 2, see "GEMM-family and GQA calibration" below). The timed shapes are scaled
from the task-set rows so that an optimal kernel takes about 10 µs or more and the judge's oracle
work stays under about 25 s, keeping each row's op, dtypes, layout and scale scheme:
- `gemm_mlp`: BF16 256×8192×4096 (row: M 128–256, N 1024–4096, K 4096).
- `fp8_blockwise_gemm`: E4M3 4096×2048×2048 with grouped_fp8_gemm's 1x128 / 128x128
  power-of-two scales; its oracle imports that oracle's scale code (row: 256×512×1024).
- `gemm_swiglu`: X [4096,2048], W [2048,2048] (gate rows, then up rows), Y = silu(g)·u in FP32
  (row: 512–1024).
- `gemv_decode`: 16×16384×4096 (the row's top corner).
- `grouped_gemm`: BF16, 4 variable-size row segments (M_INDPTR), 4096×2048×2048.
- gemm's shapes `128` (default), `1024` and `2048` (row 2's 1024³ doubled): one oracle, `gemm_oracle.py`, whose
  size each `gemm*_reference.py` names; controls `rl/controls/gemm.py`, `gemm_1024.py` and `gemm_2048.py`.
Warm gate times were first measured on fs-mbz-gpu-225 (3999117.1226/.1229/.1230/.1231/.1267/.1296,
a measurement-only executor on a private f88de extraction) and re-measured on the v11 runtime (see
"v11 budget re-measurement" below). gemm keeps 600 s: it is one budget for every shape. A
dataset row of a non-default shape carries `metadata.shape` (`prepare_data.shape_rows`, e.g.
`gemm_2048.jsonl`). Calibrate each shape with `calibrate_registry_task.sh gemm [--shape 1024|2048]`: until December
23 GEMM had its own worker and a TIRx kernel as baseline (task IDs up to v12); from v13 it runs in `task_worker.py`,
with a PyTorch baseline, as every other task does. All three were timed on December 24.

GQA attention (November 27; the three prefill tasks active December 2, `paged_gqa_decode` December 22): `gqa_window_attention` (8192 × 8 query / 2 KV heads, d 128,
window 256), `gqa_causal_prefill` (1024 × 32 / 8 heads, d 128), `gqa_prefill_d256` (the same with
d 256) and `paged_gqa_decode` (16 sequences × 16 / 4 heads, d 256, 64-position pages, lengths
256..4096). Steps 1–3 are done; step 4 does not apply. The three prefill controls are tcgen05
kernels after the FlashAttention-4 port, the decode control a CUDA-core TIRx-lite kernel. Their
warm gate medians, first measured with a hand-built executor over the v9 image (3999117.1222 and
.1224), were re-measured on the v11 runtime (see "v11 budget re-measurement" below).

GDN multi-token verify (`gdn_verify`, `gdn_verify_fp32_b200_16_4_16_128_v1`, November 27, active November 29):
16 sequences x T = 4 tokens x 16 heads, q/k/v dimension 128. BF16 inputs [16,4,16,...] and a read-only
FP32 initial state S0 [16,16,128,128]. The intermediate state after each token, with its output in a
spare column, goes to S [16,4,16,128,132]; S0 is not written, as in FlashInfer's verify mode with the
state update disabled. The task-set row says "as gdn_decode" (32 sequences). At 32, the CPU checkers
need 16.4-17.8 GiB, above the agent's 16 GiB sandbox, so the row uses 16 sequences. The control
needs 8.3-8.9 GiB there, and a 2048-CTA variant 9.9-11.1 GiB; the estimated optimum is ~11 us (87 MB).
Tolerance: gdn_decode's 2^-14 x forward bound, carried through the tokens (the previous token's
error is decayed and propagated; a flushable decay's absolute allowance is carried separately).
Against it, over seeds 0-2 and every case:
- Torch float32 reaches 1.8e-7.
- Butterfly, 16-lane and sequential reductions reach 5.5e-7.
- With every exp/log/rsqrt/reciprocal perturbed by 2^-21, they reach 1.2e-6, a margin of at least 49x.
The control, a port of tirx_kernels' FlashInfer FP32 MTP warp kernel at tile_v 32, uses 0.8% of the
allowed state error under NumSim. Its warm gate, first 86.9 s on a hand-built v5 executor
(3999117.1284), is 75.5 s on the v11 runtime (see "v11 budget re-measurement" below), so the budget
is 600 s. The judge's oracle work is ~6 s per request. Calibrated and active (see "GDN and KDA
calibration" below).

GDN chunked prefill (`gdn_prefill`, `gdn_prefill_fp32_b200_3_4096_16_128_v1`, November 27, active November 29):
The math is the tirx-harness evolve GDN prefill task's (FlashInfer chunk_gated_delta_rule without
q/k normalization), at 3 sequences of 1000, 2048 and 1048 tokens (TT = 4096), 16 heads, d 128.
Inputs are BF16 q/k/v/a/b, FP32 A_log/dt_bias, int32 CU_SEQLENS and FP32 S0 [3,16,128,128]. OUT is
one byte buffer: BF16 outputs [4096,16,128], then FP32 final states.
Its starting kernel, `gdn_prefill__start_slow_f7006360`, is from its first 20 episodes on v2: 3603.4 µs, 1.17x the reference,
one CTA per sequence and head. Of the other four kernels that passed the GPU there, three have a
real race on the shared rows and one failed a later re-check. In 20 episodes from it one kernel was judged faster:
`gdn_prefill__start_median_72030209`, 2835.0 µs, 0.92x the reference, the same layout with tokens loaded three ahead.
A harder one, `gdn_prefill__start_best_fe931422` (1862.8 µs, 0.61x), splits each head over four CTAs; an episode timed it but never submitted it.

Tolerance: 2^-6 x a forward bound on row 2-norms that relies on the contraction of each token's map
for beta |k|^2 <= 2 (every case keeps it), + half a BF16 ULP on outputs. Measured against it:
- Implementations with BF16 matmul operands and FP32 accumulation (the ports' precision) use at most
  13.7% of it.
- float32 chunked and sequential implementations use 0.2%.
- Wrong kernels (no reset, no initial state, output before update, misplaced decay, l2-normalized
  q/k, skipped token, state dropped between chunks) exceed it 10x to 10^6x.

The control is a single-kernel mma.sync version of the ports' chunked algorithm: the ports'
host-prologue/TensorMap/workspace pipelines do not fit the one-writable-buffer contract or the 100 KB
source limit. It is clean, uses 11% of the tolerance under NumSim, and needs at most 2.4 GiB in the
checkers. Its warm gate, first 115.2 s on the same hand-built executor (3999117.1298), is 118.3 s on
the v11 runtime (see below), so the budget is 600 s. The judge's oracle work is ~15 s CPU per
request at 2 BLAS threads (21.6 s with Torch on the CPU standing in for the GPU). Calibrated and active (see below).

KDA decode and prefill (`kda_decode`, `kda_decode_fp32_b200_32_16_128_v1`; `kda_prefill`,
`kda_prefill_fp32_b200_3_4096_16_128_v1`; November 29, hard probe tasks, active November 29): Kimi Delta
Attention, the gated delta rule with one decay per key channel, g[k] = exp(-exp(A_LOG[h]) *
softplus(A[.., h, k] + DT_BIAS[h, k])), with q/k L2-normalized in the kernel and beta = sigmoid(B),
as Kimi Linear's KDA layer calls it (arXiv 2510.26692; flash-linear-attention fla/ops/kda naive.py
and gate.py, Kimi Linear's softplus gate). The shapes are gdn_decode's and gdn_prefill's: decode
32 sequences x 16 heads, d 128, FP32 state [32,16,128,132] in place (output column 128, canaries
129..131); prefill 3 sequences of 1000, 2048 and 1048 tokens, 16 heads, d 128, BF16 outputs then
FP32 final states in OUT. The gate input A is BF16 per channel ([32,16,128], [4096,16,128]) and
DT_BIAS FP32 [16,128]. Unlike gdn_prefill, the prefill normalizes q and k (as Kimi Linear does),
which also gives beta |k|^2 < 1 for every input. The knowledge base (tirx_kernels 0.1.3) carries
KDA kernels: FlashInfer decode ports (`ported/flashinfer/kda/recurrent_kda_decode_{one_warp,grouped}.py`),
native `kda/kda_decode_multishape.py`, a native packed-varlen forward `kda/kda_forward_portfolio_multishape.py`
(Kimi K3 lower-bound gate) and a cuDNN backward port; their contracts differ from the tasks'.

Decode tolerance: gdn_decode's 2^-14 x forward bound with the decay term per channel (factor
1 + |ln g[k]| each). Against it (seeds 0-2, every case), Torch and NumPy float32 use 0.3% of it,
sequential float32 reductions 0.5%, and with every exp/log/rsqrt/reciprocal perturbed by 2^-21
1.9%, a margin of 51x; BF16 q/k, state or output, a gate per row v, a per-head mean gate or a
per-head dt_bias are rejected. Prefill tolerance: gdn_prefill's row 2-norm bound with the largest
channel decay as the contraction, the row norm restarted from the exact state every 16 tokens and
the per-token errors added in quadrature: KDA's slowest channels keep gmax near 1, and the
worst-case linear sum over 2048 tokens is then larger than the state itself (the first version,
with gdn_prefill's linear sum and 2^-6, accepted any final state). RELATIVE = 2^-8. Share of it
used (seeds 0-2, 8 cases): float32 sequential 2.3e-6 (2^-21-perturbed 1.8e-5), Torch chunked-32
1.4e-4, BF16-operand chunked implementations (16- or 64-token chunks, also with a BF16 final state)
0.14 (margin 7.2x). Wrong kernels need at least: state carried across sequences 2700x, next token's
beta 50x, no initial state 32x, output before update 28x, gate per row v 23x, per-head mean gate
20x, decay after update 7.7x, transposed final state 3.8x, skipped last token 1.8x, u from the
undecayed state 1.5x; unnormalized q/k overflow. The judge's oracle work per request at 2 BLAS threads
is ~1 s for decode and ~14 s of NumPy for prefill (1.8 s per case; 25 s with Torch on the CPU
standing in for the GPU).

Controls: decode is the gdn_decode control with every thread computing its channel's gate
(clean; NumSim uses 0.6% of the allowed state error). Prefill is a single-kernel mma.sync
chunked version in 16-token chunks: intra-chunk decays element by element in FP32, FP32 forward
substitution, BF16-operand products with FP32 accumulation, FP32 state (clean; NumSim uses 10.5% of the output and 1.1% of the state allowance, in line with its BF16 operands).
Warm gates on the v11 runtime (step 4171480.2266, fs-mbz-gpu-103, 4 sandbox CPUs, all clean with the
NumSim cache hit; evidence `/mnt/weka/home/hao.kang/pith-rl/tasks-kda/repo/workspace/cpu-gate-budget/`
`4171480.2266-<task>`): decode 52.1, 51.9, 51.8 s (median 51.9: gate 600 s, command 180 s), prefill
149.7, 143.1, 145.4 s (median 145.4: gate 600 s, command 291 s).

GDN and KDA calibration (November 29, step 4171480.4104, control median, image v11 probe checkout;
evidence `/mnt/weka/home/hao.kang/pith-rl/image-v11-probe-checkout/workspace/harness-timing/`
`4171480.4104-<task>`: result.json, harness-calibration-entry.json, negative-control.py, console.log).
The judge precheck passed before each task and after the last. All nine reports of each task were
correct and each negative control was rejected; the four are active.

| Task | reference_ms | Spread over 9 |
|---|---|---|
| gdn_verify | 0.02088 | 1.07% |
| gdn_prefill | 3.056323 | 0.02% |
| kda_decode | 0.018752 | 1.02% |
| kda_prefill | 2.346743 | 0.2% |

GEMM-family and GQA calibration (December 2, control median, image v11 probe checkout, executor
`arms/v11-probe-calib`, run as cpuonly batch jobs through `calib-cpu.sh`; evidence
`/mnt/weka/home/hao.kang/pith-rl/image-v11-probe-checkout/workspace/harness-timing/<step>-<task>`).
The judge precheck passed before each task. All nine reports of each task were correct and each
sign-flip negative control (output negated in the epilogue) was rejected as incorrect.

| Task | reference_ms | Spread over 9 | Torch median ms | Step |
|---|---|---|---|---|
| gemv_decode | 0.1565595 | 2.85% | 0.0302 | 4494042.0 |
| grouped_gemm | 0.057168 | 1.46% | 0.7626 | 4494042.0 |
| gemm_mlp | 0.0326085 | 0.44% | 0.0209 | 4494042.0 |
| fp8_blockwise_gemm | 0.0336155 | 0.43% | 0.7458 | 4508912.0 |
| gemm_swiglu | 0.0312 | 0.62% | 0.7008 | 4508912.0 |
| gqa_causal_prefill | 0.0446875 | 0.25% | 0.8127 | 4508912.0 |
| gqa_prefill_d256 | 0.0579515 | 0.22% | 1.1148 | 4508912.0 |
| gqa_window_attention | 0.055071 | 0.55% | 2.0925 | 4508912.0 |

The eight are active. `paged_gqa_decode` (4508912.0) was also correct nine times with its negative
rejected, but its control spread 25% (211.7 to 269.2 µs, median 229.5 µs; Torch 3.17 to 3.71 ms),
far above the other tasks, so it stays `cpu_only` and its entry stays pending until the spread is
understood. An earlier fp8_blockwise_gemm attempt (4501241.0) stopped at request 2 with a judge
`gpu_timeout` while six arm requests were in flight; the rerun was clean.

v12 recalibration (December 8, image v12 `ad1106c6db4b`: tvm-tirx 3b42a814, harness efc8110; the judge on
its new B200 5cf3b76b-f314-4fc4-60bb-212145948d1a). Every task got a new ID (07bed335's rule: a new judge GPU and
compiler are never normalized against the old entries, which stay). Nine requests per task through
`calib-cpu.sh` on cpuonly, executor `arms/v12-ad1106`, judge precheck on gdn_decode's new reference
(within 3%) before each task; evidence `/mnt/weka/home/hao.kang/pith-rl/image-v12-checkout/workspace/
harness-timing/<step>-<task>` (steps 5078308.0, 5079294-7.0, 5087824-5.0). Every report was correct and
eligible, reported device 5cf3b76b and compiler 0.1.1.dev17+g3b42a814f; each sign-flip negative (13 tasks have
one) was rejected as incorrect. Spread = (max - min) / median over the nine; Torch is the oracle's
`torch_reference` (`baseline_ms`), timed in the same request with the same timer and 50 repetitions.

| Task | ID | reference | Old reference_ms | New reference_ms | Change % | Spread % | Torch median ms | Torch spread % | Negative |
|---|---|---|---|---|---|---|---|---|---|
| gemm | harness_v11 → v12 | control | 0.039808 | 0.04 | 0.48 | 0.52 | 0.040016 | 0.32 | — |
| attention | harness_v7 → v8 | Torch baseline | 0.1140475 | 0.110032 | -3.52 | 8.81 (control 0.028416, 3.94) | 0.110032 | 8.81 | — |
| silu_and_mul | v3 → v4 | control | 0.0097285 | 0.0097115 | -0.17 | 1.65 | 0.0557445 | 1.72 | — |
| add_rmsnorm | v2 → v3 | control | 0.011008 | 0.010688 | -2.91 | 1.2 | 0.157072 | 17.13 | — |
| mxfp8_quantize | v2 → v3 | control | 0.006528 | 0.006752 | 3.43 | 3.79 | 0.331201 | 3.85 | — |
| nvfp4_quantize | v1 → v2 | control | 0.0038715 | 0.003824 | -1.23 | 1.67 | 0.4104155 | 9.13 | — |
| gdn_decode | v1 → v2 | control | 0.016928 | 0.0168645 | -0.38 | 0.56 | 0.422047 | 56.04 | — |
| grouped_fp8_gemm | v1 → v2 | control | 0.025856 | 0.026016 | 0.62 | 0.86 | 1.6166235 | 0.06 | — |
| gqa_window_attention | v1 → v2 | control | 0.055071 | 0.055296 | 0.41 | 0.35 | 2.083456 | 1.12 | rejected |
| gqa_causal_prefill | v1 → v2 | control | 0.0446875 | 0.044832 | 0.32 | 0.21 | 0.8110075 | 8.38 | rejected |
| gqa_prefill_d256 | v1 → v2 | control | 0.0579515 | 0.058144 | 0.33 | 0.27 | 1.119344 | 17.01 | rejected |
| gemm_mlp | v1 → v2 | control | 0.0326085 | 0.032656 | 0.15 | 0.98 | 0.021024 | 2.28 | rejected |
| fp8_blockwise_gemm | v1 → v2 | control | 0.0336155 | 0.033696 | 0.24 | 1.14 | 0.7479355 | 1.96 | rejected |
| gemm_swiglu | v1 → v2 | control | 0.0312 | 0.031072 | -0.41 | 0.41 | 0.701409 | 0.37 | rejected |
| gemv_decode | v1 → v2 | control | 0.1565595 | 0.1556 | -0.61 | 1.56 | 0.0300475 | 0.43 | rejected |
| grouped_gemm | v1 → v2 | control | 0.057168 | 0.057184 | 0.03 | 1.01 | 0.7643835 | 2.18 | rejected |
| gdn_verify | v1 → v2 | control | 0.02088 | 0.02096 | 0.38 | 1.91 | 0.757744 | 81.3 | rejected |
| gdn_prefill | v1 → v2 | control | 3.056323 | 3.0728635 | 0.54 | 0.06 | 276.559989 | 23.0 | rejected |
| kda_decode | v1 → v2 | control | 0.018752 | 0.0187525 | 0.0 | 0.6 | 0.4215845 | 5.07 | rejected |
| kda_prefill | v1 → v2 | control | 2.346743 | 2.368434 | 0.92 | 0.21 | 254.106115 | 11.73 | rejected |

Flags: mxfp8_quantize moved +3.4% with a 3.8% spread, attention's reference (its Torch baseline) moved -3.5% with
an 8.8% Torch spread (as on v11, 109.4 to 267.5 µs), add_rmsnorm moved -2.9%. Torch spreads above 10% come from
single slow requests (gdn_decode 422 µs median, one 649 µs). An earlier gemv_decode attempt (5079296.0) stopped
at request 2 with `gpu_worker_cpu_limit` while three calibration jobs shared the judge, and a precheck before
gqa_window_attention (5079295.0) held the lease 71 s; both reruns (5087824-5.0) were clean.
`paged_gqa_decode` (still `cpu_only`, entry pending): control median 231.4 µs, spread 28.6%, Torch 3.25 ms (16.2%),
negative rejected.

Paged decode timing (December 21). The spread is the timed input, not the timer: in the 18 requests above
(4508912.0 and 5079297.0) the three samples of a request agree within 0.2%, and the control's time is
4.076 µs x (pages of the longest sequence) + 15.8 µs with r = 0.9993 and residuals of at most 1.7 µs
(lengths rebuilt from each report's `input_seed` with the oracle it hashed). The seed drew a longest sequence of
48 to 64 pages at a constant token total, and the control gives each (sequence, KV head) one CTA. Torch's
time does not follow the longest sequence (r = 0.10). Any kernel that does not split long sequences would be
timed by the luck of the seed too, so the oracle now times fixed lengths (`TIMED_LENGTHS`, 57 pages at most,
the same token total); values, page order and the other cases' lengths stay seeded, and the control, prompt,
tolerance and task ID are unchanged (nothing was ever normalized against v1). The fit predicted 248 µs for
the control; nine requests (job 5473581, December 22) gave a median of 249.2 µs with a 0.29% spread, all
correct, and the sign-flip negative was rejected. A second kernel shape timed 209.4 µs, spread 0.66%. The
task is active with `reference_ms` 0.249205, and `test_oracle_timed_case.py` (`RETIMED`) pins its cases.

v11 budget re-measurement (November 29): `measure_cpu_gate_budget.sh` over the staged v11 runtime
`v11-budget-dbbc160aebd3` (source 91e46566) on fs-mbz-gpu-103, 4 sandbox CPUs, three warm runs per
control, evidence `/mnt/weka/home/hao.kang/pith-rl/tasks-v11-budget/repo/workspace/cpu-gate-budget/`
`<step>-<task>`. The gate is clamp(⌈4 × median⌉, 600, 1800) s and the sandbox command limit
clamp(⌈2 × median⌉, 180, 600) s.

| Task | Median s | Gate s | Command s | Step |
|---|---|---|---|---|
| gqa_causal_prefill | 97.8 | 600 | 196 | 4165892.157 |
| paged_gqa_decode | 16.8 | 600 | 180 | 4165892.157 |
| gemv_decode | 138.9 | 600 | 278 | 4165892.158 |
| gqa_window_attention | 126.3 | 600 | 253 | 4165892.158 |
| grouped_gemm | 18.1 | 600 | 180 | 4165892.158 |
| gdn_verify | 75.5 | 600 | 180 | 4165892.160 |
| gqa_prefill_d256 | 162.3 | 650 | 325 | 4165892.160 |
| fp8_blockwise_gemm | 86.1 | 600 | 180 | 4165892.186 |
| gdn_prefill | 118.3 | 600 | 237 | 4165892.186 |
| gemm_mlp | 116.7 | 600 | 234 | 4165892.186 |
| gemm_swiglu | 221.1 | 885 | 443 | 4171117.5 |

gemm_swiglu's first v11 measurement (4165892.157) was refused: run 2 returned racecheck verdict
`incomplete` (runs 225.1, 225.7, 210.5 s). The re-measurement (4171117.5, fs-mbz-gpu-603, runs
211.4, 221.3, 221.1 s, all verdicts complete) set its budget, down from 1586 s. gemm (control
`gemm_2048.py`, 4165892.160, median 122.6 s) keeps 600 s with no recorded reference.

MXFP8 and NVFP4 GEMM (`mxfp8_gemm`, `mxfp8_gemm_e4m3_b200_2048_4096_2048_v1`; `nvfp4_gemm`,
`nvfp4_gemm_e2m1_b200_2048_4096_4096_v1`; active December 22): dense D = A @ B.T, BF16 out, on what the
two quantize tasks write. Step 4 does not apply. The shapes name no model. Calibration (job 5474139, nine
requests each, all correct, the control's median): 37.3 µs with a 0.52% spread and 58.0 µs with 0.39%; a control
that uses the first K step's scales for every step was rejected for both.
- `mxfp8_gemm`: M 2048, N 4096, K 2048, E4M3 codes, UE8M0 scale codes per row and 32 K (SFA [2048,64],
  SFB [4096,64]), the arithmetic of fp8_blockwise_gemm. Codes 97..157, or 0 over an all-zero block.
- `nvfp4_gemm`: M 2048, N 4096, K 4096, packed E2M1 (even element in the low nibble), E4M3 scale codes per
  row and 16 K (SFA [2048,256], SFB [4096,256]) and float32 global scales GA, GB that divide the result
  (alpha = 1 / (GA GB) in FlashInfer and tirx_kernels). Twice the arithmetic, for FP4's doubled rate.
- The scales are plain row-major. FlashInfer, cuDNN and tirx_kernels GEMMs take them interleaved per 128 rows;
  a kernel converts with one 4-byte (MXFP8) or 16-byte (NVFP4) load per row and 128-byte K tile.
Tolerance: the FP8 GEMMs' 0.5 BF16 ULP(|ref| + E) + E, E = 2 gamma_n sum|products|, n = K, or K + 8 for NVFP4
(the global scales' roundings). Beyond the BF16 rounding, float32 variants (one matmul, partial sums of 16,
32 or 128 K, Torch, a reciprocal off by 2^-22) use at most 0.14% (MXFP8) and 0.06% (NVFP4) of E over seeds
0-2 and every case. Rejected: a scale matrix ignored, transposed, read as swizzled, with a doubled block, one
scale per pair, bytes of a word reversed, the first K block's or the next row's scale; E4M3 subnormals
flushed; a K tile dropped; a BF16 accumulator; a truncated output; for NVFP4 also A's nibbles swapped and
global scales ignored or multiplied. Swapping the nibbles of both operands leaves D unchanged and passes.
The worker times the kernel on the last case's inputs, so that case is `independent_scales`, not `cancellation`,
whose output is all zeros.
Controls: tcgen05 with hardware block scaling (mxf8f6f4 scale_vec::1X; mxf4nvf4 scale_vec::4X), one CTA per
128x128 tile after fp8_blockwise_gemm's. NumSim accepts both on every case and rejects both negatives (every
MMA using its K tile's first scales). Warm gates (5472945.0, fs-mbz-cpu-003, AMD EPYC Genoa rather than a GPU
node's Xeon, 4 gate CPUs, NumSim layer built there): medians 77.1 and 78.9 s, peak 2.0 GiB, so 600 s each.
Oracle CPU per request at 2 BLAS threads there: 16.3 s and 25.8 s (fp8_blockwise_gemm: 23.3 s).
Starting kernels: `mxfp8_gemm__start_slow_9dcae04b` (465.1 µs, 12.5x the reference) and
`mxfp8_gemm__start_median_20fb501e` (49.5 µs, 1.33x); `nvfp4_gemm__start_slow_ec7070e1` (412.6 µs, 7.1x) and
`nvfp4_gemm__start_median_56fad4bc` (264.0 µs, 4.6x), a faster version that an episode made of the slow one.

Variable-length GQA prefill (`gqa_varlen_prefill`, `gqa_varlen_prefill_bf16_b200_7_2048_32_8_128_v1`,
active December 24): causal prefill over 7 sequences packed in 2048 rows, 32 / 8 heads, d 128, BF16,
with one int32 offset array CU_SEQLENS [8] for queries and keys. It is the contract of FlashInfer's
BatchPrefillWithRaggedKVCacheWrapper with causal=True and equal query and key offsets, minus the padding:
the buffers have a fixed size, so the last offset is always 2048. Sequences may be empty and as long as 2048.
Tolerance: attention_oracle's rule; Torch float32 uses at most 0.18 of it. Oracle CPU per request at 2 BLAS
threads: 25 s, 49 s with Torch on the CPU. Cases: the nine of
gqa_causal_prefill's kind plus empty sequences, spikes on the six keys before each sequence, and lengths
next to multiples of 64 and 128. The timed case (last) has fixed lengths (`TIMED_LENGTHS`: 300, 1, 1024, 129,
17, 449, 128); only its values are seeded. The rejected stand-ins are listed in `GqaVarlenPrefillTests`.
Control: gqa_causal_prefill's with a first key per row, 512 CTAs. No library kernel is masked, and
two are close: tirx_kernels/attention/flash_attention2.py has this contract in FP16 (causal ragged prefill with
query and key offsets, mma.sync), and the FlashAttention-4 port handles
equal-length causal prefill. A pass may therefore measure porting; see what an episode opened.
CU_SEQLENS steers the control's masks and, in other kernels, their loops, so the sync and race checks run on the
real offsets (public_case.control_inputs). The control is clean under both checks, and NumSim passes all 11 cases with
at most 0.33 of the tolerance. Four one-line changes of it (offsets ignored, no first key, one key too many, one
first key per 128 rows) fail NumSim with 18-48% of the output wrong. Production gate on fs-mbz-cpu-003, 4 CPUs of a
busy node, one run (5493622): 271 s.
Calibration (5483315.2142): nine correct requests, median 62.9 µs, spread 0.48%, PyTorch 5.91 ms (3.6-7.1, on a busy
judge host); the kernel with one first key per 128 rows was rejected on the GPU.

Its two starting kernels, written for the task, are `gqa_varlen_prefill__start_slow_03325cde` (983.2 µs, 15.6x the
control) and `gqa_varlen_prefill__start_median_bbe72a43` (277.3 µs, 4.4x), each the median of four judge requests, all
correct (5483315.2246). With the real offsets both are clean under both checks, and NumSim passes all 11 cases with at
most 0.33 of the tolerance. Production gate in those requests: 104.5 s and 116.1 s; the control took 139 s on
fs-mbz-gpu-045. Their correctness records (rl/check_start_kernels.sh) are not here yet.

MLA decode (`mla_decode`, `mla_decode_bf16_b200_16_128_512_64_p64_v1`, active December 24): one token for
16 sequences, 128 heads, over a paged latent cache (576 pages of 64 positions, 512 content and 64 positional
channels, BF16) with an int32 page table and lengths 256..4096. The buffers and the scale 1/sqrt(128 + 64) are
those of FlashInfer's BatchMLAPagedAttentionWrapper (q_nope, q_pe, ckv_cache, kpe_cache): the value is the
content part of the key and all heads share the cache. Content and positions are separate buffers for that
reason, not one 576-channel tensor.
Tolerance: attention_oracle's rule with D = 576; Torch float32 uses at most 0.18 of it. Oracle CPU per request
at 2 BLAS threads: 14 s, 20 s with Torch on the CPU. Rows past a length and unused pages hold +-1024. The timed
case (last) has paged_gqa_decode's fixed lengths; its values and page order are seeded. The rejected stand-ins
are listed in `MlaDecodeTests`.
Control: one CTA per sequence and half of the output channels, tcgen05 with 32-key tiles.
The library's MLA kernels (tirx_kernels/mla/mla_dsv4_multishape.py, ported/flashmla/) are sparse attention and
stay visible.
KV_LEN and PAGE_TABLE steer every loop, so the sync and race checks run on the real ones
(public_case.control_inputs). The control is clean under both checks, and NumSim passes all 9
cases with at most 0.18 of the tolerance. On zeros the checks report reads of the control's never-written
accumulators (verdict review), so measure its gate time on the real ones. Four changes of the control (the last
partial tile not masked, pages assumed consecutive, no positional channels, the scale 1/sqrt(576)) fail
NumSim with 78-99% of the output wrong.
Production gate on fs-mbz-cpu-003, 4 CPUs, one run (5494337): 143 s.
Calibration (5486805.1406): nine correct requests, median 256.9 µs, spread 0.07%, PyTorch 5.62 ms (5.0-6.1); the kernel
that assumes consecutive pages was rejected on the GPU.
Its starting kernel, `mla_decode__start_slow_d77aa394`, is the one correct kernel of its first 20 episodes: 389.9 µs,
1.52x the reference, `mma.sync` with 32 heads per CTA.

MoE routing (`moe_routing`, `moe_routing_fp32_b200_32768_256_g8_4_k8_v1`, active December 24): DeepSeek-V3's
MoE gate, 32768 tokens x 256 experts, 4 of 8 groups by the sum of their two largest scores, then 8 experts, FP32
sigmoid weights that sum to 2.5. Step 4 does not apply. Calibration: nine correct requests
(job 5494330, stopped at its time limit), median 78.3 µs, spread 0.33%, PyTorch 1.43 ms; the kernel that keeps three
groups was rejected in a later step (5483315.2141, whose record names both). index.json holds the task back from the
training rows (`training_hold`) until synccheck and racecheck run on data. Ids and FP32 weight bits share one int32 output, since a kernel writes one buffer.
- Ids are exact, so no case lets rounding decide: scores that settle a choice are exact ties or 2^-16 apart, and
  tokens that break this are drawn again. Weights: 2^-16 relative. Torch FP32 uses at most 2.5% of it, the control
  under NumSim 14% (`small_probabilities`; 3.5% elsewhere).
- The control (one warp per token) passes NumSim on every case; six one-line changes of it are rejected.
- The logits steer the kernel: a planted race that depends on the chosen ids is clean on a full launch of zero
  inputs, and found on the public case. A full launch of the control on that case takes 129 s in racecheck and
  112 s in synccheck with 4 CPUs (job 5491484); its production gate, on zeros, takes 28 s (job 5493350).
- Oracle CPU per judge request: about 10 s with Torch on the CPU.
- Its starting kernel, `moe_routing__start_median_ef371d5b`, is from its first 20 episodes: 89.4 µs, 1.14x the reference,
  one thread per token. The other correct episode's kernel, 4898 µs, ran out of 24 GB in racecheck after 13 minutes.

Top-k and top-p sampling (`top_k_top_p`, `top_k_top_p_fp32_b200_64_32000_v1`, active December 24): 64 rows of
Llama 2's vocabulary with their own top-k, top-p and random number; the drawn token and the number of kept tokens.
Step 4 does not apply. Calibration (step 5486805.1439): nine correct requests, median 41.9 µs, spread 0.46%, PyTorch
0.85 ms; the kernel that draws from the whole row's mass was rejected. Held back from training as moe_routing is.
- The semantics are vLLM's (top-k, then top-p over the renormalized rest), except that ties are kept, so that no
  order among equal tokens matters. Both integers are exact: the oracle refuses inputs in which a mass comes within
  2^-12 of its total of the bound it is compared with, and the cases move top-p or draw again when that happens.
- The control (one CTA per row, three rounds of 1024-bin histograms) passes NumSim on every case; five one-line
  changes of it are rejected.
- The probabilities steer the kernel: a planted race that depends on the drawn token is clean on a full launch of
  zero probabilities, and found on the public case. A full launch of the control on the public case takes 165 s in
  racecheck (93 s on zeros, peak 1.5 GiB) and 90 s in synccheck, with 4 CPUs of a GPU node.
- Its starting kernel, `top_k_top_p__start_slow_22103e2e`, is a correct kernel of its first 20 episodes: 108.5 µs, 2.59x
  the reference, binary searches over the values instead of histograms. The other correct one has a real race.
- 128 rows of Llama 3's 128256 tokens were too large: racecheck took 1374 s and 5.5 GiB (job 5494596).
- Recalibrate before this goes live: the visible case got rows whose values differ in their last bits, and the recorded
  time's oracle digest was updated by hand, not by a new measurement.

New shapes, a new task and new references (December 23; timed on the judge December 24):
- `nvfp4_quantize` `t512_d14336`: 512 rows at Llama 3.1 8B's MLP width, as `mxfp8_quantize` has. 896 blocks of
  16 per row, Q of 3,670,016 + 458,752 bytes. The oracle is the default shape's with other constants.
- `paged_gqa_decode` `b64_hq32_hkv8_d128_p16`: 64 sequences, 32 query / 8 KV heads of dimension 128 (Llama 3.1
  8B), 16-position pages, lengths 64..2048 with at most 32,768 tokens. The caches are as large as the default
  shape's, in 512 (sequence, KV head) pairs of very different lengths instead of 64 long ones. Lengths are
  log-uniform; the timed case has the 64 mid-quantiles of that draw, fixed (65..1703, 31,712 tokens).
- `gqa_window_attention` `s8192_hq4_hkv1_d256_w512`: Gemma 3 1B's local layers, 4 query heads on one KV head of
  dimension 256 with a 512-position window, over the same 8192 positions and as many (query, key) pairs as the default
  shape. A 128-position tile of Q, K or V is 64 KiB instead of 32, and a query tile meets five key tiles instead of three.
- `grouped_mxfp8_gemm` (`grouped_mxfp8_gemm_e4m3_b200_4_2048_2048_7168_v1`, for evaluation: held out of `tasks.jsonl`): `mxfp8_gemm`'s
  operands in `grouped_gemm`'s segments, 2048 tokens through the up projections of four DeepSeek-V3 experts (K 7168,
  N 2048). The timed case is `independent_scales` with fixed segments of 613, 290, 747 and 398 rows. `M_INDPTR` steers
  the kernel, so the synccheck and racecheck need the case's real offsets, as for `grouped_gemm`.
- `gemv_decode`, both shapes: the first controls took 155.6 and 608.4 µs, against 30.0 and 28.4 µs for PyTorch
  (cuBLAS, `baseline-times.json`). The new ones use `mma.sync`. The oracles, prompts, timed cases and task IDs are
  unchanged, so latencies measured before stay comparable, but rewards are on another scale since December 24, when
  `reference_ms` became PyTorch's time (30.7 and 28.4 µs; the new controls take 48.9 and 42.9 µs).
- `gemm` `2048`: the control now has one CTA per 128x256 tile (128 CTAs instead of 256).

Calibrate them with step 5 and `--shape`, then `python3 setup/tirx-b200/rl/record_calibration.py <evidence
directory>...` writes the entries, PyTorch's time and the golden record. For a new shape, also set `CALIBRATED = True`
on its test class (`test_task_oracles.py`, `test_attention_oracles.py`); for a new task, set its status to `active`.

Rotary embedding with a KV cache append (`rope_kv_append`, `rope_kv_append_bf16_b200_32_8192_8_128_p64_v1`,
active December 24): 32 sequences append up to 8192 new BF16 keys and values (8 heads, d 128) to a cache of 512
pages, in `paged_gqa_decode`'s layout. Step 4 does not apply. Calibration
(step 5486805.1440): nine correct requests, median 19.4 µs, PyTorch 0.82 ms; the kernel that rotates backwards was
rejected. The nine spread over 4.29% (19.2 to 20.0 µs): stable within a process, different between processes.
Training on it needs the checks to run on its integer inputs (public_case.control_inputs), which find a planted race.
- The batch mixes decode tokens and prefill chunks: OFFSETS packs the new tokens, POS holds the cached lengths, and a
  page table places them. The last timed case moves 32 MiB in and out. Keys and values are one buffer, since a kernel
  writes one. Queries are left out: they need the same rotation and no placement.
- Cosines and sines are an input table, as in vLLM, so the tolerance is about one BF16 rounding plus 2^-20 of the
  summed products; FP32 uses 12% of the 2^-20 part. New values and all of the rest of the cache are compared bit for bit.
- The control (one warp per token) passes NumSim on every case; five small changes of it are rejected. Only the
  integers steer it: with the public ones, a full launch takes 16 s in racecheck and 88 s in synccheck, compilation
  included, with 4 CPUs of a GPU node, and tokens written to one page are found as a race.

Causal convolution with a history state and SiLU (`causal_conv_silu`, `causal_conv_silu_bf16_b200_32_16384_4096_w4_v1`,
active December 24): a Mamba layer's per-channel convolution of width 4 over 16384 packed BF16 tokens of 4096 channels in 32
sequences, as FlashInfer's `causal_conv1d_fn`, fused with SiLU. Step 4 does not apply. FlashInfer 0.6.18 and
tirx_kernels have no such kernel. flash-linear-attention 0.6.0 has one: its kernel alone, without the new states, took
113 us (Gluon) and 149 us (Triton) on the judge on December 24, against 72 us of the control.
- A sequence continues from three history rows, and the new ones go to the end of OUT, since a kernel writes one buffer.
  Of a sequence with fewer than three tokens the state keeps old rows. State and padding are compared bit for bit.
- Tolerance: one BF16 rounding plus 2^-18 of the summed magnitudes. 30 wrong kernels fail the visible case.
- Shape `n2048_t4096_c5376_w4`, for evaluation: 2048 sequences of 0 to 4 tokens, 5376 channels. Its control is clean
  (synccheck 32 s, racecheck 30 s). Not calibrated yet: the shared disk was full before the ninth of its requests ended.
- Calibration (step 5501454.949): nine correct requests, median 72.1 us (72.0 to 72.2), PyTorch 414 us (414 to 419), and
  the wrong kernel was rejected on the GPU.
- 16384 tokens: X and OUT are 268 MB, 34 us at 8 TB/s, so a kernel at that bound stays above 20 us.
- Only OFFSETS steers the control (16 rows per CTA, the next 4 loaded ahead). With the public ones, synccheck takes 22 s
  and racecheck 24 s with 8 CPUs of a GPU node. It passes NumSim on every case.

Attention-residual mixing (`attention_residual`, `attention_residual_bf16_b200_1024_8_7168_v1`, active December 25): Kimi K3's
AttnRes as in FlashInfer main's `kimi_k3_attn_res`, with the residual increment and the output norm. 1024 tokens of 7168
BF16 channels, 8 earlier blocks. Step 4 does not apply. FlashInfer 0.6.18 and tirx_kernels have no such kernel.
- The new residual and the mix share OUT, since a kernel writes one buffer. The residual is compared bit for bit, and
  its rounded value is the ninth candidate.
- Tolerance of the mix: one BF16 rounding plus 2^-19 of a forward error bound. Seven correct FP32 kernels (order of the
  sums, rsqrt or division, softmax at once or block by block) use at most 14% of the 2^-19 part. A softmax that does not
  subtract the largest score, a forgotten epsilon and a residual that is not rounded are among the 25 kernels that fail
  the visible case.
- Shape `m2048_k2_h7168`, for evaluation: 2048 tokens and 2 earlier blocks. Its control is clean (synccheck 30 s,
  racecheck 37 s) and passes every case.
- Calibration, nine correct requests each. Main shape (step 5498018.3822): median 63.8 us (63.8 to 63.9), PyTorch 299 us
  (296 to 353). `m2048_k2_h7168` (step 5498018.3858): median 38.3 us (38.0 to 38.3), PyTorch 176 us (162 to 211). The
  wrong kernel of each, a softmax that does not subtract the largest score, was rejected on the GPU.
- No input steers the control (one CTA per token). Synccheck takes 41 s and racecheck 51 s with 8 CPUs of a GPU node. It
  passes NumSim on every case.
- flash-linear-attention 0.6.0 has a kernel for the mix. Its Gluon version took 43.4 us on the judge on December 24
  against 63.8 us of the control, but it is not a faster reference: it leaves out PREFIX + DELTA and the output of the new
  residual, and wants every block as a tensor of its own (copying BLOCKS moves 235 MB, 29 us at 8 TB/s). It also calls
  `async_copy_global_to_shared`, which Triton 3.9 no longer has; it was timed with `async_load` in its place. The
  Triton version, with the same omissions, took 64.3 us.

Video query, key and value projection (`video_qkv_projection`, `video_qkv_projection_bf16_b200_512_16_128_5376_v1`,
for evaluation: `training_hold`): the second half of FlashInfer main's `minimax_h3_bf16_pre_attention`, a BF16
GEMM of 512 x 6144 x 5376 whose Q and K heads are normalized and rotated by a 3D position. Step 4 does not apply. The
input norm, AdaLN and the packing for several GPUs are left out. FlashInfer 0.6.18 has no such kernel. Of tirx_kernels,
the projection for MXFP8 with a rotary embedding is nearest: it has the GEMM and a rotation, but no norm and another output.
- Tolerance: one BF16 rounding plus 2^-17 of a forward error bound, in which the summed magnitudes of the projection
  count 16 times: 2^-13 of them. the B200 loses up to several units in the last
  place per addition of 16 channels (worst input built for its rounding: 2^-13.4); 2 gamma_K in the other GEMM tasks is
  2^-10.6. Over 912 runs (orders, groupings, up to 84 accumulators,
  three roundings), steps of 16 channels or more reach 9% of the 2^-13 and single channels rounded to nearest 3%; single
  channels rounded towards zero reach 128%. 43 wrong kernels fail the visible case; tokens with few channels show a
  second rounding to BF16, which the sum of all channels would hide.
- The bound, the visible case and the case one_axis changed on December 24. Verdicts and timings of this task from before
  that are void; no calibration had been recorded.
- Before the 16, the judge failed 4647 values of the control on sums that cancel, at up to 1.23 of the bound (step
  5501454.1092); NumSim passes it. The cause is the hardware (step 5498018.3886): PyTorch's DeepGEMM and cuBLASLt forms are
  off in the same way. A model of the tensor core (16 products cut to 2 bits below the last place of the partial sum, the
  sum cut towards zero) gives all reported statistics and the 8 worst values of V. Rounded, the libraries would fail 4381
  values of V under the old bound and none under this one (at most 0.17 of it). Q and K were not modelled.
- POSITIONS steers addresses, so synccheck and racecheck run on the public ones. The control is
  `gemm_2048`'s with another epilogue and 96 tiles of 128x256: synccheck takes 50 s and racecheck 84 s with 8 CPUs of a
  GPU node. It passes NumSim on every case.
- 512 tokens, below the 20 us rule (the compute bound is near 14 us): the CPU checks took 337 s at 768 and 462 s at 1024.

GEMM with NVFP4 weights (`gemm_bf16_nvfp4`, `gemm_bf16_nvfp4_b200_512_4096_4096_v1`, December 24): BF16
activations of 512 tokens times a 4096x4096 projection of Llama 3.1 8B in `nvfp4_gemm`'s weight format, BF16 out;
FlashInfer's `mm_bf16_fp4`. Step 4 does not apply; step 5 remains.
- The weights stay compressed in memory, so a kernel decodes them on the way to a BF16 MMA; no tensor-core
  instruction takes one BF16 and one FP4 operand. Code times block scale has at most 6 significant bits: exact in BF16.
- The baseline does the same work: Torch decodes the weights with a table (inside the timed part), then a BF16 matmul
  with an FP32 result, the scale and the rounding. A user who keeps the decoded BF16 weights saves that step and pays
  four times the memory. The control decodes in shared memory, too.
- Tolerance: the NVFP4 GEMM's, 0.5 BF16 ULP(|ref| + E) + E with n = K + 8. One matmul, partial sums of 32 or 128 K and
  a reciprocal off by 2^-22 stay below 1/16 of E. Rejected by the visible case alone: the global scale left out, applied
  twice, inverted or rounded to BF16; block scales ignored, transposed, swizzled, of the first K block, the pair's first,
  a doubled block, the bytes of a word reversed or the next row's; swapped nibbles; signs dropped; the next row's
  weights; the last 16 or 64 K dropped; scaled weights or activations rounded to BF16; a BF16 accumulator; a truncated result, one
  rounded before the scale, and flushed E4M3 subnormals.
- A quarter of the rows of W hold one nonzero weight in some cases: with one product, the tolerance is little more than
  the BF16 rounding, which shows an extra rounding that a sum of 4096 terms hides.
- The control (one CTA per 256x128 tile, TMA of the packed codes, four decoding warps) passes NumSim on every case,
  synccheck and racecheck; three one-line changes of it (the scale of the stage's first block, swapped nibbles, the
  global scale multiplied) fail the visible case.

Its second shape, `m128_n17920_k5120` (for evaluation), is one branch of Phi-4's gated MLP on 128 decode tokens: 92 million
weights, 52 MB with their scales, each decoded for 128 rows. In the default shape 512 rows share each decoded weight. The control
has 140 tiles of 128x128.

GEMM with FP8 weights (`gemm_bf16_fp8`, `gemm_bf16_fp8_b200_512_3584_3584_v1`, December 24, for evaluation:
`training_hold` keeps it out of `tasks.jsonl`): `gemm_bf16_nvfp4` with E4M3 codes and one FP32 scale for the whole matrix,
to see whether its skill carries over. The shape is Qwen2.5 7B's query projection on 512 tokens; FlashInfer's `mm_bf16_fp8`
was added after 0.6.18, the judge's version. This is not MXFP8: no block scales, and the activations are BF16.
Step 4 does not apply; step 5 remains.
- The baseline decodes the codes inside the timed part, as the kernel must; keeping BF16 weights takes twice the memory.
- Oracle, cases and tolerance come from `compressed_weight_gemm.py`, as for NVFP4. The visible case alone rejects the
  same wrong kernels, less those about block scales and nibbles.
- The control is `gemm_bf16_nvfp4`'s with another decoder. It passes NumSim on every case, synccheck and racecheck.

Top-k over rows of different lengths (`top_k_varlen`, `top_k_varlen_fp32_b200_64_65536_k2048_v1`, active
December 24): the 2048 largest of up to 65536 FP32 scores in each of 64 rows, as a sparse attention selects its keys
(FlashInfer's `top_k_varlen`). Step 4 does not apply.
- Calibration (steps 5501454.920 and .946): nine correct requests each. The reference is FlashInfer v0.6.18's
  `top_k_ragged_transform` at 38.5 µs, correct on all ten cases in every request. The control takes 56.1 µs. Compiled
  PyTorch takes 372 µs, but between 285 and 392 µs from one request to the next. The kernel that reads one score past
  each row's length was rejected.
- OUT holds positions in increasing order and then -1, and equal scores go to the lower position, so the answer is
  unique and compared exactly. FlashInfer gives the same answer in its deterministic mode with ties to the smaller
  position; otherwise it may return the set in any order.
- What follows a row's scores is left over from earlier use: finite, mostly larger than the scores.
- A row of 256 KB does not fit in the shared memory of one CTA, and a kernel writes only its last parameter, so there
  is no global scratch space. The control finds the 2048th largest score with three rounds of histograms, then places the
  positions with two scans, one CTA per row. It passes NumSim on every case.
- Rejected by the visible case alone: the length ignored, off by one either way, rounded down to 64 or taken from the
  next row; the right set in order of score or of chunks; ties to the higher position, broken only inside chunks, all kept
  or all dropped; BF16 or FP16 ranking, the last bit or the low 10 bits ignored; magnitudes or signed bits ranked;
  negative scores never chosen; 2047 chosen; short rows filled with 0, with the capacity or not at all.
- The timed case has fixed lengths, 2048 to 65536 at equal ratios (1.19 million scores), in a fixed random order.
- The scores steer the kernel, so synccheck and racecheck need the run on the public case's data (`training_hold`).

Paged decode over an FP8 KV cache (`paged_gqa_decode_fp8kv`, `paged_gqa_decode_fp8kv_e4m3_b200_16_16_4_256_p64_v1`,
December 24, `cpu_only`): `paged_gqa_decode` with K and V in E4M3. Step 4 does not apply; step 5 remains.
- One FP32 scale for the keys and one for the values, which multiply, as FlashInfer's paged decode takes them (`k_scale`,
  `v_scale`). FlashInfer also has scales per head as an option; the task does not use them.
- Shapes, page table, lengths, cases and tolerance are `paged_gqa_decode`'s, whose oracle module it imports: a change of
  those cases changes both tasks. The position ramp has three digits here, because E4M3 has four significant bits. Two
  cases are added: scales near both ends of their range, and codes in the subnormal range.
- Keys whose scaled values are rounded to BF16 are refused, as BF16 scores are; scaled values may be BF16.
- In the visible case one key/value head has subnormal codes only. That case alone rejects scales ignored, exchanged,
  applied twice or as divisors, subnormal codes flushed or read as normal, dropped signs, E5M2 or int8 codes, and
  neighbouring elements exchanged.
- The Torch baseline decodes the pages with `torch.float8_e4m3fn` inside the timed part, as a kernel has to.
- The control splits the sequences: clusters of four CTAs, 128 CTAs in all, each cluster for one KV head of a long and a
  short sequence, paired by rank on the GPU, and a merge of the partial softmax results over the cluster. In the timed
  case every CTA has 15 or 16 pages. Until December 26 one CTA had a whole sequence: 132.5 us on B200, for 3604
  positions in the longest one. FlashInfer 0.6.18 takes 64.0 us, with the lengths, the split and the scales
  prepared on the host. Reading all 31744 positions of the timed case at 8 TB/s takes 8 us.

Block-sparse attention (`block_sparse_attention`, `block_sparse_attention_bf16_b200_8160_8_128_q128_k64_v1`,
active December 24): the attention of video diffusion models. 8160 BF16 tokens, 8 heads of dimension 128, no causal mask; each
block of 128 queries attends the 64-token key blocks on its list, the same for every head. The lists are offsets [65]
into indices [1024], ascending, 0 to 128 blocks long. It is meant for training and held back (`training_hold`)
until synccheck and racecheck run on its lists and its first 20 rollouts are in.
- 8160 is a multiple of neither block: the last query block has 96 rows, the last key block 32 tokens. An empty list
  makes O zero, which is also what all-zero inputs mean; so on zeros a check would see no attention at all. This
  checkout's gate with image v12u runs the checks on the public case's lists (public_case.control_inputs): it refuses a
  kernel whose race only lists of one block cause. One gap is left: a write past the last row that only a separate branch
  for empty lists makes is seen by no check, since the last query block of the public case has a full list.
- The timed case (`negative_scores`, last) has the same lists for every seed: 749 blocks, 7 to 13 a query block, 9% of
  all pairs: 5 blocks around the query block's place in its frame, 3 in each frame beside it, 1 two frames away.
- The oracle is `attention_oracle.attend` over the listed tokens, with its tolerance unchanged (n = listed tokens).
  FP32 in PyTorch uses 10 to 22% of the bound, the control 15 to 32%. Seed 0's nine references take 24 s with 2 threads.
- The control is `gqa_varlen_prefill`'s (TMA, BF16 tcgen05) over lists: one CTA per query block and head, two listed
  blocks per 128-key step; the next step's scores and the last step's P.V run while the softmax works. It passes NumSim
  on every case; nine changes of its first version (neighbouring block, last odd block skipped or read twice, missing
  tokens unmasked, contiguous blocks, next list, fixed length, next head, maximum from 0) fail the visible case. The
  production gate took 233 s of its 600 with 4 CPUs, 200 s for the second shape.
- FlashInfer's 64-token kernel up to v0.7.7 writes zeros for a list of one block when its scores are below about -90
  (fixed in v0.7.8), which the second shape's timed case shows. FlashInfer v0.6.18 has the operation as
  `bsa_attn_sm100_blk128_fwd` (key blocks of 128, a padded table per head) and `bsa_attn_sm100_blk64` (query blocks of
  64). The kernel library's three block-sparse kernels follow the same shapes: the closest (vsa, blk64) has this layout
  and 64-token key blocks, but 64-row query blocks and one length for all lists. None has 128 rows by 64 tokens with
  offsets, a partial last block and empty lists; a port has to change these.
- Calibration: PENDING. One request each gave 61.2 us and, for the second shape, 75.0 us. The matrix products of the
  timed lists are 25.0 GFLOP, 11 us at the 2243 TFLOP/s of `tcgen05` in BF16; reading Q, K and V and writing O takes
  about 29 us.
- The PyTorch form is FlexAttention with the lists as its block mask, compiled as a whole: three kernels and no wait for
  the GPU. It took 0.14 ms on the judge, and 0.17 ms for the second shape; the best form that is not compiled as a whole
  took 1.9 ms, most of it between kernels. Compiling takes 14 to 24 s, so only a request that times PyTorch does it,
  from its second call on. A cross-check loops over the query blocks in FP32.
- The second shape, `t16380_h4_d128` (`block_sparse_attention_bf16_b200_16380_4_128_q128_k64_v1`), is for evaluation: no
  training row names a second shape. 16380 tokens, 4 heads, and timed lists of very different lengths: 8 of 64 blocks,
  24 of 16 to 32 and 96 of 1 to 4, at random places (1317 blocks, 4% of all pairs). 8 of the 128 query blocks hold 39%
  of the work, so how the lists are spread over the GPU can set the time. 22.1 GFLOP, 10 us at that rate, 26 us of
  memory traffic, and 18 us for a list of 64 blocks on one SM.

## 1. Task specifications and promotion (CPU)

A task's specification is not part of the sandbox image. When a sandbox starts, the Enroot worker
bind-mounts these files of the task read-only from this checkout's `setup/tirx-b200`
(`task_registry.task_mounts`):

- `tasks/<task>.json` → `/opt/tirx-tasks/<task>.json`;
- its `trusted_files` (`task_worker.py`, `oracle_common.py`, `quant_formats.py`, its
  `*_reference.py` oracle) → `/opt/<file>`;
- its guide `docs/<TASK>.md` → `/opt/tirx-docs/<TASK>.md` and `/opt/tirx-docs/EXPLORATION.md`.

These are the paths `harness_check.py` and the tools already read, so they are unchanged; the
mounts shadow the copies image v5 still carries. The files decide correctness, so the executor pins
them: `validate_tirx_runtime.py` records `task_registry.task_file_pins()` in its results (and checks
that each control's sandbox sees exactly those bytes), and `promote_enroot_runtime.py` refuses a
checkout that no longer matches them and writes them to `executor.json` `task_files`. The worker
(`enroot_worker.task_specification`) reads each pinned file without following links, refuses to
start the sandbox if any differs from its sha256, and mounts a private in-memory copy, so a later
change in the checkout cannot reach a running sandbox. A registry task with no pins is refused.

So a task change (shape, oracle, guide) needs re-validation and re-promotion of the
executor, not a new image. The trusted gate and tool files (`harness_check.py`, `cpu_gate.py`, the
contracts) stay in the image (sandbox-additions `trusted_files`, pinned by `/opt/task-provenance.json`);
a pin cannot replace them.

The judge needs no deployment: `remote_executor.py` and `measure_launcher.py` are uploaded with
every request. A new task's worker entry and oracle file must still be added to their allowlists
(`REGISTRY_ENTRIES`/`REGISTRY_FILES`, `ENTRIES`) and to `enroot_worker.py`'s copies;
`test_registry_sandbox.py` checks that they match the registry. The `enroot_worker.py` change is an
executor change, so it also goes through validation and promotion.

## 2. A control kernel per task (CPU)

Write `rl/controls/<task>.py`: a correct kernel that exports the task's entry, passes synccheck
and racecheck, and passes the oracle (check it with the probe tool in a sandbox of the task,
`python /opt/harness_check.py probe`). Public starting points in the image:
`tirx_kernels/ported/flashinfer/activation/act_and_mul.py`, `norm/rmsnorm.py`,
`ported/flashinfer/quantization/{mxfp8,nvfp4}_quantize.py`; their interfaces differ from the
task contract and need adapting. Add its hash and source to `controls/provenance.json`. Once a
control exists, `validate_tirx_runtime.py` and promotion require it to pass the CPU gate and the
judge's prepare step.

## 3. CPU-gate time (CPU, optional)

Nothing to measure for a new task: every CPU gate has 600 s (`task_registry.CPU_GATE_SECONDS`), and one
that reaches it runs once more with 8 CPUs and a longer limit (`checked_evaluator.ESCALATION_*`). With the
RL config's `"gpu_before_cpu_retry": true` (an experiment, off by default) the GPU tests come before that
second run, which a kernel that fails them does not need. The
budgets in the notes above (4 × a reference kernel's gate time) are history. To see how long a task's
control takes:

```bash
$S --cpus-per-task=6 --mem=20G --time=120 --job-name=pith-rl/cpu-gate-budget \
  bash setup/tirx-b200/rl/measure_cpu_gate_budget.sh "$EXECUTOR" <task>
```

Three gate runs in fresh sandboxes. Each must be clean and hit the prebuilt NumSim cache, on the
node the image was built on. It prints their median; nothing is recorded in the registry.

## 4. FlashInfer cross-check of the quantization oracles (judge, once)

```bash
$S --cpus-per-task=2 --mem=8G --time=60 --job-name=pith-rl/quant-crosscheck \
  bash setup/tirx-b200/rl/crosscheck_quant_oracles.sh
```

A single kcoral request (up to 30 min, holding the GPU lease) runs FlashInfer's `mxfp8_quantize`
and `fp4_quantize` (linear scale layout) on every oracle case with seeds 0–2. The oracle's
`assess` must accept every result. Evidence goes to `workspace/quant-crosscheck/<job>.<step>/crosscheck.json`.

Assumptions to check in the evidence:
- The API names and arguments come from the FlashInfer 0.6.17 source; the judge has 0.6.18.
- NVFP4 puts element 2j in the low nibble. On a failure, `ok_with_swapped_nibbles` tells a
  packing difference from a numerical one.
- The kcoral worker can JIT-compile FlashInfer's kernels, or they are already cached.

Do not activate MXFP8 or NVFP4 until this passes.

## 5. B200 calibration (judge, nine requests per task)

```bash
$S --cpus-per-task=2 --mem=16G --time=240 --job-name=pith-rl/calibrate-<task> \
  bash setup/tirx-b200/rl/calibrate_registry_task.sh <task> [--negative <wrong kernel>]
```

The script sends the control through the production `CheckedEvaluator` nine times and checks the
reports. It then writes `harness-calibration-entry.json`.

The entry records the median time of the control (`control_ms`) and of PyTorch (`pytorch_ms`). `reference_ms`, the reference
of the from-scratch reward, is the smaller one, and `reference_from` says which. A task without both cannot be scored.

A kernel of another library can be a third time (`library_ms`, with its `library`: name, version and the sha256 of the file
that ran); the reference is then the fastest of the three. Nothing of it is in the task or shown to the model. To measure
it, append to the oracle, in a calibration checkout alone, a part that defines `LIBRARY` and `_library()`, and then
`rl/library_probe.py`, and send the nine requests from there. `record_calibration.py --library <directory>` adds the time to
the task's entry; it refuses a library that was not correct on every case of every request.

The nine requests also time the task's Torch reference (`time_baseline`), which evaluations do not. The PyTorch time
that a from-scratch episode shows (`torch_ms`, `speedup`) is stored in `baseline-times.json`; derive it again from the
recorded requests, on a cpuonly node:

```bash
python3 setup/tirx-b200/rl/baseline_times.py setup/tirx-b200/baseline-times.json <workspace>...
```

Four GDN and KDA tasks are shown at their calibration time instead (`FROM_CALIBRATION` in the script, with the reason).

Move the entry from `harness-calibration.json` `pending` into `tasks`. Then set the task's
`status` to `active`. That adds it to `generate.TASK_IDS`, the `prepare_data.py` rows (regenerate
`rl/tasks.jsonl`) and `validate_remote_evaluator.py`.

`test_task_registry`'s golden record pins `TASK_IDS`, the prepare_data rows and the calibration
tasks. Those fields change on purpose when a task is activated, so update them in the same commit.
The GEMM entries must stay identical.

Times of the new tasks (December 26, nine judge requests of each shape, all correct; a wrong kernel of each shape was refused). The
control is the reference of every one: causal_conv_silu n2048_t4096_c5376_w4 61.07 us, block_sparse_attention 61.04 us and
t16380_h4_d128 75.02 us, video_qkv_projection 51.98 us, gemm_bf16_nvfp4 35.10 us and m128_n17920_k5120 51.58 us, gemm_bf16_fp8 35.23 us.
The best correct PyTorch forms of the two compressed-weight GEMMs take 60.8 us (NVFP4) and 72.6 us (FP8), of which kernels run for
34 us and 26 us. The requests ran on a tree whose oracles, workers, controls and timer have this tree's bytes, but with gate11's other
judge files (task_worker.py, measure_launcher.py, staged_measure.py, public_case.py and the contract files), so record_calibration.py
accepted them there and refuses them here; the entries were carried over. paged_gqa_decode_fp8kv stays `cpu_only`: the control takes
132.5 us, FlashInfer 63.95 us after a plan on the host that the task asks of the kernel, and the reference is not decided.
