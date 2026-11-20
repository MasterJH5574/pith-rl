# A @ B.T task change and next-round prerequisites

The current fixed-shape task is now `gemm_bf16_b200_open_nt_128_v2`:
row-major A[M,K], row-major B[N,K], C=A@B.T, M=N=K=128, BF16 inputs/output,
FP32 accumulation. There is no required speedup. The explicit example controls
use the updated native reference. No model rollout has been run on this version.

The task prompt, native reference's shared-memory load for B, independent FP32
oracle, numerical tolerance, cancellation fixture and wrong-layout regression
were updated together. The new task IDs prevent old A@B submissions from being
silently interpreted as the new operation. Archived trajectories remain intact.

## Regression evidence

[Verification](verification.json) records the image, task ID, reference hash,
nine GPU correctness cases, independent GPU recheck, and rejection of a kernel
that still computes A@B. Both positive and negative fixtures pass Synccheck and
Racecheck first, so the negative result specifically tests the numerical
operation rather than a source-validation failure. The evaluator also rejects
the previous task ID before running a new request.

The [manual driver](validate.py) invokes the actual CPU gate and isolated kcoral
GPU worker. Its fixtures are evaluator validation, not model-generated success:

```bash
DOCKER_HOST=unix:///tmp/ruihangl-b200/docker-run/docker.sock \
  /tmp/ruihangl-b200/exploration/inference/bin/python \
  artifacts/tirx-b200/nt-task-validation/validate.py \
  --output /tmp/ruihangl-b200/nt-validation-new
```

## What should precede a broad rollout round

**1. Prove an exact zoo-reuse path.** Changing the transpose aligns the math
with the public GEMM, but 128 remains smaller than its clustered schedule and
our raw-buffer ABI still excludes its factory/host setup. Before interpreting
another failure as inability to reuse code, establish a separate reference-reuse
condition at a supported shape, such as 1024×1024×1024, with the factory/setup
interface supported by the loader, CPU checks and timed GPU invocation. Submit
the unchanged reference through that exact path and require all checks to pass.
Its earlier CPU compilation alone is not sufficient. This condition is not yet
implemented or GPU-qualified. Keep the 128 task as a distinct adaptation test.

This follows the useful distinction in the KDA traces: public implementation
patterns are readily executable, while numerical and performance claims still
go through an independent judge. Merely allowing extra Python syntax does not
establish an end-to-end reference-reuse path.

**2. Validate practical continuation budgets.** Our longest episode hit a
65,536-token total-context cap, not a 24,477-token model-generation limit.
Tool observations consumed 40,158 tokens. The next setup should distinguish
active context, cumulative generated tokens, per-generation output, turns and
wall time in both configuration and reports. Validate an expanded context in
the actual inference backend before launching experiments; checkpoint config
limits are not a memory/performance test.

The present controller terminates the episode on a generation length limit.
Longer reasoning or a large source write can therefore end an episode before
tool execution. Safe continuation must preserve the unfinished response and
execute only a completed tool call. Context compaction needs separate design:
retain files and concise progress/failure notes, preserve the original sampled
token/log-probability/loss-mask archive, and record how summaries enter the new
context. Do not silently truncate an RL trajectory or treat a small context
window as a total-work budget. These continuation changes are not implemented
by the transpose patch.

For a first budget experiment, validate approximately 128k active context on
the selected checkpoint/backend before testing larger GLM windows. Keep the
same task, model, seed set and sampling settings when comparing budgets; the
KDA run's token costs are motivation, not a calibrated GEMM budget prescription.

**3. Check useful feedback before long runs.** Torch imports and CPU numerical
prototypes now work. The current fixed-shape checker/evaluator path is validated
here. For any new factory/setup path, additionally verify executable API probes,
native compilation, Synccheck, Racecheck and numerical diagnostics with known
good and known bad examples. Make the next rollout record when a model finds a
reference, writes source, compiles, repairs a checker failure, reaches GPU
testing and passes correctness. Record generated and observed tokens at each
milestone. Raw traces already retain much of this information, but a consistent
stage report should replace ambiguous labels such as “no eligible kernel.”

Retain trusted preflight and independent numerical checking. The real KDA
workflow's useful lesson is a short executable feedback loop, not permission
to substitute a model's own success log for a judge verdict. NCU/IKET profiling
can wait until there is a correct kernel to optimize.

**4. Use a small diagnostic matrix first.** Start with the reference-compatible
reuse condition, then a model-chosen adaptation condition, then the fixed 128
adaptation task. Keep no designated starter in the open-book conditions;
include a separately labeled explicit-reference control to distinguish finding
the source from using it. Use one checkpoint/settings group at a time. Include
a strong coding-agent baseline under the same task and interface if available;
the alternating KDA run is not a matched model comparison.

Keep outcome reward fixed during this capability diagnosis and report partial
stages separately. Before RL training, require evidence that same-prompt groups
have useful reward variation or validate a milestone curriculum. Altering reward,
model, task, interface and budget simultaneously would make any improvement
difficult to explain. A new broad model sweep is not the next prerequisite.
