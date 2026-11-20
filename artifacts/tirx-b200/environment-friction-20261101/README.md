# Environment friction fixes

Completed 2026-11-02 UTC. This implements recommendation 1 from the continued
optimization report. Recommendations 2 (compaction experiment) and 3 (larger GEMM)
remain on hold. No new model rollout, paid API request or RL training was run.

## Changes

- **Checker coverage:** simple independent vectorized buffer-store loops receive
  equivalent scalar lowering for CPU analysis only. Opaque operations,
  read/write aliasing and unproved lane independence remain unsupported. GPU
  compilation still uses the candidate's original IR. Existing tensor-map host
  normalization is retained.
- **Feedback:** source/interface, tracing, compilation, unsupported CPU analysis,
  checker findings, numerical mismatch and CPU timeout are distinguished.
  Failure summaries include an actionable next step; NumSim mismatches include
  example indices and values. Incomplete CPU analysis does not claim a numerical
  failure and still blocks GPU eligibility.
- **Synchronization:** invalid `tvm_storage_sync` scope spellings now fail tracing
  with an explicit explanation. The pinned CUDA compiler silently ignores
  `"threadblock"`; `"shared"` is the CTA shared-memory barrier spelling.
- **Probe workflow:** `python /opt/harness_check.py probe FILE` runs compilation,
  SyncCheck, RaceCheck and a single NumSim case, stopping on first failure. It
  provides CPU diagnostics, not a substitute for full GPU evaluation.
- **GPU fault feedback:** known misaligned/illegal-address CUDA faults in the
  disposable worker return `gpu_runtime_error`, allowing the episode to repair
  the candidate. Source/device identity checks remain mandatory; unknown worker
  aborts remain infrastructure failures. No latency is awarded to a faulting run.
- Both task guides and default runtime image pins are updated. Task objectives,
  reward, and freedom of instruction choice are unchanged.

## Evidence and limits

The archived Qwen-301 profiling draft was not simply a correct kernel blocked by
our checker. Three diagnostic versions establish different facts:

| Source | Result |
| --- | --- |
| Original draft | Precise tracing error for ignored `"threadblock"` barrier scope |
| Manually change scope to `"shared"` | CPU checks clean; GPU reports misaligned address |
| Also manually change shared row pitch from 132 to 136 BF16 elements | CPU checks clean; all nine GPU correctness cases pass |

The row-pitch correction aligns the generated vector accesses. CPU scalarized
logical-access analysis does not prove hardware vector alignment; the independent
GPU test remains essential. These manual repairs are regression fixtures, not
additional Qwen successes or evidence that the revised environment improves model
behavior. That would require a subsequent rollout experiment.

Validation completed:

- 59 controller/source/numerical-reference unit tests; five resume tests.
- Six pinned native-runtime tests, including numerical preservation, detection
  of a missing barrier, rejection of unsafe vectorized forms, and diagnostics.
- Archived scalar, MMA, TCGEN05 and attention candidates keep clean SyncCheck and
  RaceCheck results under the updated adapter.
- The new CLI probe passes compile, synchronization, race and NumSim checks on a
  small vectorized GEMM. The scope-and-pitch-corrected archived 128³ draft passes
  the trusted CPU/GPU evaluator. Its faulty-pitch sibling now returns useful
  memory-fault feedback instead of aborting the controller.

These are targeted regressions, not exhaustive support for every TIRx program.
The source interface and unsupported opaque-vector cases remain constrained.

## Review / reproduce

Start with [CPU compatibility](../../../setup/tirx-b200/checker_compat.py),
[tool diagnostics](../../../setup/tirx-b200/harness_check.py),
[CPU gate integration](../../../examples/tirx_agent/explore_b200.py), and
[GPU fault handling](../../../examples/tirx_agent/kcoral_evaluator.py).
The [GEMM guide](../../../setup/tirx-b200/docs/EXPLORATION.md) and
[attention guide](../../../setup/tirx-b200/docs/ATTENTION.md) show the model-visible
instructions. [Runtime pins](../../../setup/tirx-b200/runtime.json) select the new
images. `build-gemm/` and `build-attention/` contain complete small overlay build
contexts; `previous-runtime.json` records the required base images.

Evidence: [checker outcomes](checker-results.json),
[CLI probe report](validation-probe/probe-report.json),
[GPU memory-fault feedback](fixed_scope_vectorized-result.json),
[corrected GPU result](fixed_scope_aligned-result.json),
[source hashes](source-manifest.json), and the `*-tests.log` files.
The first GPU attempt's raw worker abort is retained under
`gpu-vectorized-regression/`; the subsequent `verified-*` directories exercise
the updated feedback path.

Manual tests (repository root):

```sh
source setup/tirx-b200/runtime-env.sh
"$B200_PYTHON" -m unittest examples.tirx_agent.test_core \
  examples.tirx_agent.test_b200 examples.tirx_agent.test_b200_numerics \
  examples.tirx_agent.test_baseline examples.tirx_agent.test_attention
PYTHONPATH=setup/tirx-b200 "$TIRX_NATIVE_PYTHON" -m unittest test_checker_diagnostics
PYTHONPATH=setup/tirx-b200 "$B200_PYTHON" -m unittest test_optimization_resume
```

Native tests require the pinned TIRx/NumSim runtime; they are manual environment
regressions, not registered as a new CI job. Images and this source/report overlay
are saved on permanent storage at
`/raid/user_data/ruihangl/pith-rl-runtime/snapshots/20261102-diagnostics/`.
