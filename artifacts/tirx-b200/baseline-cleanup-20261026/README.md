# Baseline cleanup and trace reading map

Start with the concise [current status](../../../examples/tirx_agent/README.md)
and [reproduction guide](../../../setup/tirx-b200/README.md).
This cleanup covers the uncommitted working tree based on
`38ba1967c0f11b28097a759635374e2af8d6a369`; the
[frozen manifest](../../../setup/tirx-b200/baselines/qwen38-27b.json) pins the actual
files, not that Git commit alone. No experiment result was rewritten.

## Qwen instruction audit

**0/3 correct kernels uses `tcgen05`; all three ran through our own controller.**
The source hashes match their successful independent GPU reports. Generated CUDA
contains no `tcgen05.mma`, `mma.sync`, WGMMA or WMMA instructions.
See [the per-kernel audit](qwen-instructions.json), including generated-code paths
and hashes. The worker's instruction counters agree. Correct scalar kernels are
eligible and receive positive reward under the current task.

| Episode | Why read it | Kernel | Result |
|---|---|---|---|
| Neutral 71 | Shortest Qwen success; reserved Python attribute syntax repaired | [source](../harness-qwen38-20261026/local/runs/qwen38-neutral-71/kernel.py) | [report](../harness-qwen38-20261026/local/runs/qwen38-neutral-71/result.json) |
| Neutral 72 | CPU checks pass, NumSim exposes wrong arithmetic; temporary aliasing repaired | [source](../harness-qwen38-20261026/local/runs/qwen38-neutral-72/kernel.py) | [report](../harness-qwen38-20261026/local/runs/qwen38-neutral-72/result.json) |
| Control 71 | Repeated checker-driven synchronization/memory repairs | [source](../harness-qwen38-20261026/local/runs/qwen38-control-71/kernel.py) | [report](../harness-qwen38-20261026/local/runs/qwen38-control-71/result.json) |
| Neutral 70 | BF16 conversion and missing GPU bindings; no compiled draft | [trace](../harness-qwen38-20261026/local/runs/qwen38-neutral-70/sample.json) | [report](../harness-qwen38-20261026/local/runs/qwen38-neutral-70/result.json) |
| Control 70 | CPU address-model failure; independent GPU diagnostic also wrong | [trace](../harness-qwen38-20261026/local/runs/qwen38-control-70/sample.json) | [report](../harness-qwen38-20261026/local/runs/qwen38-control-70/result.json) |
| Control 72 | BF16 representation repaired but still no GPU launch | [trace](../harness-qwen38-20261026/local/runs/qwen38-control-72/sample.json) | [report](../harness-qwen38-20261026/local/runs/qwen38-control-72/result.json) |

Within each episode, read `prompt.txt` and `instructions.json`, then
`milestones.json`, `sample.json`, `commands/`, and `evaluations/`.
`inference/generation-*.json` and `sample.json` retain native sampled tokens,
behavior log probabilities and masks. `model-harness-history/` records the
checker/NumSim reports the model could inspect. `implementation/` pins that run's
code. Distinguish later compilation audits under `local/posthoc-drafts/` from
checks actually seen during interaction.

For DeepSeek, start with [the matched comparison](../harness-qwen38-20261026/README.md)
and [raw API runs](../harness-qwen38-20261026/api/runs/).
Direct runs retain `history.json` and responses; Codex retains CLI/session events;
DeepSeek Harness retains its effective profile and CLI events. The shared
`bridge/` contains tool calls, candidate snapshots and evaluator results.
Provider usage is not a substitute for local sampled IDs/log probabilities.

## Cleanup and validation

- Unified the local/API task template; the default 128 prompt remains byte-identical
  to the successful neutral Qwen run. The image and coding instruction text are unchanged.
- Made current settings the defaults: neutral profile, no starter, full local
  budget, low DeepSeek effort, text observations, progress and terminal grading.
- Removed old starter/debug modes, draft deadlines, local grammar/editing ablation
  flags, API namespace/nested-result branches and redundant always-on switches.
- Removed four one-off historical drivers and the branded Codex profile from active
  code. Kept useful model adapters, evaluator safety tests and sealed provenance.
- Replaced stale front-page reports with current results and links. Detailed old
  experiments remain separately archived, not mixed into current conclusions.
- Added a source/model/package/image freeze and a 24-seed reliability runner.
  No new reliability or attention episode has run; see [status](next-run-status.json).

[Unit-test log](unit-tests.log) covers 54 passing tests. The freeze check verifies
all model bytes, source hashes, package versions and immutable image:
[verification](freeze-verification.json). [Real CPU bridge smoke](bridge-smoke.json) verifies the empty workspace, CPU Torch,
patch tool and model-visible environment guide without a GPU/model call.
[Prompt/CLI validation](validation.json)
records the preserved task and active defaults. CPU tests and hash checks do not
claim a new end-to-end GPU rollout after cleanup.

[Changes](changes.json) and [patch](cleanup.patch) compare against the exact
pre-cleanup snapshot, including untracked source. Historical launch commands
must use archived implementations because the active CLI intentionally changed.
[Next experiments](../../../setup/tirx-b200/NEXT.md) describes the reliability
batch and a small attention comparison for DeepSeek/Qwen. RL remains deferred.

## Preservation

The [pre-cleanup archive](before-cleanup.tar.gz) contains the former active source,
setup and front-page docs. Verify with [its checksum](before-cleanup.sha256).
The current study's [complete trajectory archive](../harness-qwen38-20261026/trajectories.tar.gz)
remains unchanged and sealed, with its original manifest and checksums. Source
snapshots for historical reproduction are also retained there.

The [post-cleanup source snapshot](after-cleanup.tar.gz), validation evidence and
this document have [checksums](SHA256SUMS). Runtime binaries and model weights are
not duplicated in this small archive; the frozen manifest identifies the local
image and hashes every model weight shard. Durable trajectory storage lives in
this repository, while runtime caches under `/tmp` remain disposable.
