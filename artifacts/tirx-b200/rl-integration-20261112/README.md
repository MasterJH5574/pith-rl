# RL integration checkpoint — November 12, 2026

Implementation has started; **no GPU compatibility test or RL update has run**.
The user chose Megatron first and requested dense Qwen3.8-27B PithTrain support
in parallel. Work is being transferred to another machine at the user's request.
Start with [the transfer handoff](../handoff-20261112/HANDOFF.md).

- PithRL branch `codex/tirx-rl-integration`, based on main `af9d7892`.
- Kernel rollout hook now uses the learned neutral instructions, native tools,
  empty workspace, first-correct→optimization workflow, verified reward v2 and
  exact-token compaction contexts. It records generation requests/responses and
  requires one policy version per episode for the initial smoke.
- Reward hook normalizes once over 20 unique episodes, preserves the 5% speed
  bins and duplicate-source treatment, then maps advantages to all their
  segments. Unknown grades stop the group. No second whitening.
- 37 CPU contract tests passed (23 new TIRx integration tests plus 14 existing
  Sample tests); 54 controller/reward/environment regressions passed.
  [Contract evidence](cpu-contract-tests.txt), [regressions](controller-regressions.txt).
- PithTrain agent: 14 CPU tests passed; all 851 text tensors match the checkpoint.
  The 16-key/48-value-head fallback and shared fixes still require GPU validation.
  [Portable patch and handoff](pithtrain/QWEN38_SUPPORT_HANDOFF.md).
- A permanent 18 GiB Apptainer image was built from
  `slimerl/slime:nightly-dev-20261007a-cu129`. Imports pass with Torch 2.11.0,
  Transformers 5.12.1, SGLang 0.5.15.post1, Ray 2.59.0 and TE 2.18.0.
  The CUDA suffix matters: the unsuffixed image tag was not found.
- Exact-checkpoint Megatron forward/backward test is prepared and its CLI import
  checked. No device was available. It does not create an optimizer. No GPU
  watcher was started before transfer.

The RL adapter is CPU-tested integration work, not an established end-to-end
training baseline. Still needed: actual checkpoint forward/backward, SGLang
weight transfer/generation, actual-trainer frozen probability replay, packed
context/loss checks, resource sizing, controlled first-group admission, and the
one-step launcher using existing `train.py`. Do not launch an update solely
because these CPU tests pass.
