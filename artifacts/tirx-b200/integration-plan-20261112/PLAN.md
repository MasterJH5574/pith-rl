# First kernel-RL step: proposed integration

Planning only. No RL integration code or policy update has been performed.
Base: fetched `mlc-ai/pith-rl` main at `af9d7892`, preserved in `main-src/` for
this review. The active pre-RL study uses its own frozen controller snapshot.

We can start integration without waiting for every pre-RL episode to finish.
The remaining compaction comparison measures optimization benefit; it does not
block implementing the data contract. The first real update still needs a
working model/backend pairing and frozen-weight probability checks on that
actual rollout/trainer combination.

## One model/backend decision first

The tested Qwen3.8-27B directory describes a dense `qwen3_5` model, with
`qwen3_5_text` text layers. PithTrain's current model dispatcher supports
DeepSeek V2, Qwen3 MoE, GPT-OSS, and Qwen3.5 MoE, but not this dense model.
Checked against Pith-Train main `cdf6f0e`; this is distinct from PithRL's async
framework being ready.

**Recommendation if we keep the tested 27B policy:** use PithRL's existing
Megatron backend, which has Qwen3.5 dense conversion paths. First verify this
exact checkpoint loads, forwards/backwards, and synchronizes to SGLang. Source
support is not a claim that this checkpoint has already passed those checks.
If the first step must specifically use PithTrain, use an already-supported
checkpoint for the wiring test. That would establish integration, not demonstrate
transfer of the 27B rollout findings. Adding a dense model implementation is
outside this initial plan.

The PithTrain smoke configuration should also use the currently supported
object-store transport: its argument validation rejects the disk/straw transport.
Preserve the episode evidence on permanent disk independently. A migration to a
different transport is not required to establish the first update.

## Work sequence and acceptance criteria

| Stage | Proposed change or check | Evidence required before advancing |
|---|---|---|
| 1. Freeze the training configuration | Pin main, backend, checkpoint, tokenizer, SGLang, TIRx image and judge identity. Start with one task and one policy version. Allocate separate inference, trainer and judge resources using existing placement support. | Tiny model load/forward/backward and weight-publication checks; a measured memory budget. No assumption that the pre-RL 131k context fits training. |
| 2. Connect the studied controller | Update the existing `examples/tirx_agent/generate.py` adapter through `--custom-generate-function-path`. Use the actual neutral profile, task prompt, tool schema/formatting, workspace bootstrap, resource limits and first-correct→optimization behavior. | A fresh SGLang episode produces the same trace fields and invokes the same evaluator. The old prototype's 16-turn/600-second defaults are not silently used. |
| 3. Connect rewards and episode normalization | Preserve reward v2, median-three measurements, invalid = −1 and infrastructure = unknown. Use `--custom-reward-post-process-path` to compute the agreed group advantages once over 20 unique sibling episodes, including duplicate-source handling and the 5% speed resolution. | Known examples reproduce the existing population-standard-deviation recipe. Missing grades withhold the whole group. No segment-level or second global whitening. No silent replacement of interrupted siblings. |
| 4. Export training contexts, including compaction | Return the existing supported `list[Sample]` shape when an episode has multiple attention contexts. Preserve exact sampled token IDs, log-probabilities, loss masks, episode/group IDs and policy-version spans. Give every segment the same episode advantage. | Full-history and forced-compaction dry runs survive serialization/packing. Tools, prompt and copied note are masked; generated summaries are scored once, including rejected summaries. No training target is reconstructed by retokenizing text. |
| 5. Verify the actual trainer before updating | Run frozen-weight replay on those exact contexts, with dropout off and matching sampling/log-probability conventions. Check masks, position boundaries, first/last sampled tokens and gradient finiteness. | Ratios should be near one; investigate material outliers before PPO clipping can hide them. Retain distributions and token-level evidence rather than declaring a universal tolerance in advance. |
| 6. Execute exactly one optimizer step | One fresh 20-episode GEMM group from policy v0; bounded producer concurrency; compaction enabled after its dry-run checks. Pause further admission before the update. Save model, optimizer and consumed-data state, publish v1 to the rollout engines, then stop. | Finite losses/gradients, expected checkpoint/version change and a small v1 generation probe. A group with zero advantage variance is a valid plumbing result, but not evidence of a useful learning update. Do not train from the historical mixed-runtime study. |

For the first wiring test, use full-support sampling (`top_p=1`, no top-k
truncation, temperature 1) to make the probability convention unambiguous.
This is a separate training configuration, not a change to the running pre-RL
study. PithTrain currently rejects `top_p != 1`; restoring the pre-RL `.95/20/.6`
sampling settings requires an explicit sampler/replay compatibility check.

Use a smaller, explicitly recorded training context and episode budget if memory
requires it. Check correctness yield under that budget before allocating the
full group; reducing a budget is not evidence that the original policy failed.
Freeze v0 until the first group completes. Mixed-version and stale-policy behavior
belongs in a later async stress test, after one clean update is established.

## Why this fits existing main

- `slime/rollout/fully_async_rollout.py` and `sglang_rollout.py` already accept
  custom multi-turn generation and nested samples. Exceptions stop the worker;
  infrastructure failures must not be converted to invalid-kernel rewards.
  Test nested aborted/unknown episodes explicitly: the simple worker's aborted
  check currently inspects the outer list. Prefer fail-closed propagation for
  the first smoke run over silently restarting an episode.
- `slime/data/batch_builder.py` has reward and conversion hooks. Its existing
  `rollout_mask_sums` and `rollout_id` plumbing can normalize an episode's loss
  across multiple context segments. The scheduler counts unique rollout IDs,
  so compaction need not inflate the batch or the group. Verify equal episode
  weight even when segment counts and packing differ.
- `Sample.append_response_tokens` supports masks, behavior log-probabilities
  and policy versions. Our adapter must retain those fields rather than relying
  only on the old inference-only trace implementation.
- Reuse the existing train loop, scheduler, checkpointing, queue transport and
  weight synchronization. No new training loop, scheduler or model architecture
  is proposed. Any required changes should stay in adapters/configuration and
  small contract fixes with regression tests.

## Analysis completed

14 current-main Sample contract tests and 10 selected async configuration/recovery
tests passed on CPU. Six GPU/backend-objective tests were deliberately deselected.
The initial test invocations exposed missing pytest/Transformers in separate
existing environments; rerunning with the required existing packages passed.
This does not validate actual trainer numerics, model support or GPU memory.
[Sample tests](sample-contract-tests.log) · [Async tests](async-contract-tests.log).

Nothing needs to wait for another kernel survey or a new reward redesign. The
model/backend choice, actual probability alignment, episode-level grouping and
resource sizing are the concrete gates before the first update.
