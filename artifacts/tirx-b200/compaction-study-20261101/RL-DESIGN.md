# Compaction inside GRPO: proposed data contract, not an implemented experiment

Historical design note. Update: [reward v2 validation](../reward-validation-20261103/README.md) and [inference-only pilot](../compaction-pilot-20261103/README.md) followed; no RL training. Original status, 2026-11-02 UTC: Compaction experiments and larger
GEMM experiments remain on hold. No RL training or compaction rollout was run.

## What the literature actually does

- [Kevin, §4](https://arxiv.org/html/2507.11948v1): parallel trajectories contain
  serial refinement turns. The same policy writes a kernel and short summary;
  later turns retain kernels, summaries and feedback, dropping prior full reasoning.
  Both kernel and summary receive the turn return. Discounted future kernel scores
  are normalized across the task's trajectory-by-turn samples. This is not a
  separate general-purpose rolling conversation compressor.
- [ReSum, §3](https://arxiv.org/html/2509.13313v1): a separately trained summary
  tool compresses history. GRPO normalizes complete-trajectory rewards across the
  original group and broadcasts each advantage to that trajectory's segments.
  The acting policy learns to continue from summaries; external summary tokens
  are not its sampled actions.
- [CompactionRL, §4](https://arxiv.org/html/2607.05378v1): the policy generates
  summaries under a fixed instruction, resumes with summary plus recent complete
  exchanges, and trains both execution and summary tokens on task reward. It uses
  PPO with token-normalized loss and credit propagation across segments. It warns
  that treating segments as independent GRPO group members duplicates rewards.

These are different recipes, not evidence that one universally wins. ReSum shows
that GRPO does not inherently require an expanding task set or a switch to PPO.

## Episode identity and growth

A task has 20 sibling rollout episodes. Each continues its own workspace after
compaction; it does not spawn another group. Three execution segments per episode
produce 60 execution segments, still 20 terminal outcomes. Summary-generation
segments add linear work. Exponential growth only occurs if we deliberately branch
20 fresh continuations at every boundary, which this proposal does not do.

Do not put 60 segment rewards into the 20-member group statistics. Compute the
20 complete-episode rewards and advantages first, then attach each episode's
advantage to all of its trainable output tokens. Segment minibatching is a storage
and compute decision, not a new task-sampling operation.

## Who summarizes and which tokens train

| Variant | Summary author | Direct actor loss on summary output |
| --- | --- | --- |
| Deterministic evidence packet | Controller | None |
| Frozen external summarizer | Separate model | None; treat as observation |
| Actor summary, masked | Current rollout policy | None; actor learns to consume summaries |
| Actor summary, trainable | Current rollout policy | Yes, as another sampled action |

For the last variant, freeze a rollout-policy snapshot for collection. Record the
actual summary prompt, sampled tokens and old log probabilities. During training,
replay that exact prompt and optimize the sampled summary tokens using task return.
There is no differentiation through discrete sampling, and no backward pass through
the entire interactive environment. Summary text reused as later input has no
second direct response loss. Prompt and tool-response tokens also have no direct
policy loss. This does not mean conditioning-token representations cannot affect
parameter gradients in an ordinary forward/backward pass.

If an external model wrote the summary, do not pretend those tokens were sampled
from the actor and insert actor log probabilities afterward. That would require a
different, explicitly designed off-policy/distillation objective.

## Minimal proposed GRPO loop

This is our suggested starting point, not Kevin's exact algorithm. It uses a
terminal verified task score and whole-episode group normalization. All generated
summary tokens count against the same budget as coding/tool-call generation.

```python
for tasks in task_batches:
    old_policy = freeze_snapshot(policy)
    groups = []
    for task in tasks:
        episodes = []
        for sibling in range(20):
            env = fresh_workspace(task)
            context = initial_context(task)
            records, budget = [], generation_budget
            while budget > 0 and not env.terminal:
                # Only at a complete tool-call/result boundary; reserve room.
                if needs_compaction(context) and can_compact(budget):
                    request = context + summary_instruction
                    summary = sample(old_policy, request, budget=summary_budget)
                    records.append(record_exact(request, summary, train=True))
                    budget -= summary.generated_tokens
                    context = rebuild(task, summary.text,
                                      env.model_visible_evidence(), recent_pairs)
                else:
                    action = sample(old_policy, context, budget=budget)
                    records.append(record_exact(context, action, train=True))
                    budget -= action.generated_tokens
                    observation = env.execute(action)
                    context = append(context, action, observation)
            episodes.append((records, verified_task_score(env)))
        advantages = normalize([reward for _, reward in episodes])
        groups.append((episodes, advantages))

    losses = []
    for episodes, advantages in groups:
        for (records, reward), advantage in zip(episodes, advantages):
            # Replay EXACT contexts; never regenerate the stored summaries.
            per_token = clipped_policy_losses(policy, old_policy, records,
                                               advantage=advantage)
            # Mask prompt/tool tokens; avoid giving each short segment
            # the weight of an entire long episode. Add configured KL term.
            losses.append(sum(per_token) / count_trainable_tokens(records))
    optimizer_step(mean(losses))
```

Production code needs explicit failure handling, a bounded compaction count,
minimum progress between compactions, and termination when insufficient budget
remains. Reserve space for the summary prompt and output before filling context.
Log loss masks and old log probabilities during sampling, not by reconstructing
an approximate transcript later. Training batches may pack segments, but must
preserve the intended per-episode weighting and exact attention contexts.

Equal per-episode weighting above is a deliberate starting choice. Token-global
weighting is another choice; neither should accidentally become equal weighting
of every segment, which overweights episodes that compact more often.

## Frozen v1 decisions (2026-11-03; design only)

Normalize once per original task group of 20 complete sibling episodes from
the same policy snapshot, settings and budget. For the freshly verified best
eligible kernel use the raw task reward version selected by the reward revision.
Use population standard deviation and A = (R - mean) / (std + 1e-6); identical
rewards give zero advantages. This is a numerical epsilon, not a timing-noise
threshold. Resolve or withhold ungradable outcomes before forming statistics.
Broadcast A to each episode's trainable action tokens. Average their losses over
the whole episode, then equally over episodes, then over task groups. Never
count an episode twice because it compacted. Optimize policy-authored summary
tokens once if jointly training summaries; prompt, observation and reused input
tokens carry no direct loss. Exact retained contexts are mandatory. Separate
sequences vs packing with equivalent attention and positions remains undecided.

The canonical [compaction prompt v1](../../../setup/tirx-b200/prompts/compaction-v1.txt)
is fixed, with a 2,048 generated-token ceiling charged to the episode budget.
For the first inference mechanism the controller triggers at a complete exchange,
before the window fills, and the rollout policy writes the note. Initial notice
when this feature is enabled: “The controller may summarize earlier conversation
when context space becomes limited. Your workspace files and saved evaluation
records persist. Continue from the checkpoint and recent observations, and reread
referenced files when needed. Compaction does not reset the task or replenish the
episode budget.” No model-initiated compact tool in v1. These prompts are now opt-in for inference; full history remains the default.

The controller separately carries authoritative, model-visible evidence records
and exact files. A generated note cannot change a source hash, upgrade a failed
check, or turn an untested claim into a measurement. Memory stays within the same
episode; there is no cross-task or cross-episode lesson bank in this proposal.

## Limits and a sensible eventual sequence

Terminal advantage broadcast is simple but coarse: it cannot tell exactly which
summary detail caused improvement. If the best kernel was already found before
compaction and later behavior never changes reward, summary learning receives
little useful signal. Identical rewards in a group also provide no relative
policy-gradient signal. Kevin-style future returns or critic-based methods are
possible later choices, not necessary components to implement compaction itself.

Order of work: [revise and validate the raw reward first](../REWARD-REVISION.md).
Only after that, implement exact segment recording and the minimal inference
mechanism, check continuation integrity, and compare against full history from
matched checkpoints. A fixed-boundary pilot is distinct from automatic triggering.
Record verified latency versus total generated tokens, forgotten constraints,
repeated errors and input cost. RL training remains deferred.

Our existing controller conflates active context with the immutable trajectory.
A future implementation must separate them and record `task_id`, `trajectory_id`,
`segment_id`, policy version, exact input/output token IDs, masks, old logprobs,
workspace provenance and shared budget. A concatenation of pruned history with
future actions is not a valid replacement for those exact-context records.
