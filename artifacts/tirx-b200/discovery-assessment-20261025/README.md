# Discovery baseline and model-capability assessment

This update changes future experiment defaults and evaluates the next useful
comparison. It does not add a new model rollout, spend API credit, train a model,
or rewrite the completed twelve-run matrix. The independent judge and reward
are unchanged. [CPU tests](unit-tests.log) pass: 41 tests, including failure →
feedback → repair → fresh recheck and repeated failure at the turn limit.
These are existing manually invoked prototype test modules, outside Slime CI.

## What was explicitly supplied

The previous adaptation prompt did not name a GEMM file directly, but instructed
the model to read EXPLORATION.md. That guide named `fp16_bf16_gemm.py`, called it
the closest reference, showed a runnable `make_kernel('bf16',1024,1024,1024)`
probe and export, and explained the zero-grid issue at 128. The model chose when
to execute the probe, but finding this reference was explicitly assisted.
The Codex baseline used the same earlier guide. Those results establish
empty-workspace performance with reference guidance, not unguided discovery.

Seed 50's direct 1024 test created/traced a factory result; it did not run the
1024 numerical GPU suite. The model then incorrectly used that success to
justify submitting the failing 128 wrapper. Seed 52 also knowingly submitted
an unusable wrapper. Their observed explanations and errors remain in the
[original actual-input traces](../tooling-rollouts-20261025/results.md).

The new guide removes the specific filename, 1024 recipe, task-specific schedule
advice and requirement to start with reference reuse. Generic API documentation,
public indexes, PTX manuals and the full kernel zoo remain searchable. The agent
may reuse code or write its own implementation. The explicitly named-reference
control still exists as `explicit-reuse`, and must remain labeled assisted.

## Implemented changes

- `submit` evaluates the current candidate. Failure or ineligibility returns the
  report and explicit repair feedback; it no longer ends the episode merely
  because the model submitted. The normal turn/context budget still applies.
- Successful submissions retain fresh validation of the best immutable eligible
  source. Previously verified candidates remain available at a later budget
  limit. A natural model finish can still end an unsuccessful episode; this
  change specifically addresses premature `submit` termination.
- The default image is now `tirx-rollout:b200-discovery-20261025`, whose guide is
  neutral about which reference and implementation approach to choose.
- `--draft-by-turn` remains optional and off by default. No model-specific export
  utility or new native file tools were added.

[Image validation](image-validation.json) confirms identical checker, source
contract, public reference and patch-helper bytes relative to the tooling image.
[Image identity](image.json) records the new digest. The built guide exactly
matches the repository guide. Historical image tags and sealed archives remain
unchanged. [Reproduction instructions](../../../setup/tirx-b200/README.md)
describe the new baseline and distinguish historical conditions.

## Is the turn-12 draft instruction useful?

There is no isolated evidence of benefit. GPT-OSS controls first wrote the
required candidate at turns absent/25/37; improved runs did so at 32/40/40.
None compiled. All three Coder-30B trials drafted by turn 10, yet none compiled;
Coder-Next drafted at 35/absent/16. The improved arm changed several things,
so these observations do not establish that the deadline caused harm either.

An imperfect early draft can be valuable when compiling it gives actionable
feedback and the model repairs it. A file write alone is not the desired
milestone. A useful next comparison should measure first actual compile/check,
error-to-repair latency and correct outcomes rather than compliance with a
file-creation deadline. Leave the numeric deadline off in the baseline; test it
later as a one-variable ablation if needed. Merely extending the context window
would not explain this matrix: all contexts stayed below 84K of 131K tokens.

## Should we build the proposed reference export?

Not as the next default intervention. Our observed Codex baseline did not use
such a utility. It studied the reference, wrote a smaller one-CTA kernel, and
made two localized PTX/DSL repairs. Compilation was reached at 4,856 generated
tokens and correctness at 5,986. Its behavior supports general reading, editing,
probes and feedback-driven repair; it does not establish that a GEMM-specific
export workflow is the best route.

The packaging obstacle is real: unchanged public-source copies are specially
accepted, whereas edited copies must satisfy the general factory restrictions.
The Coder-30B engineering replay proves that useful adaptation logic can be lost
through packaging and incomplete copying. A neutral interface improvement could
be justified, but supplying a preprocessed GEMM reference would also change the
task and might hide a capability gap. First compare models using the same
ordinary development tools. Keep an exporter as an optional, separately labeled
ablation. General file reads with exact returned line ranges and continuation
positions are closer to ordinary editor behavior and do not prescribe a kernel.

## Which model experiment would be informative?

GPT-OSS dates to August 2025; OpenAI's [launch-era Transformers guide](https://developers.openai.com/cookbook/articles/gpt-oss/run-transformers)
is dated August 5, 2025. Age motivates testing alternatives, but is not itself a
causal explanation for failure.

As checked on October 25, 2026:

| Candidate | Verified provider identity | Why test it |
|---|---|---|
| DeepSeek V4.1 | API `deepseek-flash`, currently V4.1-Flash-1017 | First inexpensive modern-model probe; official Responses API/Codex integration enables a same-model comparison across agent loops |
| Flagship GLM | API `glm-5.3` | Different model from the locally tested `GLM-5.3-Flash`; a second family if the first probe leaves uncertainty |

Sources: [DeepSeek model/pricing table](https://api-docs.deepseek.com/quick_start/pricing/),
[DeepSeek Codex integration](https://api-docs.deepseek.com/quick_start/agent_integrations/codex/),
[GLM-5.3 API documentation](https://docs.z.ai/guides/llm/glm-5.3),
[Z.ai pricing](https://docs.z.ai/guides/overview/pricing).
Provider benchmark claims do not establish TIRx/B200 kernel ability. Record the
resolved API model/version at execution time because aliases can change.

The local machine already has all indexed weight shards for DeepSeek-V4.1-Flash
(48 shards, 510,296,708,312 bytes) and GLM-5.3-Flash (62 shards,
328,337,455,672 bytes). This is a file-presence check, not inference validation.
The cached DeepSeek checkpoint must not be assumed identical to API revision
1017. A local DeepSeek trial avoids API spending but introduces a new large
inference/backend validation project; an API pilot reduces that uncertainty.

The older [GLM-5.3-Flash experiment](../glm53-20261024/EVIDENCE.md) used an earlier
A@B task/interface and different budgets. It emitted PTX with tcgen05 but failed
alignment checks. It is neither a current flagship GLM result nor a controlled
comparison with the latest A@B.T matrix.

## Proposed pilot, before purchasing both services

1. Freeze the neutral discovery task, public KB, CPU development environment,
   independent B200 judge and allowed tools. No starter, named GEMM hint, export
   utility or forced draft turn. Retain first-correct stopping and fresh recheck.
2. Re-establish the existing Codex model baseline under that same neutral guide.
   Its earlier guided success cannot be reused as a discovery-condition result.
3. Run DeepSeek V4.1 through the same Codex CLI/tool bridge, then through our
   rollout controller using its native API tool protocol. Start with one complete
   pilot per condition; expand to three independent attempts if transport and
   accounting checks pass. An HTTP adapter for our controller is not implemented
   by this assessment and must preserve provider reasoning/tool state correctly.
4. Use the same task, task-tool-call/context budgets and no human edits. Report
   input/output/reasoning/cached usage as supplied by each provider, wall time,
   first source, first native compile, checker results and first correct kernel.
   Missing usage fields stay unknown; API traces are not automatically valid
   on-policy training records with original sampled IDs and log probabilities.
5. Add flagship GLM only if a second family would resolve remaining uncertainty.
   Match API revisions when comparing local and hosted serving; otherwise model
   version and serving backend remain confounded.

| Observed outcome | Supported interpretation |
|---|---|
| DeepSeek succeeds in both loops | A contemporary open-model family can solve this task; the earlier model/configuration choice matters |
| Same DeepSeek version succeeds in Codex but fails in our loop | Prioritize agent transport, context handling, tool feedback and interaction policy |
| Codex's existing model succeeds under the neutral guide, DeepSeek fails in both | Stronger evidence of a capability gap under this task/budget, still based on few runs |
| Both fail after removing the guide hints | The old success does not establish success in the harder discovery condition |
| Both reach compilation but fail numerics | Inspect kernel semantics and checker feedback rather than tool formatting alone |

A single rollout may contain many model/tool turns; success means the first
correct kernel within that uninterrupted episode, without operator repairs.
Repeated episodes estimate reliability. One successful episode establishes
feasibility, not reliable pass@1. No success-rate threshold is inferred from
three trials.

## Spending assessment

Start with DeepSeek, not two subscriptions. At the published peak rates,
1M uncached input tokens plus 50K output tokens would cost about **$0.36** for
DeepSeek V4.1 Flash and **$1.62** for flagship GLM-5.3. These are illustrative
usage calculations, not guaranteed episode prices: repeated conversation
history counts toward input billing, reasoning counts depend on provider usage,
and cache/off-peak discounts may apply. A modest metered pilot budget is enough
to learn whether a larger study is justified; verify the account's actual
minimum top-up and enforce a spend cap before execution. Z.ai lists metered API
pricing, so a coding subscription is not automatically the necessary purchase.
No API key or balance is needed for the preparation and assessment performed here.
