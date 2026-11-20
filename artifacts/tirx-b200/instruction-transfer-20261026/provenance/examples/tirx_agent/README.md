# B200 GEMM agent

The current workflow generates a native B200 BF16 GEMM from a task description
and mathematical reference. The default workspace contains no starting kernel.
Public TIRx/B200/PTX references are searchable; examples are supplied only in
explicitly labeled diagnostic controls.

The latest [instruction/effort comparison](../../artifacts/tirx-b200/instruction-transfer-20261026/README.md)
tests seven DeepSeek conditions, five rollouts each. Provider-neutral instructions,
text observations, low reasoning effort and terminal grading pass 5/5 at a 25,429
generated-token mean: 17% below the retained/high direct control. Matched
low-effort Codex passes 5/5 including terminal grading at 24,324 tokens, a 4.5%
remaining gap. During interaction alone Codex passes 4/5, and the corresponding
gap is 17.4%; the endpoints must remain distinct. The study also tests instruction
transfer to three local checkpoints under their native tool/template bindings.

The initial [neutral discovery comparison](../../artifacts/tirx-b200/deepseek-rollouts-20261025/README.md)
passes 128³ in 3/3 Codex runs, 3/3 DeepSeek-through-Codex runs, and 2/3
DeepSeek direct-controller runs, with independent GPU rechecks.

Start with [reproduction commands](../../setup/tirx-b200/README.md),
[measured evidence](../../artifacts/tirx-b200/EVIDENCE.md), and
[reward analysis](../../artifacts/tirx-b200/REWARDS.md).

## Implementation

- `explore_b200.py`: task, no-starter/example conditions, native model tool formats,
  trusted CPU checks and recorded episode launch.
- `core.py`: tool loop, optional instruction text, original sampled IDs/log probabilities, masked observations,
  candidate bookkeeping, fresh final validation and reward.
- `inference.py`: local Qwen, gpt-oss and GLM Transformers inference.
- `environment.py`: offline CPU container with bounded commands and persisted logs.
- `kcoral_evaluator.py`: isolated B200 numerical evaluation and timing.
- `alignment.py`: independent sampled-token/logprob/mask validation.
- `generate.py`: separate SGLang/Slime integration hook; it has not demonstrated
  end-to-end RL training in this study.

Synccheck, Racecheck and PTX dump are available to the model. The trusted evaluator
independently checks source identity, CPU verdicts, nine GPU cases and native
instructions. Final validation uses the immutable best eligible source in a
fresh GPU request. Infrastructure failures are excluded from capability results.

Failed submissions return evaluator feedback and permit another attempt within
the existing turn/context budget. A submission ends the search only when the
current candidate is correct and eligible; the retained best snapshot is then
freshly rechecked. A model can still explicitly finish without a successful
candidate, which receives the normal failure reward.

To judge a saved final candidate even if the agent never explicitly evaluates it,
use `--evaluate-final-candidate` with `explore_b200.py`, or set
`TIRX_EVALUATE_FINAL_CANDIDATE=1` for the Slime generation hook. This option is
off by default for historical reproducibility. It evaluates only source bytes
that have not already been judged in that episode, preserves the best verified
snapshot, and still requires its fresh recheck. It adds no model turn, feedback
tokens or trainable tokens. `tirx_terminal_evaluation` records this separate
evaluation; the original termination reason and truncated/completed status remain.
An infrastructure failure still propagates rather than becoming a kernel reward.

To select an instruction profile for local experiments, pass `--instructions-json`
to `explore_b200.py`. Only the text is transferred into the model's existing native
system-message template; native tools and sampled tokens/log probabilities retain
their original bindings. Historical defaults are unchanged. See the
[profiles and measured API configuration](../../setup/tirx-b200/profiles/README.md).

## Reward and limits

The current terminal reward is -1 when there is no independently verified correct,
eligible candidate. Otherwise it is
`1 + clip(log2(baseline_ms / latency_ms), -0.5, 1)`.
Compiler/checker observations are model feedback, not partial-credit rewards.
All seven historical A@B no-starter trials received -1, including the GLM trial that
emitted PTX. See the reward analysis for a proposed, unimplemented curriculum.

The local-model trials retain training-compatible Sample records; no RL training
result is claimed. The newer API study retains provider usage and native tool
histories, without sampled token IDs or behavior log probabilities, so those
archives are evaluation evidence rather than on-policy Sample records. The
authoring contract accepts one inline native kernel or a supported native factory
with tensor-map host setup; arbitrary Python launch callbacks remain unsupported.

## Tests

```sh
python3 -m unittest examples.tirx_agent.test_core examples.tirx_agent.test_b200
```

The numerical-oracle test additionally requires the pinned NumPy/ml_dtypes environment:

```sh
/tmp/ruihangl-b200/exploration/inference/bin/python -m unittest \
  examples.tirx_agent.test_b200_numerics
```

Tests cover controller behavior and source/numerical contracts. The evidence
contains the separate real harness and GPU validation. Old 4090/vector-add
launchers and guided one-line-edit experiments have been removed.
