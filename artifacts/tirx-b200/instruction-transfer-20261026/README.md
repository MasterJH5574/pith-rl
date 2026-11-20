# Instruction and reasoning-effort transfer study

**Completed: 35 DeepSeek episodes and 33 local-model episodes.**
The best direct setting reduced generated tokens by **17.0%** against the direct
control. Its mean to first verified correctness is **25,429**, versus **24,324**
for matched low-effort Codex: a **4.5% observed gap**, with both at 5/5 including
terminal grading. During interaction alone the gap is **17.4%**, with 5/5 direct
and 4/5 Codex successes. Five episodes per arm leave substantial uncertainty.

The transferred profiles did **not** unlock a valid native-MMA kernel in the
local checkpoints: GPT-OSS 0/15 and the two Qwen Coder variants 0/9 each.
However, one GPT-OSS scalar kernel passes all nine numerical cases twice in a
separate diagnostic. It remains ineligible and receives −1 under the original
tensor-core task. Prompt improvements help DeepSeek efficiency, but do not remove
the older models' native-kernel capability gap in the tested environment.

Start with [the detailed evidence](evidence.md),
[API calculations](api-comparison.json), [local results](local-results-table.md),
and [condition/token audit](condition-audit.json).

This study tests whether the remaining direct-controller token overhead can be
reduced without losing correctness, then tests transfer to GPT-OSS-120B,
Qwen3-Coder-30B-A3B-Instruct and Qwen3-Coder-Next. The task is a single empty-workspace
rollout implementing 128³ BF16 `A @ B.T` with native B200 `tcgen05` and TMEM.
There is no supplied starter or designated reference filename.

## Conditions

All API conditions use DeepSeek-V4.1-Flash (`deepseek-flash`), text tool results,
the same task/tool implementation, pinned development image, 48 task-tool calls,
131,072 configured context, at most 32,768 output tokens per request, terminal
evaluation, and fresh independent GPU rechecks. Each condition has five completed
model episodes; interrupted provider responses are retained separately.

| Arm | Integration | Coding instructions | Reasoning effort |
|---|---|---|---|
| D | Direct | Retained 16,979-character profile | High |
| N | Direct | Neutral 3,913-character profile | High |
| K | Direct | Retained profile | Low |
| L | Direct | Neutral profile | Low |
| G | Direct, namespaced tools | Neutral profile | Low |
| E | Codex | Its retained profile and integration context | High |
| F | Codex | Its retained profile and integration context | Low |

The neutral profile is a substantive shorter rewrite, not just removal of vendor
names. The profile-by-effort comparison distinguishes it from changing inference
effort. Codex retains its extra environment/tool-discovery context and its normal
context management; the study does not claim byte-identical complete inputs.
Both controllers preserve provider reasoning state. The direct controller sends
its complete history; Codex can compact it.

Local models receive historical local instructions, the retained coding profile,
or the neutral coding profile at seeds 60, 61 and 62. GPT-OSS additionally receives
each new profile with low reasoning effort. That is 15 GPT-OSS episodes and nine
episodes per Qwen variant, 33 total. Qwen Coder runs without a separate thinking
mode. All local profiles use the model's native system-message template, tool
format and original sampled token/log-probability recording. This transfers
instruction text, not DeepSeek's message-role handling.

Local controls use the **current** environment, editing tools and terminal judge.
Consequently these comparisons isolate instruction/effort transfer; comparison
with older archived environments is descriptive, not a randomized estimate of
every environment change together.

## Measurement

Generated tokens include provider-reported reasoning tokens. Tokens to first
correctness include the entire response that issued the successful evaluation.
Exact tool-argument joins to completed responses avoid undercounting when a
streamed Codex tool call starts before its response's usage record arrives.
Input/cache tokens are separate from generated tokens.
For terminal-only successes, count all episode output before terminal evaluation,
including output after rejected over-budget calls. The older last-accepted-call
artifact count is retained separately rather than presented as time to verification.

Success within the interaction budget, successful terminal-only artifacts and
failures are reported separately. Terminal checking adds no model-generated
tokens. A failed or prematurely finished attempt is never treated as an efficient
success. Operational token cost includes failed attempts and the known output of
infrastructure interruptions; the latter is a lower bound where a response's
usage was lost.

Every accepted artifact must pass the source contract, trusted synchronization
and race checks, nine GPU numerical cases and a fresh recheck of the same source
hash. No candidate was manually repaired. API histories are evaluation evidence,
not on-policy training samples; local sampled-token alignment is checked.

## Reproduction and evidence

- [Study plan and dated amendments](study-plan.json)
- [Frozen instruction profiles](profiles/)
- [API launcher](../../../setup/tirx-b200/run_api_study.py)
- [D/N/E driver](run_deepseek.py), [L driver](run_low.py),
  [K driver](run_retained_low.py), [F driver](run_codex_low.py),
  [G driver](run_namespace.py)
- [Local-model driver](run_local.py) and [shared queue](run_local_queue.py)
- [Exact response joins](analyze_behavior.py), [phase analysis](analyze_phases.py),
  [local analysis](analyze_local.py), [summary](summarize.py)

Use a fresh output directory to repeat an episode. Existing runs are retained,
including model failures, and are not overwritten or resampled. API credentials
are loaded by the local proxy and are excluded from its retained requests.
The source, task, image, command and model snapshot are recorded with each run.
The reusable API task now lives in `setup/tirx-b200/prompts/gemm-bf16-nt-128.txt`;
[prompt-location-validation.json](prompt-location-validation.json) verifies it is
byte-identical to the historical artifact used in these runs. This relocation
changes no task text or measured outcome.
The GPU scheduler uses only idle healthy devices; infrastructure replacements
and the unavailable GPU are recorded separately.


## Repeat the recommended API condition

Run from the repository root, with the existing private Docker daemon and B200
judge available. Start a new recording proxy (in another terminal) with a fresh
output directory and an explicit spending cap; it reads `DPSK_API_KEY` without
placing the credential in model inputs:

```sh
python3 setup/tirx-b200/deepseek_proxy.py \
  --output /tmp/tirx-repeat-api --port 8912 --cap-usd 5
```

Then run one empty-workspace rollout:

```sh
python3 setup/tirx-b200/run_api_study.py \
  --output /tmp/tirx-repeat-direct-L --controller direct --model deepseek-flash \
  --instructions-json setup/tirx-b200/profiles/provider-neutral-coding.json \
  --tool-result-format text --reasoning-effort low --evaluate-final-candidate
```

For the matched Codex comparison, use `--controller codex --reasoning-effort low
--evaluate-final-candidate` and omit the direct-only instruction/result-format
options. See each recorded `.command.json` for the exact study invocation. The
proxy must be stopped after the intended experiments; its conservative uncached
cost bound is separate from the account's actual balance change.

Local episode commands are under `local/*.command.json`; each records the model
snapshot, native reasoning setting, profile, seed and budget. To repeat one,
choose a fresh output directory and an idle healthy inference GPU, set
`INFERENCE_GPU_UUID`, `B200_PYTHON`, `DOCKER_HOST` and `PITH_TIRX_JUDGE_LOCK` as in
[run_local.py](run_local.py), then execute the recorded command. Do not rerun the
study's scheduler against its sealed output directory. The 8,192-token generation
setting is a transport chunk: unfinished model output continues from the exact
sampled prefix until the total context budget is reached.

The study archive includes [captured controller/setup source](provenance/) and
[pinned tokenizer/configuration assets](provenance/model-assets.json) for all
three local checkpoints so recorded token IDs can be decoded without relying on
a transient cache. It excludes model weights, virtual environments and Docker image
binaries. Their pinned revisions, package/runtime settings and image digest are
recorded; complete generated trajectories, candidates, observations and checks
are retained.


## Changes and practical conclusions

- Added a provider-neutral 3,913-character coding profile and explicit API
  reasoning-effort and optional tool-namespace controls. The retained profile is
  16,979 characters. The successful combination is neutral instructions, text
  observations, low effort and terminal grading; shorter instructions alone at
  high effort were worse, and namespacing did not save tokens.
- Added local `--instructions-json` support while preserving native tool/chat
  templates and original sampled-token records. Historical defaults remain
  available for reproducibility. All 48 CPU unit tests pass. A final robustness
  fix prevents the legacy instruction delimiter from trimming arbitrary custom
  text; [validation](instruction-override-validation.json) confirms it changes
  none of the measured profiles.
- Audited complete provider-response usage, first-verification endpoints,
  source versions, all 192 archived local draft instances (179 distinct sources),
  and native-token alignment. The [actual-input audit](native-prompt-audit.json)
  verifies delivered instructions, task text and native tools. Residual L/F output overhead is +1,557 reasoning tokens and −452
  other tokens on average. It is not evidence of an oversized code/tool syntax
  burden. Most local failures also occur with valid tool syntax and KB access.
- Keep low effort specific to the measured DeepSeek baseline. Do not adopt it
  globally for older models: five of six GPT-OSS low-effort runs finished early.
  A separate correctness-first task/reward curriculum is a promising next test
  for local models, since the scalar diagnostic passes numerics but earns no
  credit under the current native-MMA gate. No reward change or RL training was
  performed here.
- Before chasing the remaining approximately 5% pilot gap, confirm the selected
  setting on fresh repetitions and other shapes. The observed bootstrap interval
  spans approximately −19% to +40%; an exact stable overhead is not established.

The API account balance decreased by **$1.29**, from $33.60 to $32.31, and the
recording proxy was stopped. The [48-test log](unit-validation.log),
[credential scan](credential-scan.json) and [spending record](spending.json)
are retained with the experiment.

## Durable trajectory archive

[trajectories.tar.gz](trajectories.tar.gz) contains complete API requests,
responses and streams, Codex sessions, local original token/log-probability/mask
records, all candidate versions, delivered observations, checker/GPU reports,
diagnostic copies, reproduction scripts and pinned tokenizer/configuration
assets. It lives on `/raid`, independent of transient `/tmp` workspaces.
[trajectory-manifest.json](trajectory-manifest.json) records every member's hash;
all members were read back and verified, and [SHA256SUMS](SHA256SUMS) covers the
archive and expanded evidence. This is a local durable backup, not an off-machine
replica. Older sealed archives were not rewritten.

To check and restore from this directory:

```sh
sha256sum -c SHA256SUMS
mkdir /tmp/tirx-study-restored
tar -xzf trajectories.tar.gz -C /tmp/tirx-study-restored
```
