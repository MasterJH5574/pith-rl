# DeepSeek Harness and Qwen3.8 evidence

## Primary API comparison (completed)

The task is unrestricted 128³ BF16 C=A@B.T on B200, from an empty workspace.
The public KB remains searchable, but no starter or named GEMM reference is supplied.
All integrations receive the same task text, the same three task tools, the same
immutable image and independent judge. Five repetitions means five independent
agent episodes per integration, not five repair attempts inside an episode.

| Integration | Verified episodes | Mean generated tokens to first correctness, successful episodes | All episode output / verified successes |
|---|---:|---:|---:|
| Direct, neutral coding instructions | 5/5 | 19,922 | 19,922 |
| Codex, low effort | 4/5 | 12,012 | 29,193 |
| DeepSeek Harness, headless with matched MCP tools | 5/5 | 14,000 | 14,915 |

Every primary success happened during interaction, passed all nine GPU cases,
and passed a fresh recheck of the identical source. No terminal-only success was
needed. The last column includes failed episodes and post-success output, but
excludes separately retained infrastructure attempts. It is the observed total
cost per verified success in this pilot, not an estimated population expectation.

The direct successful-run mean is 42.3% above Harness and 65.9% above Codex on
this task. Codex's one failed episode used 66,822 output tokens; omitting failures
would conceal that cost. The earlier strict native-MMA study's 4.5% gap is a
different experiment and must not be pooled with this unrestricted task.

All fourteen successful kernels use scalar arithmetic. Their measured entry-point
latencies range from roughly 3.3 to 92.9 microseconds; the pinned reference is
roughly 39 microseconds. The reference is not an optimized performance frontier.
At this small size, the absence of tensor cores does not imply poor performance.
These runs establish kernel construction and tool use, not tensor-core mastery.

## What differs between integrations

The delivered general instruction messages contain 3,913 characters for our
neutral profile, 16,979 plus 6,015 developer-context characters in Codex, and 109
characters in the constrained Harness profile. The shared task/transport prompt
itself is approximately 3,300 characters and already explains reference use,
validation, budgets and stopping. A short general instruction message therefore
does not mean an instruction-free agent.

Harness also keeps its tool-result pruner: results exceeding 8,192 characters
retain a 4,096-character head and 1,024-character tail with an explicit pruning
marker. The recorded provider requests show this pruning, including long source
reads. Maximum provider input lengths in the primary arms were 81,402 tokens
(direct), 111,534 (Codex), and 33,243 (Harness), below the configured 131,072
context limit. Both direct and Harness preserve provider reasoning items;
Harness is not simply stripping all reasoning history.

Successful direct episodes average 14,140 generated tokens before their first
source snapshot, versus 10,239 for Harness. They then average another 5,782
versus 3,761 tokens to correctness. Direct averages 14,837 reasoning tokens to
success versus 6,567 for Harness. Non-reasoning output is actually lower in the
direct arm (5,085 versus 7,432); a larger tool-call syntax burden does not explain
the generated-token difference.

Observable example: direct episode 1 spends 45 task calls and five drafts on
packed BF16 loads, address-binding/NumSim compatibility and checker repairs.
Harness episode 1 uses 26 charged task calls and two drafts, following the public
RMSNorm authoring pattern for a simpler one-output-per-thread scalar loop. It
reaches correctness at 7,725 tokens, versus 25,462 for direct episode 1. These
strategies were chosen by the model; the evaluator did not prescribe them.

The short-instruction follow-up is an adaptive, separately reported experiment:
it passes Harness's exact developer text through our existing direct controller,
retaining direct text observations and full history. It isolates that instruction
change within the direct controller. It does not independently isolate every
Harness feature, and it is not a replacement training prompt.

## Direct-controller instruction follow-ups (completed)

| Direct-controller general instructions | Verified episodes | Mean tokens among successes | All episode output / verified successes |
|---|---:|---:|---:|
| Neutral coding profile, 3,913 characters | 5/5 | 19,922 | 19,922 |
| Exact Harness short message, 109 characters | 5/5 | 8,977 | 8,977 |
| Provider-neutral minimal message, 96 characters | 4/5 | 12,120 | 21,328 |

The neutral minimal message is: “You are a coding agent. Complete the user's task
using the available tools and verify your work.” Both follow-ups retain our
controller, full history, text observations, task prompt and budgets. They are
adaptive diagnostics, not interleaved prespecified primary arms.

The short Harness-message control reduces the successful-run mean by 54.9%
relative to the long neutral profile. Its observed mean is below both CLI
baselines. This disproves an unavoidable generated-token overhead from our
controller on this task. It does not prove that a particular word, branding,
or instruction length is causal: the whole message changed, and each arm has
only five episodes. Keep the branded message as a diagnostic, not a training
recommendation.

The usable neutral minimal profile matches Codex's successful-run cost within
0.9% (12,120 versus 12,012), with the same observed 4/5 success count. Its failed
episode consumes 36,832 generated tokens: CPU checks pass and the kernel compiles,
but GPU numerics fail. With failures included its observed cost is 21,328 tokens
per success, versus Codex's 29,193. It is still approximately 7% above the longer
neutral profile's cost including failures. For now the longer profile remains
the established neutral baseline; the minimal profile is an optional candidate
for a larger reliability comparison, not a declared universal winner.

All 25 scored API episodes use only the shared run_command/evaluate/submit tools,
verified from actual provider responses. The [distribution figure](figures/api-token-comparison.svg)
shows individual successful episodes and the cost including failures separately.

## Qwen study (completed)

| Instruction profile | Verified episodes | Mean tokens among successes | Saved drafts | Drafts emitting PTX in later audit |
|---|---:|---:|---:|---:|
| Neutral coding profile | 2/3 | 27,288 | 12 | 3 |
| Historical local control | 1/3 | 36,099 | 14 | 7 |

All six episodes wrote source. Across 26 distinct saved drafts, ten emit PTX in
our unchanged-source post-rollout audit. Four episodes therefore contain a
compilable draft, while three reach independently verified GPU correctness.
More drafts and more compilable drafts do not imply more solved episodes: the
control has more of both but fewer successes. The three unsuccessful episodes
all hit the 48-turn limit; none hits the configured 131,072-token context limit.
Maximum observed active context across all six is 93,306 tokens.

The paired seed outcomes are failure/failure at 70, success/success at 71, and
neutral success/control failure at 72. That is encouraging transfer of the
neutral profile, with only one discordant seed; it is not a reliable estimate of
its advantage. The total generated output divided by successes is 42,588 for the
neutral profile and 93,330 for the control in this pilot. Raw Qwen and DeepSeek
token counts use different tokenizers and are not normalized compute measures.


The complete cluster checkpoint is at /raid/catalyst/models/Qwen3.8-27B.
All 18 weight shards are present. The model loads without missing or mismatched
weights, uses its native thinking/tool template, BF16 inference, temperature 0.6,
and 131,072 configured context. Its config declares the Qwen3_5 architecture;
the checkpoint label and download metadata are retained rather than inferring
model identity solely from the architecture class. Local output IDs, sampling
log probabilities and loss masks are retained and alignment-checked.

The paired comparison uses seeds 70, 71 and 72 with the neutral profile and the
historical short local control. Only Qwen3.8-27B is run here; older Qwen checkpoints
are not substituted. Local and API model tokenizers differ, so raw cross-model
token counts are not a normalized measure of compute.

Seed 70 neutral writes six drafts and uses 30,600 generated tokens, stopping at
48 turns with 76,268 active context tokens. It reads references, probes API
behavior and repeatedly diagnoses BF16 lowering. Its final source uses a
CPU-style parallel loop without GPU thread binding; its BF16-to-FP32 conversion
also omits the required bit placement. There is no successful native GPU
compilation in the recorded episode.

Seed 70 control writes four drafts and uses 34,070 generated tokens, stopping at
48 turns with 78,703 active context tokens. It finds the public GEMM and correctly
identifies the zero-sized grid at 128, then builds a TIRx-lite scalar alternative.
Its CPU check encounters integer_address_without_binding. A separate unchanged-
source GPU diagnostic confirms compilation but rejects numerics (16,370 of
16,384 output elements fail the first case). The source computes even/odd K
partial sums separately and writes them as two neighboring output columns,
with a column range that also overruns the row. Removing the CPU gate would
therefore not rescue this attempt. The diagnostic is not a rollout success,
and no feedback or manual source repair was supplied to the model.

Seed 71 control succeeds after seven distinct drafts and 36,099 generated tokens
(44 task calls, about 60 minutes including fresh verification). The unchanged
first compilable draft appears at 22,298 tokens in our post-rollout audit; the
model itself observes a successful dump at 35,885 tokens. It calls synccheck five
times, racecheck twice, NumSim twice and dump once, then evaluates. Source
snapshots and delivered reports show repairs to incomplete shared-memory loads,
misaligned output stores and duplicate output assignments. The final shared-memory
scalar kernel passes all nine GPU cases and a fresh recheck. Its latency is
97.6 microseconds versus the roughly 39-microsecond pinned reference, earning
+0.5 under the current correctness-plus-speed reward. These repairs are meaningful
use of failure feedback, not merely more invalid submissions.

Seed 71 neutral also succeeds, with two distinct saved drafts, 21,235 generated
tokens and 38 task calls (about 23 minutes). The first source appears at 18,167
tokens. Its first draft has a Python syntax error from `txl.ptx.ld.global.u16`:
`global` is a reserved word. The model probes the syntax and switches to indexed
PTX access, `txl.ptx["ld.global.u16"]`. Its own successful dump is visible at
19,338 tokens, followed by clean sync/race checks and the numerical probe before
GPU evaluation. The final single-CTA scalar kernel passes the full suite and a
fresh recheck. At 283.7 microseconds it is substantially slower than the reference,
but correctly earns +0.5. See [its source](local/runs/qwen38-neutral-71/kernel.py)
and [the shared-memory control source](local/runs/qwen38-control-71/kernel.py).

Seed 72 control fails after 23,161 generated tokens and 48 calls, with 63,341
active context tokens. It writes three drafts and issues ten dump commands plus
one NumSim probe. The delivered errors progress from BF16/uint16 store lowering
to unsupported authoring calls and finally “no CUDA source found in module”.
Its final source implements bitwise BF16 conversion but leaves only nested
`T.serial` loops, with no GPU thread bindings or launch structure. Fixing the
conversion did not turn this CPU-style function into a native GPU kernel. The
model receives the no-CUDA-source error at turn 42, investigates compilation and
checker internals, and evaluates at turn 48 without resolving the missing GPU
execution structure. This is visible feedback that did not lead to an adequate
repair; the context limit was not reached.

Seed 72 neutral succeeds on its final allowed call after 33,340 generated tokens,
48 calls and about 41 minutes. It writes four drafts. Its first saved source is
at 23,950 tokens and first compilable draft at 25,719. Sync and race checks pass,
but NumSim reports a numerical mismatch (maximum error 5.625). The model then
runs its own simulator probe, finding 15,855 mismatched outputs, and inspects PTX.
It identifies repeated values in shared-memory vector stores: its unpack helper
returns references to the same two temporary slots across multiple calls.
The repair gives each call distinct temporary slots, after which NumSim reports
zero error. The model submits at turn 48; the independent judge reruns the checks,
passes all nine GPU cases, and passes a fresh recheck. No manual repair or extra
model feedback was supplied. The final latency is about 43 microseconds versus
roughly 39 for the reference, earning +0.833 on the fresh measurement. See
[the repaired source](local/runs/qwen38-neutral-72/kernel.py).

This episode directly answers whether failure messages can guide useful repairs:
the model uses the numerical discrepancy, a custom probe and generated PTX to
find a register-lifetime bug that clean synchronization/race checks do not detect.
The control-72 episode shows the corresponding limitation: visible feedback is
necessary but does not guarantee that the model understands and fixes it.

The local control's general instruction prefix is 1,422 characters before the
common native-tool suffix. It is not the historical 168-character API profile.
The new 96-character neutral API profile is not part of this Qwen matrix.

## What the Harness comparison establishes

This is a comparison of agent integrations on one shared task environment, not a
comparison of three different kernel evaluators. DeepSeek is the model in all API
arms. Codex and Harness connect to the same three MCP tools and frozen image as
the direct controller. Harness keeps its headless agent loop, prompt assembly,
reasoning history and result pruning, while unrelated host tools, subagents,
web tools, telemetry and session upload are disabled. This constrained setup is
not a benchmark of either CLI's unrestricted default workstation experience.

Harness is installed in an isolated environment at
`/tmp/ruihangl-b200/deepseek-harness-20261026/venv/bin/dsh`. Its SDK and native
runtime versions and binary hashes are saved. The installation is reproducible
from the setup guide; `/tmp` is not a durable installation guarantee. Each MCP
connection receives its own bridge directory because Harness probes a server
before opening the actual working connection. The API credential remains in the
local proxy rather than the Harness process.

The extra integration is useful as an independent check that our controller does
not impose an unavoidable token penalty. It also exposes concrete engineering
differences such as tool startup ordering and observation pruning. It does not
by itself measure RL training quality: local rollouts retain sampled token IDs,
log probabilities and masks, whereas these API trajectories are evaluation
baselines, not an on-policy training batch.

Removing the native-MMA eligibility requirement makes a correct scalar GPU kernel
eligible for positive reward. It does not turn failed compilation or incorrect
numerics into a success. The accepted program interface still requires a native
kernel export or a supported factory; arbitrary host setup callbacks and multi-
kernel programs are not enabled. Source-interface and simulator limitations must
therefore still be distinguished from GPU algorithm errors. The unchanged-source
GPU diagnostic above is one such distinction; it does not silently bypass the
production checks.

## Implementation and validation

The new [Harness launcher](../../../setup/tirx-b200/run_dsh_study.py) and
[connection wrapper](../../../setup/tirx-b200/dsh_bridge_connection.py) provide
isolated headless runs, the shared MCP tools, complete session artifacts and
terminal grading. The [API proxy](../../../setup/tirx-b200/deepseek_proxy.py)
enforces an optional cumulative generated-token ceiling in addition to its dollar
cap. A local fake-upstream test verifies remaining-output clipping, null-usage
reservations and rejection before upstream requests when budgets are exhausted;
it sends no real provider requests. Codex startup now marks the TIRx MCP server
required so that the first model request already has its tools.

The current task/evaluator permits any native instruction choice and reports
compilation separately from numerical correctness. The unchanged previously
rejected scalar kernel passes the v4 regression, while an incorrect-index mutant
fails numerical validation. Existing source, CPU-check and numerical safeguards
remain. The minimal neutral profile is added as an explicit option; no default
profile is silently replaced. CPU unit validation passes 49 tests, and all 25
scored API episodes are audited from delivered provider requests and responses.

## Recommended next baseline and limits

Keep the unrestricted instruction policy, no-starter workspace, public KB,
independent numerical judge and failed-submission feedback. Correct scalar code
now supplies a real positive reward instead of being rejected for its instruction
choice. Retain the richer neutral profile as the established API baseline and the
minimal neutral profile as a measured optional alternative. A larger interleaved
confirmation should compare both success rate and total output per success,
not only the mean of successful episodes.

Prioritize the available Qwen3.8-27B checkpoint for the next local experiments.
Its observed successes establish that this local model can use the KB, PTX and
checkers to solve the unrestricted task without a starter. They do not establish
superiority over older checkpoints under matched conditions: those older model
rollouts predominantly used the strict native-MMA task. The new 96-character
minimal profile has not been tested on Qwen in this matrix. Sampling temperature
0.6 also differs from the checkpoint's stored default of 1.0; this study does
not establish optimal sampling or backend settings.

Improve diagnostic specificity where the compiler emits “no CUDA source”: the
observed failed functions lack GPU launch/thread bindings. Explain that generic
authoring requirement in feedback rather than imposing a particular PTX
instruction or supplying a task-specific answer. Keep numerical probes that
separate address/layout mistakes from synchronization errors. Do not treat more
drafts or a clean race check as numerical progress on their own.

For performance learning, add larger shapes and a stronger reference timing
baseline as a separate experiment. The small 128³ task and stop-at-first-correct
objective do not test whether an agent discovers tensor cores when they help.
The current positive rewards establish a correctness signal, not successful RL
training or an optimized GEMM implementation.

## Reproduction, exclusions and measurement

See study-plan.json, run_api_matrix.py, run_short_control.py, run_local.py,
analyze.py, analyze_local.py, audit_conditions.py and diagnose_gpu.py.
The immutable image is sha256:80eed7758bea42f97245aa18faa21edd53235071766e00378b075fb0b3d1cda9.
The installed Harness SDK/runtime is 0.2.1rc2. Model API id deepseek-flash is
reported by the provider as DeepSeek-V4.1-Flash. All API arms request low effort,
48 task calls, 32,768 output tokens per response, and a 100,000 generated-token
ceiling per episode. Local output chunks are 8,192 tokens with exact-prefix
continuation; a chunk boundary is not the episode context limit.

Token milestones join tool names and exact arguments to complete provider
responses, including the whole response that issues a successful evaluation.
Streaming timestamps alone can undercount that response. Terminal results are
not scored until evaluation completes. Actual tool delivery is audited from
provider requests, not assumed from CLI startup.

The first Codex attempt lacked the TIRx namespace in its first three requests;
it appeared in the fourth. That attempt was interrupted and retained as a setup
exclusion before the replacement trial. Setting mcp_servers.tirx.required=true
and a successful tool-invocation smoke test fixes the initial delivery race.
Two short-instruction follow-up attempts were interrupted by a temporary DNS
resolution failure. Their complete partial traces and known usage are retained;
replacements have distinct names. A local idle preflight also stopped before a
new Qwen episode began because GPU utilization had not settled after teardown.
No completed model failure was discarded or resampled.

The last two local episodes run concurrently on newly idle B200s while seed 71
continues, with one inference replica per GPU. Their model, sampling and judge
settings are unchanged; wall times may include shared CPU/IO contention. The
study-plan amendment records GPU UUIDs and preserves the original outcomes.

Five episodes per API arm and three seeds per local profile are pilot samples.
The task, prompt, tool availability, inference backend and model jointly determine
these outcomes. Neither a model's intrinsic ceiling nor a universal harness
ranking follows from this experiment. No RL training was run.

The provider balance decreased from $32.31 to $31.72: $0.59 for this study's API
work including setup and infrastructure attempts. The proxy's conservative
uncached-input upper estimate is $9.93, including two unknown-cost DNS
reservations; it is not an invoice. All API work is finished and the dedicated
proxy has been stopped. See [spending.json](spending.json).

## Archive and final audit

All 31 scored episodes are complete. The actual-input audit verifies the shared
API task/tools/settings and native local model loading. Decoding the actual first
local token prefixes verifies the full instruction profile, task and three tools;
the checkpoint's native Jinja template trims outer user-message whitespace.
Token IDs, sampled log probabilities and masks pass alignment checks for all six
local episodes. All reported successes have matching source hashes, distinct GPU
request IDs and nine cases in both the initial and fresh evaluations.

The [complete archive](trajectories.tar.gz), [member manifest](trajectory-manifest.json)
and [checksums](SHA256SUMS) preserve raw successful, failed and infrastructure
trajectories, diagnostics and source provenance. Every archived member is read
back and SHA256-verified, and the files are scanned for the API credential before
archiving. Model weights and reinstallable runtime binaries are not included;
their versions, model configuration, tokenizer assets and available download
metadata are retained. All study inference jobs, bridge containers and the API
proxy have completed or been stopped.
