# B200 open-book GEMM rollouts

Current tasks compute **C=A @ B.T** with contiguous A[M,K], B[N,K], C[M,N],
BF16 inputs/output and FP32 accumulation:

- `gemm_bf16_b200_open_nt_1024_v4`: open implementation at 1024 cubed.
- `gemm_bf16_b200_open_nt_128_v4`: open implementation at 128 cubed.

Version 4 removes the instruction mandate from the task prompt and evaluator.
Scalar and tensor-core implementations are both eligible when they pass the
same checks. Generated tensor-core instructions remain diagnostic metadata;
latency determines the existing bounded performance reward after correctness.
The GPU report separates `compiled`, `numerically_correct` (null before numerical
evaluation), and overall `correct`/`eligible`. Source/CPU gates remain unchanged.
The sealed v2/v3 results and rewards have not been relabeled as v4 outcomes.
The [v4 judge regression results](../../artifacts/tirx-b200/open-policy-validation-20261026/results.json)
verify the unchanged archived scalar kernel twice, reject a deliberately wrong
indexing variant, and accept the tensor-core reference. The scalar now receives
+0.5 under the existing reward formula. These are evaluator checks, not fresh
model rollouts. Forty-nine existing CPU unit tests also pass.

The workspace begins without a kernel. Public reference imports, unchanged
source copies and custom native factories are accepted; a particular source
edit or speedup is not required. Native factories may include tensor-map host
setup and return a PrimFunc/Kernel. The independent judge owns buffer allocation,
compilation and invocation. Arbitrary Python launch callbacks and multiple-kernel
bundles remain outside the submission ABI. See [the authoring interface](docs/EXPLORATION.md).

The public GEMM in the executable package is pinned to the same source as the
knowledge-base checkout. CPU Torch is installed. Runnable tools include
Synccheck, Racecheck, PTX dump and a NumSim numerical probe. Independent evaluation
requires clean CPU checks, nine GPU numerical cases, input preservation and a
fresh final recheck. No particular GPU instruction or memory technology is required.

The local-model controller resumes an incomplete generation when its per-call output cap is
reached. It preserves original IDs/log probabilities and inserts no observation
inside a partial tool call. Generated tokens, tool tokens, active context and
milestone costs are recorded separately. Context compaction is **not** enabled:
the active-context limit is still a hard episode limit. A 131,071-token prefill
plus one decoded token was verified with the local gpt-oss-120b backend; this is a capacity
check, not a claim about long-context reasoning quality.

Current rollout evidence: [DeepSeek Harness and Qwen3.8-27B](../../artifacts/tirx-b200/harness-qwen38-20261026/README.md).
The unrestricted v4 API pilot compares the direct controller, Codex and DeepSeek
Harness with shared task tools. Its minimal neutral profile reaches 4/5 at 12,120
mean generated tokens among successes, close to Codex at 4/5 and 12,012. The longer
neutral profile reaches 5/5 at 19,922. See the report for costs including failures,
local-model outcomes and complete trajectory evidence.

Historical rollout evidence (strict v3 task): [instruction/effort comparison and local-model transfer](../../artifacts/tirx-b200/instruction-transfer-20261026/README.md).
The measured DeepSeek direct baseline uses the [provider-neutral profile](profiles/README.md),
text tool results, low reasoning effort and terminal grading: 5/5 at 25,429
mean generated tokens, 17% below the retained/high direct control and 4.5% above
matched low-effort Codex including terminal-only verification. Five samples per
condition do not establish an exact population gap. See the report for the
separate within-interaction endpoint, failures and local-model results.
Previous evidence: [controlled DeepSeek comparison and terminal-evaluation fix](../../artifacts/tirx-b200/deepseek-controller-ablation-20261026/README.md).
Initial API evidence: [DeepSeek/Codex discovery study](../../artifacts/tirx-b200/deepseek-rollouts-20261025/README.md).
Earlier evidence: [reference-reuse rollout round](../../artifacts/tirx-b200/reuse-rollouts-20261024/README.md).
The old seven no-starter trials used A@B and are historical, not results for v3.
The guide now clarifies tile coverage and historical benchmark module names.
Those wording corrections were made after freezing the comparison image; its
exact guide and code are in the report's `validation/tested-source.tar.gz`.

## DeepSeek Harness integration

`run_dsh_study.py` runs the installed DeepSeek Harness headless CLI against the
same isolated `run_command`, `evaluate`, and `submit` MCP tools used by the other
API baselines. Install the pinned runtime in its isolated environment:

```sh
python3 -m venv /tmp/ruihangl-b200/deepseek-harness-20261026/venv
/tmp/ruihangl-b200/deepseek-harness-20261026/venv/bin/pip install \
  deepseek-harness-sdk==0.2.1rc2 deepseek-harness-runtime-bin==0.2.1rc2
DSH_HOME=/tmp/ruihangl-b200/deepseek-harness-20261026/inspect-home \
  /tmp/ruihangl-b200/deepseek-harness-20261026/venv/bin/dsh \
  --profile headless --dump-default-config \
  > /tmp/ruihangl-b200/deepseek-harness-20261026/headless-default.json
```

The default-config file contains YAML despite its historical `.json` suffix.
With a recording proxy on port 8913 and a fresh output directory, run:

```sh
python3 setup/tirx-b200/run_dsh_study.py --output /tmp/tirx-dsh-repeat \
  --proxy http://127.0.0.1:8913
```

The launcher saves its exact composed configuration. It keeps Harness prompt
assembly, result pruning and context management, while disabling unrelated host
tools, subagents, external instruction discovery and telemetry upload. The
provider credential stays in the recording proxy. Each MCP probe/serving process
gets a separate bridge directory; only the serving connection is scored.
This is a matched-tool headless baseline, not unrestricted stock Harness.

The Codex launcher now marks the TIRx MCP server `required=true`, so generation
waits for the tools to initialize. A recorded smoke test should confirm actual
tool invocation before scored runs. Merely starting a CLI does not establish
that the model received the tools. The proxy also supports
`--max-generated-per-run` to cap cumulative provider output, including reasoning,
alongside its independent dollar ceiling.

## Current discovery baseline

The current open task uses `tirx-rollout:b200-open-v4-20261026`, now the default
image in `explore_b200.py`. Its guide describes the task, searchable public KB,
submission interface and tools without naming a GEMM implementation, showing a
1024 invocation, or prescribing a tile adaptation. Public references remain
available; the agent chooses how to find and use them. `--draft-by-turn` is off
by default and should be used only as a separately labeled ablation.

Build this layer from the pinned comparison image already on this machine:

```sh
export DOCKER_HOST=unix:///tmp/ruihangl-b200/docker-run/docker.sock
docker build -f setup/tirx-b200/Dockerfile.open \
  -t tirx-rollout:b200-open-v4-20261026 .
```

Use `--condition adaptation --editing-tools --stop-on-correct` for the 128³
experiment. For GPT-OSS, also use `--reasoning-effort high --constrain-arguments`.
Retain an explicit turn/context/time budget. Omit `--draft-by-turn`.
`--condition explicit-reuse` remains a named-reference diagnostic control and
must not be reported as unguided discovery.

A failed `submit` now returns the evaluator failure and repair guidance while
budget remains. Successful submissions still freshly recheck the best immutable
eligible source; turn/context exhaustion and rewards are unchanged. The initial
guide/controller update ran no model trials; see its
[assessment and validation](../../artifacts/tirx-b200/discovery-assessment-20261025/README.md).
The earlier trial archives, frozen images and recorded prompts remain intact.

## DeepSeek API and Codex discovery comparison

The completed study uses the neutral 128³ prompt, the same isolated MCP tool
bridge and judge, and three independent attempts each for Codex/gpt-6-astra,
DeepSeek through Codex, and DeepSeek through a direct Responses controller.
Results were 3/3, 3/3 and 2/3 correct with fresh rechecks, respectively.
See the [report, token milestones and complete backup](../../artifacts/tirx-b200/deepseek-rollouts-20261025/README.md).

`deepseek_proxy.py` reads `DPSK_API_KEY` from the environment or its literal
assignment in the user's `.zshrc`. It keeps authentication outside the agents,
records request/response bodies without headers, and reserves worst-case cost
before every upstream request. Interrupted requests keep their reservation.
It does not edit `.zshrc` or global Codex configuration. Run the proxy in one
terminal and the chosen experiment in another, using fresh output directories:

```sh
python3 setup/tirx-b200/deepseek_proxy.py \
  --output /tmp/ruihangl-b200/new-api-study/api --cap-usd 10

python3 setup/tirx-b200/run_api_study.py \
  --output /tmp/ruihangl-b200/new-api-study/deepseek-direct-r1 \
  --controller direct --model deepseek-flash

# Alternative transports/models, with distinct output directories:
python3 setup/tirx-b200/run_api_study.py \
  --output /tmp/ruihangl-b200/new-api-study/deepseek-codex-r1 \
  --controller codex --model deepseek-flash
python3 setup/tirx-b200/run_api_study.py \
  --output /tmp/ruihangl-b200/new-api-study/codex-neutral-r1 \
  --controller codex --model gpt-6-astra
```

These are machine-specific launchers using the existing inference Python,
private Docker daemon and judge on port 8901. They use 48 **task-tool calls**,
a 131072-token context setting, and a 32768-token DeepSeek per-response cap.
DeepSeek reasoning is `high`; temperature is the provider default. No forced
draft deadline, selected GEMM filename, supplied candidate or exporter is used.
Multiple returned function calls execute serially and each consumes a tool call.
Failed submissions return feedback. Stop at first correct plus fresh recheck.

The direct controller retains every native reasoning/tool item and call ID. It
stops on incomplete responses without executing truncated calls, and checks the
context budget against reported input/output usage. Codex additionally has its
own instructions, tool presentation and compaction threshold; none of these
trials compacted. This API evaluation adapter does not replace the tokenwise
Slime controller and does not manufacture sampled token IDs or policy logps.
These traces are not directly usable as on-policy training records.

The direct API controller also supports two independent comparison switches:

```sh
python3 setup/tirx-b200/run_api_study.py \
  --output /tmp/ruihangl-b200/new-api-study/deepseek-direct-profile-text-r1 \
  --controller direct --model deepseek-flash \
  --instructions-json /path/to/one-role-content-message.json \
  --tool-result-format text --evaluate-final-candidate
```

`--instructions-json` replaces only the initial general instruction message. It
accepts a `system`, `developer`, or `user` role with a text string or native
`input_text` blocks, preserving the recorded role and content. The task remains
unchanged. Without this option, the original minimal system message is used.
`--tool-result-format text` exposes MCP text directly as Responses content blocks,
preserving all text and top-level error metadata. The `nested` default retains the
old representation for controlled comparisons. Neither switch changes reasoning
history, tool-call IDs, tools, generation settings or evaluation criteria.

The [controller ablation](../../artifacts/tirx-b200/deepseek-controller-ablation-20261026/)
tests these factors independently, alongside a contemporary Codex control.
`run_controller_ablation.py` launches balanced batches with one attempt per
condition; `analyze_controller_ablation.py` checks the recorded requests and
reports first-correct token usage, pass-by-20K and tokens per verified success.
Completed episodes are preserved when resuming; unfinished episodes require
inspection rather than silently being replaced.

For the next comparison, enable terminal evaluation consistently across all
conditions with `run_controller_ablation.py --root /path/to/new-study --repeats 5
--evaluate-final-candidate` (using the same root setup as the archived study).
The launcher rejects resuming completed episodes with a different terminal
evaluation setting. Its default remains off for historical reproduction.

Report both within-budget verified successes and final-artifact correctness.
For example, 3/5 means three successful independent rollout episodes out of five;
each episode can contain multiple kernel drafts and evaluation calls. A terminal
recovery does not change the original within-budget count or create a new
within-budget first-correct token milestone. Average tokens to success only over
the explicitly identified success set, and report the denominator alongside it.

For new API runs, `--evaluate-final-candidate` performs an independent terminal
judgment of the frozen last artifact after the agent stops. It writes
`terminal-evaluation/result.json` and a separate `terminal_candidate_verified`
launcher field. It does not change the original bridge success/first-correct
milestones or give the model more calls. Successful in-budget candidates already
have a fresh recheck and are not judged again. The option is off in the controlled
ablation; its failed final candidates are audited separately under
`post-budget-audit/`. This separates self-validation within budget from producing
a correct final artifact, which matters for terminal RL rewards.

Analyze and audit a completed study with:

```sh
python3 setup/tirx-b200/analyze_api_study.py --root /tmp/ruihangl-b200/new-api-study
python3 setup/tirx-b200/audit_api_study.py --root /tmp/ruihangl-b200/new-api-study
```

Before reuse, verify the provider's model alias/prices and the pinned image.
The conservative USD cap uses the verified Flash peak rates from this study.

## Historical reference-reuse comparison

The commands below describe the earlier workflow; reproduce an old trial with
its archived implementation and explicit image digest, not today's defaults.

```sh
export DOCKER_HOST=unix:///tmp/ruihangl-b200/docker-run/docker.sock
export B200_PYTHON=/tmp/ruihangl-b200/exploration/inference/bin/python
export HF_HUB_CACHE=/tmp/ruihangl-b200/exploration/hf-cache
export INFERENCE_GPU_UUID=GPU-... # select an idle device; launcher checks it

/tmp/ruihangl-b200/harness-env/bin/python setup/tirx-b200/prepare_exploration.py \
  --context /tmp/ruihangl-b200/exploration/context \
  --kernels ~/Workspace/TIRx-kernels \
  --ptx /tmp/ruihangl-b200/exploration/context/wiki/references/manuals/ptx_isa.rst

setup/tirx-b200/run-exploration.sh \
  --output /tmp/ruihangl-b200/exploration/runs/new-open-book \
  --model /raid/catalyst/models/models--openai--gpt-oss-120b/snapshots/b5c939de8f754692c1647ca79fbf85e8c1e70f8a \
  --condition open-book --seed 50 --reasoning-effort high \
  --max-turns 48 --max-context 131072 --max-new-tokens 8192 --timeout 5400
```

Use `--condition explicit-reuse` for the named-reference control, or `adaptation`
for 128 cubed. `open-book` is the default. Add `--verify-context` to exercise the
requested window before the episode. The inference backend is Transformers,
not SGLang; this diagnostic round does not perform RL training. Keep rewards
fixed while measuring capability and harness use.

## Historical v2 setup and earlier model experiments

The sections below document earlier configurations. Use archived implementation
snapshots to reproduce historical A@B results; current code uses A@B.T.

### Earlier open-book generation experiment (2026-10-24)

Use `examples.tirx_agent.explore_b200` for the current GEMM experiment. Its default
condition supplies only the task and mathematical reference, with an empty
kernel workspace. Public examples remain searchable in the knowledge base;
this is open-book generation without a designated starter, not a ban on
learning from existing code. `--condition example` is a separately labeled
control with a working example, without prescribing a particular edit.

The current prompt explicitly encourages copying compatible public kernels and
adapting the closest reference; it does not require original code. The episode
image includes pinned CPU-only Torch for imports and numerical prototypes
(`requirements-development.lock`). Image construction checks that the installed
BF16 GEMM factory traces at a supported shape, and each episode records a Torch
and reference-import preflight. This development dependency is separate from
the model inference runtime and the kcoral GPU runtime.

The reference-reuse notes identify the matching transposed-B layout and the
public GEMM's larger clustered tiles before the model reads its full source. Submitted native
kernels may reuse undecorated DSL helpers and trace-time list comprehensions.
That earlier v2 raw-buffer ABI required one native `gemm(A,B,C)`. The current
v3 interface described above additionally accepts native factories and host tensor-map setup.
See the [investigation and validation](../../artifacts/tirx-b200/reference-reuse/README.md).

The new image materializes the PTX ISA and a pinned public kernel checkout,
removes the old task-specific solution from the visible filesystem, and
provides executable Synccheck, Racecheck and CUDA/PTX dump commands. The model's
tool calls are recorded independently of the evaluator's checks. Evaluation
requires clean CPU checker verdicts before isolated kcoral execution, nine
numerical cases, emitted tcgen05 MMA, and a fresh recheck. The evaluator no
longer requires the starter's loop, variable names or launch geometry; it
accepts raw TIRx buffers and TIRx-lite flat-pointer arguments.

Build the base images, then the exploration image:

```sh
export DOCKER_HOST=unix:///tmp/ruihangl-b200/docker-run/docker.sock
setup/tirx-b200/build.sh
docker build -f setup/tirx-b200/Dockerfile.checks -t tirx-rollout:b200-checks .
docker build -f setup/tirx-b200/Dockerfile.check-runner -t tirx-rollout:b200-check-runner .
/tmp/ruihangl-b200/harness-env/bin/python setup/tirx-b200/prepare_exploration.py \
  --context /tmp/ruihangl-b200/exploration/context \
  --kernels ~/Workspace/TIRx-kernels
```

The fetch step records the PTX document hash in `context/manifest.json`.
Pass `--ptx /path/to/archived/ptx_isa.rst` to reproduce an existing corpus;
otherwise it fetches the current NVIDIA manual. Kernel revision defaults to
`b7c4a6c38db20d430a96c7d18feda356d516d147`. Agent runtime has no network access.

The machine has a complete local `/raid/catalyst/models/Qwen3.8-27B` checkpoint
(cached revision `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`, architecture
`Qwen3_5ForConditionalGeneration`). The exploration environment uses Torch
2.10.0+cu130, Transformers 5.3.0 and FLA 0.6.0; package pins are in
`requirements-exploration.lock`. The current environment at
`/tmp/ruihangl-b200/exploration/inference` inherits packages from the existing
`~/Workspace/pith-train/.venv`; it can instead be rebuilt as an independent
Python 3.12 environment using the lock and the PyTorch cu130 wheel index.

```sh
export B200_PYTHON=/tmp/ruihangl-b200/exploration/inference/bin/python
export INFERENCE_GPU_UUID=GPU-...  # inspect current activity; launcher checks idle
setup/tirx-b200/run-exploration.sh \
  --output /tmp/ruihangl-b200/exploration/runs/no-starter-new \
  --model /raid/catalyst/models/Qwen3.8-27B --seed 43 \
  --max-turns 40 --max-context 49152 --max-new-tokens 8192 --timeout 3600

# A separate example-assisted control with the same budget/model:
setup/tirx-b200/run-exploration.sh \
  --output /tmp/ruihangl-b200/exploration/runs/example-new \
  --model /raid/catalyst/models/Qwen3.8-27B --seed 43 --condition example \
  --max-turns 40 --max-context 49152 --max-new-tokens 8192 --timeout 3600

# Audit completed successes or failures, including original token/logprob alignment:
"$B200_PYTHON" setup/tirx-b200/audit_exploration.py /path/to/episode
```

Outputs and inference compilation caches belong on the spacious `/tmp`
filesystem. The launcher redirects Triton, CUDA and TorchInductor caches there.
`/raid` ran out of space during an initial FLA compilation; that failed launch
is an infrastructure failure. `/tmp` is rebuildable storage and may be cleaned
by the machine. Preserve exported evidence archives before cleanup.

## Measured outcome and follow-up commands

Seven completed no-starter trials across local Qwen3.8-27B (three),
gpt-oss-120b (two), and GLM-5.3-Flash (two) produced no eligible kernel.
The refined GLM run authored native TIRx-lite code and emitted tcgen05 PTX,
then failed both CPU checkers on a `cp.async` destination-alignment error.
No GPU evaluation occurred for that candidate.

Three explicit Qwen example-assisted controls succeeded: copying a working
example, repairing synchronization parity, and repairing a distinct data race.
The last control also exposed an intermediate repair that passed CPU checks
but failed GPU correctness on 12,288 elements. Final repaired kernels passed
all nine cases and fresh independent rechecks. Timings were effectively tied.
No-starter remains the default; an example is the demonstrated fallback under
these tested budgets. These adaptive trials do not establish general model
incapability or a statistical success rate. No RL training is claimed.
See [the evidence report](../../artifacts/tirx-b200/EVIDENCE.md) and
[all 18 recorded runs](../../artifacts/tirx-b200/study-summary.json), including
eight excluded setup/pilot failures.

The matched focused no-starter/control settings use seed 44, `--no-thinking`,
`--draft-by-turn 8`, `--max-turns 32`, `--max-context 32768`, and
`--max-new-tokens 8192`. Add `--condition example` for the working control or
`--condition debug-example` for the synchronization diagnostic. The latter
introduces a fault but gives no bug location or repair. It explicitly requests
both checkers on the unmodified example before diagnosis.

The diagnostic's successful command was:

```sh
setup/tirx-b200/run-exploration.sh \
  --output /tmp/ruihangl-b200/exploration/runs/debug-new \
  --model /raid/catalyst/models/Qwen3.8-27B --seed 44 \
  --condition debug-example --no-thinking --no-show-progress --draft-by-turn 8 \
  --max-turns 32 --max-context 32768 --max-new-tokens 8192 --timeout 2400
```

The distinct data-race diagnostic used:

```sh
setup/tirx-b200/run-exploration.sh \
  --output /tmp/ruihangl-b200/exploration/runs/race-new \
  --model /raid/catalyst/models/Qwen3.8-27B --seed 44 \
  --condition race-example --no-thinking --no-show-progress --draft-by-turn 8 \
  --max-turns 32 --max-context 32768 --max-new-tokens 8192 --timeout 2400
```

[Race-repair evidence](../../artifacts/tirx-b200/race-diagnostic-20261024/README.md)
includes both the unsuccessful and successful fixes. Neither diagnostic gives
the model a bug location or repair.

The current controller includes model-visible turn/context counters by default
(`--no-show-progress` disables them). Earlier trials, including the first GLM
attempts, did not include these counters. It also recognizes native final
responses instead of repeatedly treating them as malformed tool calls. Use each
run's archived implementation snapshot, image ID and options to reproduce its
historical behavior; current commands exercise the refined controller.

New checker reports are retained by source hash as well as under a latest-report
filename. Non-clean verdicts return a nonzero command status. Trusted CPU results
are reused only for identical source bytes within an episode; GPU final rechecks
still use a fresh process/request. Per-run image IDs and implementation snapshots
record revisions as these reporting improvements were introduced.

The shared `/raid` filesystem filled during initial packaging, but enough space
later became available to preserve the full study in the checkout.
`artifacts/tirx-b200/exploration-20261024` is now a real directory, including
readable reports and the complete compressed raw trajectories. Runtime environments
and compilation caches still live on `/tmp` and can be rebuilt.

## Additional local checkpoint: gpt-oss-120b

The controller also supports the cached MXFP4 checkpoint at
`/raid/catalyst/models/models--openai--gpt-oss-120b/snapshots/b5c939de8f754692c1647ca79fbf85e8c1e70f8a`.
It loads packed experts directly on the selected GPU and uses FlexAttention,
including attention sinks; this Transformers version does not support SDPA for
gpt-oss. Harmony headers, reasoning, and tool handoffs remain original sampled
tokens. Tool responses use the checkpoint's native template and are masked.
`--reasoning-effort high` controls Harmony reasoning; the Qwen `--thinking`
flag does not control this model.

Install `requirements-gptoss.lock` into the inference environment. Do not install
unconstrained current `kernels`: newer releases tested here were incompatible
with Transformers 5.3.0 or its `huggingface-hub<2` constraint. Fetch the quantized
inference kernels once before the offline launcher:

```sh
export HF_HUB_CACHE=/tmp/ruihangl-b200/exploration/hf-cache
"$B200_PYTHON" - <<'PYTHON'
from transformers.integrations.hub_kernels import get_kernel
get_kernel("kernels-community/gpt-oss-triton-kernels")
PYTHON
```

The measured kernel revision is `9fbc1b48e710ac8abf18ea2650ee690d52dc3859`.
For exact reproduction, preserve that cache's `refs/main` and snapshot together;
fetching the current default later may select a different revision. Model metadata
and quantization-kernel file hashes are recorded in
[the identity manifest](../../artifacts/tirx-b200/gptoss-20261024/identity.json).
With the same `DOCKER_HOST`, `B200_PYTHON` and idle `INFERENCE_GPU_UUID` selection
as above, invoke:

```sh
setup/tirx-b200/run-exploration.sh \
  --output /tmp/ruihangl-b200/exploration/runs/gptoss-new \
  --model /raid/catalyst/models/models--openai--gpt-oss-120b/snapshots/b5c939de8f754692c1647ca79fbf85e8c1e70f8a \
  --seed 45 --draft-by-turn 8 --reasoning-effort high \
  --max-turns 40 --max-context 49152 --max-new-tokens 8192 --timeout 3600
```

## GLM-5.3-Flash runtime

The cached `/raid/catalyst/models/GLM-5.3-Flash` checkpoint is FP8, revision
`eb9eb208eb0d988989d07a6a12d0fdeb5f52574a`, with about 328 GB of weight files.
Use a separate Python 3.12 environment with `requirements-glm53.lock`; do not
upgrade the Qwen/gpt-oss environment in place. The current environment is
`/tmp/ruihangl-b200/exploration/glm-inference`, inheriting the existing Torch
installation. This is a Transformers inference path, not a tensor-parallel server.

The loader preserves the checkpoint's BF16 forget-gate projections across their
Transformers module rename, rejects missing or mismatched weights, and records
`inference/loading_info.json`. Two B200s can hold the packed weights with
`--device-map balanced`. Serial loading and expandable CUDA allocations avoid
transient conversion/fragmentation peaks. `--prefill-chunk-size 1024` bounds the
sparse-attention indexer's temporary memory for long prompts. Without chunking,
the measured two-GPU run ran out of memory at about 17,000 input tokens. The
loader compares chunked and unchunked one-token generation on a 2,065-token
probe; it records both logit differences and probability-distribution divergence.
This is a limited numerical sanity check, not bitwise-equivalence evidence.
The launcher accepts a comma-separated
list of explicitly selected GPU UUIDs and checks each for compute processes and
utilization. It permits at most 16 MiB of idle driver bookkeeping memory.

Prepare the versioned inference-kernel cache online, then verify it offline:

```sh
export B200_PYTHON=/tmp/ruihangl-b200/exploration/glm-inference/bin/python
export HF_HUB_CACHE=/tmp/ruihangl-b200/exploration/glm-hf-cache
"$B200_PYTHON" - <<'PYTHON'
from huggingface_hub import snapshot_download
snapshot_download("kernels-community/finegrained-fp8", repo_type="kernel", revision="v4")
PYTHON
HF_HUB_OFFLINE=1 "$B200_PYTHON" - <<'PYTHON'
from transformers.integrations.finegrained_fp8 import load_finegrained_fp8_kernel
load_finegrained_fp8_kernel()
PYTHON
```

The measured v4 revision is `0e5764aa5c27d0f005117a92645156481540950a`.
Preserve its snapshot and `refs/v4` together for exact offline reproduction.
Fetching a commit alone does not populate the version ref required by this loader.
Select two currently idle B200 UUIDs; do not assume the devices below remain free:

```sh
export INFERENCE_GPU_UUID=GPU-first-idle-device,GPU-second-idle-device
export PYTORCH_ALLOC_CONF=expandable_segments:True
export HF_DEACTIVATE_ASYNC_LOAD=1
setup/tirx-b200/run-exploration.sh \
  --output /tmp/ruihangl-b200/exploration/runs/glm-new \
  --model /raid/catalyst/models/GLM-5.3-Flash --device-map balanced \
  --prefill-chunk-size 1024 --reasoning-effort max --no-show-progress \
  --seed 47 --draft-by-turn 8 --max-turns 48 --max-context 32768 \
  --max-new-tokens 8192 --timeout 7200
```

Use `--reasoning-effort` for GLM. Its cached template always opens a reasoning
section and does not honor the Qwen-specific `--no-thinking` toggle.

The first completed run used native **Max** reasoning even though its old
`run_config.json` recorded `high`: the old option applied only to Harmony.
The command above explicitly reproduces the actual GLM mode and omits the
budget counters that were not present in that run. See the
[GLM evidence and complete raw archive](../../artifacts/tirx-b200/glm53-20261024/EVIDENCE.md).

The completed refinement emitted native PTX but exhausted context after the
alignment-check failure. It used the same environment with:

```sh
setup/tirx-b200/run-exploration.sh \
  --output /tmp/ruihangl-b200/exploration/runs/glm-progress-new \
  --model /raid/catalyst/models/GLM-5.3-Flash --device-map balanced \
  --prefill-chunk-size 1024 --reasoning-effort low --show-progress \
  --seed 48 --draft-by-turn 8 --max-turns 64 --max-context 65536 \
  --max-new-tokens 8192 --timeout 7200
```

GLM emits the observation role delimiter as a sampled stop token. The controller
preserves that token and appends only the tool-response body, avoiding a duplicate
role delimiter. This boundary is checked against the native template and audited
between generations. Native final responses end the episode without registering
a new candidate. The existing independently checked incumbent, if any, still
receives a fresh recheck.

## Machine, validation and archives

The main Git checkout and `agent-dev` project are `~/Workspace/pith-rl`, resolving
to `/raid/user_data/ruihangl/pith-rl`. The existing kcoral service is
`http://127.0.0.1:8901`, evaluating on B200 UUID
`aff76307-71d5-37df-fd90-83fe611b5e73`. Inference uses separately selected idle
GPUs. The service wrapper creates a fresh bubblewrap sandbox for each evaluation.
Do not launch another service or take over a busy accelerator.

The private Docker endpoint above must already be running. If rebuilding the
environment on this machine, `start-docker.sh` supplies that private daemon;
`requirements-harness.lock` pins the CPU harness build dependencies. Corpus
preparation loads the fetcher from the installed pinned `tirx-harness` package.
It has no dependency on the obsolete handoff bundle or 4090 sources.

```sh
python3 -m unittest examples.tirx_agent.test_core examples.tirx_agent.test_b200
/tmp/ruihangl-b200/exploration/inference/bin/python -m unittest \
  examples.tirx_agent.test_b200_numerics
```

The CPU tests cover trajectory bookkeeping, native tool parsing, source contracts,
and the numerical oracle. They supplement the recorded real checker/GPU evidence.
No training run is claimed. [Reward analysis](../../artifacts/tirx-b200/REWARDS.md)
explains why all seven no-starter trials currently score -1 despite different
levels of progress.

[Current evidence](../../artifacts/tirx-b200/EVIDENCE.md) and the
[complete durable backup](../../artifacts/tirx-b200/trajectory-backups/README.md)
are the retained results. Obsolete vector-add/4090 experiments, guided scheduling
rollouts and superseded partial backups have been removed from the working tree.
The sealed full B200 snapshot remains intact, including original failures and
source versions needed to reproduce the recorded study.
