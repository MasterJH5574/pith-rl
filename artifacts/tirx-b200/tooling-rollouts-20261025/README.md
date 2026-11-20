# Tool execution and coding-model comparison

The controlled rollout matrix is complete: **12 episodes across four
configurations, three seeds each**. All tasks are 128³ BF16 **A @ B.T**, initially without a candidate
kernel, using the public TIRx knowledge base and the unchanged independent B200
judge. The controller stops at the first eligible correct candidate and performs
a fresh recheck. Reward calculation is unchanged.

`--draft-by-turn 12` is a prompt instruction to write a runnable draft by the
twelfth interaction and then iterate using compiler/checker feedback. It does
not enforce a deadline, terminate generation, supply code or change reward.

| Arm | Seeds | Changes relative to control |
|---|---|---|
| GPT-OSS-120B control | 50, 51, 52 | Original frozen image and unconstrained native tool calls |
| GPT-OSS-120B improved | 50, 51, 52 | Exact-context patch editor, corrected guide, first-draft guidance, grammar-constrained argument bodies |
| Qwen3-Coder-30B-A3B-Instruct | 50, 51, 52 | Improved editor/guide/guidance; model's native XML tool format |
| Qwen3-Coder-Next | 50, 51, 52 | Improved editor/guide/guidance; model's native XML tool format |

Each episode has 48 model turns, 131,072 active-context tokens, an 8,192-token
generation chunk limit with exact-prefix continuation, and a 5,400-second
episode timeout. Sampling is temperature 0.6, top-p 0.95, top-k 20. GPT-OSS uses
high reasoning; the Coder models use their non-thinking templates. This compares
complete configurations, not an isolated coding-finetuning effect. The improved
GPT-OSS arm bundles several interventions; individual causal contributions
require later ablations. The first-correct stop instruction is shared by all
arms and differs from the earlier optimization-permitting GPT-OSS trials.

[Matrix configuration](matrix-plan.json) records pinned model revisions, images
and the selected inference GPU. Model weights are downloaded to root-disk
storage because `/raid` had only about 8 GB free at launch. At launch the previous inference
GPU was occupied by another job; the GPT-OSS worker used the separately checked idle GPU
`GPU-feda1f0f-e1ab-30f7-dd6d-65c8ebe11acc`. The evaluator remains on its original
dedicated GPU and service instance.

The first three GPT-OSS episodes ran serially. The
[launcher](../../../setup/tirx-b200/run_tooling_matrix.py) now runs one serial
worker per model on checked idle B200s: GPT-OSS remains on the original GPU,
Coder-30B uses `GPU-ef5a8300-fa8a-64f7-b6a5-ca2d0dbb6128`, and Coder-Next uses
`GPU-25d36d99-2b4e-4094-9962-872bc92151de`. Spare devices changed availability
during preflights; the idle-device guard prevented starting over other jobs.
A tested process lock serializes the independent numerical judge. The launcher
records every result and does not overwrite an existing episode. A model-loading
or service failure must not be counted as a kernel-generation failure.

Coder-30B passed chunked-prefill equivalence and a real 131,072-token context
probe. Coder-Next exposed an installed-backend limitation: multi-token chunked
prefill resets its recurrent state. That mode is rejected explicitly. Ordinary
131K prefill exceeded one GPU's memory in the MoE intermediate tensors. A
token-independent expert batching option (8,192 tokens per expert batch) passed
a full-model comparison at 16,401 tokens with identical logits, the full 131K
context probe, and a short decoding check. Attention and recurrent layers still
process the entire prefix. This permits one-GPU inference without reducing the
context budget. [Backend evidence](backend-validation/notes.json) records the
failures and checks; all preflights remain separate from model outcomes.

## Implemented and checked

- [Patch editor](../../../setup/tirx-b200/apply_patch.py): Add/Update/Delete
  sections with unique exact context. Ambiguous and missing matches are rejected
  before file writes. All patch paths stay within the disposable workspace.
- [Argument grammar](../../../examples/tirx_agent/tool_grammar.py): constrains
  recognized Harmony tool-call argument bodies, leaving reasoning unrestricted.
  It retains matcher state across generation-length continuations and resets
  between model turns. It does not silently rewrite generated text.
- [Inference integration](../../../examples/tirx_agent/inference.py): records
  original sampled IDs and log probabilities after grammar masking and sampling
  warpers. Grammar structure, identity and package version are recorded. These
  trajectories require matching grammar replay in a future trainer; ordinary
  unconstrained policy log probabilities are not interchangeable.
- [Controller](../../../examples/tirx_agent/core.py): optional first-correct
  stopping retains the immutable candidate and performs the existing fresh
  recheck, including conservative failure handling.
- [Manual tooling preflight](../../../setup/tirx-b200/validate_tooling.py): tests
  patch ambiguity, validation before edits, workspace boundaries, multiline
  commands in native model templates, valid reasoning, blocked malformed JSON,
  token-mask probability normalization and continuation-state preservation.
  These cached-tokenizer/runtime-dependent checks are intentionally manually
  invoked rather than registered in repository CI.

[Tooling checks](tooling-validation.log) pass. [39 CPU tests](unit-tests-final.log)
pass. [Container checks](image-validation.json) verify the editor runs and the
CPU gate, source contract, harness checker and public reference remain identical
to the old image. A known correct kernel passed a
[fresh independent GPU preflight](gpu-preflight-result.json); this validates
infrastructure and is not a sampled outcome in the matrix.

The [historical grammar replay](historical-grammar-audit.json) accepts all 44
previous valid calls and rejects all four malformed calls in the earlier
GPT-OSS adaptation run. This establishes that the constraint targets the
observed formatting problem without rejecting those valid calls. It does not
predict which alternate tokens would be sampled or whether resulting kernels
would pass.

Implementation copies and [source hashes](source-sha256.json) preserve the
initial experiment code. Every episode also captures its own implementation,
configuration, full sampled token trajectory, observations and candidate files.
Runtime: `/tmp/ruihangl-b200/tooling-round-20261025`.

## Reproduce an episode on this machine

Use a new output directory and a currently idle GPU. The wrapper rejects an
occupied GPU. The private Docker endpoint, frozen image and independent kcoral
service must be available. Exact model revisions and image digests are in the
[matrix configuration](matrix-plan.json); use the improved image digest below
for improved arms and the original digest for controls.

```sh
export DOCKER_HOST=unix:///tmp/ruihangl-b200/docker-run/docker.sock
export B200_PYTHON=/tmp/ruihangl-b200/exploration/inference/bin/python
export HF_HUB_CACHE=/tmp/ruihangl-b200/exploration/hf-cache
export INFERENCE_GPU_UUID='<currently idle B200 UUID>'
export PITH_TIRX_JUDGE_LOCK=/tmp/ruihangl-b200/tooling-round-20261025/judge.lock

setup/tirx-b200/run-exploration.sh \
  --output /tmp/ruihangl-b200/new-coder30-trial \
  --model /tmp/ruihangl-b200/tooling-round-20261025/model-cache/models--Qwen--Qwen3-Coder-30B-A3B-Instruct/snapshots/b2cff646eb4bb1d68355c01b18ae02e7cf42d120 \
  --image '<improved image digest from matrix-plan.json>' \
  --condition adaptation --seed 50 \
  --max-turns 48 --max-context 131072 --max-new-tokens 8192 --timeout 5400 \
  --stop-on-correct --draft-by-turn 12 --editing-tools \
  --no-thinking --prefill-chunk-size 1024
```

For Coder-Next, select its pinned model path and replace
`--prefill-chunk-size 1024` with `--expert-chunk-size 8192`. For improved GPT-OSS,
select its pinned model path and replace the final line with
`--reasoning-effort high --constrain-arguments`. Its control uses the original
image and omits `--draft-by-turn`, `--editing-tools` and
`--constrain-arguments`. Other limits and the first-correct stop instruction
remain shared. Every actual invocation is also preserved as a structured
command record in the provenance archive.

The serial/model-worker launcher is the resumable controller for this particular
matrix, including adoption of already-running episodes; the command above is
the standalone route for a fresh trial. Do not overwrite a recorded episode.

## Measured outcomes

| Configuration | Candidate at `kernel.py` | Native compilation confirmed | GPU correct | Malformed calls | Generated tokens per episode |
|---|---:|---:|---:|---:|---|
| GPT-OSS-120B control | 2/3 | 0/3 | 0/3 | 2 | 15,460, 19,388, 20,798 |
| GPT-OSS-120B improved | 3/3 | 0/3 | 0/3 | 0 | 15,036, 17,246, 23,172 |
| Qwen3-Coder-30B-A3B-Instruct | 3/3 | 0/3 | 0/3 | 0 | 21,302, 20,238, 25,022 |
| Qwen3-Coder-Next | 2/3 | 0/3 | 0/3 | 0 | 10,406, 7,228, 46,346 |

Token counts are in seed order 50, 51, 52 and count sampled output, including
reasoning and tool arguments. The source milestone is a snapshot of the required `/workspace/kernel.py`,
not proof of valid Python or a compiled kernel; other scratch files may exist
before that milestone. Native compilation requires compiler evidence;
simply importing a factory is insufficient. Preflight and engineering-replay
successes are excluded from this table.

| Run | First source: turn / generated tokens | First compile / correct | Stop | Active context | Readable trace |
|---|---|---|---|---:|---|
| [coder-next-tools-50](runs/coder-next-tools-50/milestones.json) | 35 / 9,159 | Not reached / Not reached | turn_limit | 37,145 | [Actual model input](runs/coder-next-tools-50/model-visible-trace.txt) |
| [coder-next-tools-51](runs/coder-next-tools-51/milestones.json) | Not reached | Not reached / Not reached | turn_limit | 39,010 | [Actual model input](runs/coder-next-tools-51/model-visible-trace.txt) |
| [coder-next-tools-52](runs/coder-next-tools-52/milestones.json) | 16 / 7,364 | Not reached / Not reached | turn_limit | 76,338 | [Actual model input](runs/coder-next-tools-52/model-visible-trace.txt) |
| [coder30-tools-50](runs/coder30-tools-50/milestones.json) | 8 / 8,411 | Not reached / Not reached | submitted | 42,256 | [Actual model input](runs/coder30-tools-50/model-visible-trace.txt) |
| [coder30-tools-51](runs/coder30-tools-51/milestones.json) | 10 / 1,899 | Not reached / Not reached | turn_limit | 41,610 | [Actual model input](runs/coder30-tools-51/model-visible-trace.txt) |
| [coder30-tools-52](runs/coder30-tools-52/milestones.json) | 8 / 9,622 | Not reached / Not reached | submitted | 48,994 | [Actual model input](runs/coder30-tools-52/model-visible-trace.txt) |
| [gptoss-control-50](runs/gptoss-control-50/milestones.json) | Not reached | Not reached / Not reached | turn_limit | 83,932 | [Actual model input](runs/gptoss-control-50/model-visible-trace.txt) |
| [gptoss-control-51](runs/gptoss-control-51/milestones.json) | 25 / 10,480 | Not reached / Not reached | turn_limit | 67,152 | [Actual model input](runs/gptoss-control-51/model-visible-trace.txt) |
| [gptoss-control-52](runs/gptoss-control-52/milestones.json) | 37 / 14,455 | Not reached / Not reached | turn_limit | 73,248 | [Actual model input](runs/gptoss-control-52/model-visible-trace.txt) |
| [gptoss-tools-50](runs/gptoss-tools-50/milestones.json) | 32 / 10,937 | Not reached / Not reached | turn_limit | 77,619 | [Actual model input](runs/gptoss-tools-50/model-visible-trace.txt) |
| [gptoss-tools-51](runs/gptoss-tools-51/milestones.json) | 40 / 15,890 | Not reached / Not reached | turn_limit | 65,994 | [Actual model input](runs/gptoss-tools-51/model-visible-trace.txt) |
| [gptoss-tools-52](runs/gptoss-tools-52/milestones.json) | 40 / 19,734 | Not reached / Not reached | turn_limit | 70,822 | [Actual model input](runs/gptoss-tools-52/model-visible-trace.txt) |


The [detailed evidence](evidence.md) explains what failed, including a successful
**engineering replay** of a model-proposed adaptation. The model's shape edits
work when applied to an intact public reference, but the sampled draft omitted
a definition that had fallen between truncated reads. That replay is not a
sampled success and does not change any rollout reward.

No malformed calls occurred in the improved GPT-OSS trials, while control
seed 52 produced two invalid calls costing 3,213 generated tokens.
Its [read-only grammar replay](current-control-grammar-audit.json) accepts all
46 valid calls and rejects both invalid ones. This demonstrates coverage of the
observed formatting defect, not a demonstrated improvement in kernel success.

Two improved GPT-OSS runs used the shell patch helper: seed 51 added its
first source with it, while seed 52 recovered from a context mismatch and made
four successful incremental edits. Supplying an editor and early-draft
instructions did not establish a reliable compile/repair loop. Coder-30B made earlier drafts and used Synccheck; Coder-Next sometimes
spent tens of thousands of tokens rewriting whole files. A Coder label alone
did not solve this task in these three-seed configurations.

The next focused experiment should make the public reference straightforward
to reuse under the accepted factory interface, expose copy/read/patch as
explicit tools with line-aware continuation, and encourage an early actual
compile/check. These are recommendations, not changes made during this matrix.
Keep numerical correctness independently judged. The all-failure reward batch
does not provide outcome-reward variation for RL; no training was started.

## Durable evidence and restoration

Each run directory contains a `trajectory.tar.gz` with every raw episode file
and a verified `manifest.json`. This includes original sampled token IDs,
masked sampling log probabilities, observations, candidates, inference settings
and captured source. `trace.txt` shows full recorded command output before the
model token cap; `model-visible-trace.txt` reconstructs the delivered input from
the actual token IDs. They intentionally differ where output was truncated.

The separate `provenance.tar.gz` and `provenance-manifest.json` preserve launcher
commands/logs, backend failures and checks, final implementation, and pinned
tokenizer/configuration assets. Public model weights and Docker image binaries
are not duplicated; pinned revisions, image digests and reproduction recipes
are retained. The diagnostic replay has its own complete verified archive.

Everything is stored under `/raid`, independently of the temporary runtime.
Verify with `sha256sum -c SHA256SUMS` from this directory. Restore an episode
by extracting its archive into a new empty directory; never overwrite a sealed
episode. The older durable archives and their manifests remain unchanged.
