# TIRx terminal-agent prototype

A separate real BF16 tensor-core GEMM path is documented in
[the GEMM setup](../../setup/tirx-4090/GEMM_README.md). It uses Qwen3 native tools,
a model-authored schedule edit and an independently checked BF16 evaluator.

A real RTX 4090 inference-only path is now available. See
[the machine-local setup and commands](../../setup/tirx-4090/README.md) and
[the recorded validation](../../artifacts/tirx-4090/SESSION_HANDOFF.md).
The historical prototype details below describe the SGLang hook; the standalone
path uses a pinned Transformers backend and isolated local evaluator.

Reviewable prototype, **not a cluster-ready training recipe**. It leaves the
PithTrain backend unchanged and uses this repository's
`--custom-generate-function-path` hook.

## Flow

Task → SGLang generation → JSON action → sandbox command → observation →
SGLang generation → evaluate candidate → continue or submit → independently
recheck best verified snapshot → reward-bearing Sample.

- `generate.py`: Slime integration and SGLang requests.
- `core.py`: small multi-turn loop, action protocol, illustrative reward.
- `environment.py`: one disposable Docker container per episode.
- `test_core.py`: dependency-free mock checks, runnable on a Mac.

Only `run_command`, `evaluate`, and `submit` are exposed. TIRx/kcoral commands are ordinary
programs inside the environment, not individually registered tools. The model
can create scripts and invoke installed commands. `evaluate` snapshots the fixed
artifact `/workspace/kernel.py` and calls the trusted evaluator. `submit` checks
that artifact and ends the search; it does not force selection of that version.
Ordinary CLI output does not register a verified candidate.

The lowest-latency correct snapshot wins, assuming the same task and timing
protocol for every evaluation. Selection uses latency, not the clipped reward.
Normal turn/token-budget exhaustion also returns the incumbent if available.
Before assigning reward, the winner is independently rechecked. A failed recheck
gets the incorrect reward, without falling back through other candidates.
The full rollout, including attempts after the winner, remains in the training
sample; only observations are loss-masked. There is no retrospective truncation
at the winning attempt.

The environment persists files, not shell variables, between commands.
No Codex or Claude Code CLI is needed.

## Deliberate simplifications

The action protocol is one JSON object per assistant turn, documented in
`core.INSTRUCTIONS`. This is NOT a production native tool-call implementation.
The initial prompt uses the model's chat template; subsequent observations are
plain marked text appended to the token stream. A base/chat model may need
prompt tuning or SFT to follow this protocol. For production, adapt the existing
`slime.agent.parsing` and trajectory utilities to the chosen model's native
tool template. Do not silently re-tokenize generated text into training targets.

Every generated token comes from SGLang's `output_token_logprobs`. The loop uses
`Sample.append_response_tokens` to attach logprobs and mask generated tokens
with 1, observations with 0. It requests logprobs but does NOT itself implement
importance-sampling correction: configure that on the training side.

No partial/resumed rollouts, subagents, compaction, group rewards, multimodal
inputs, or MoE routing replay. Routing replay is explicitly rejected (the
existing PithTrain parity launcher enables it, so do not copy it unchanged).
Per-turn max generation tokens and total context/turn limits are enforced.
Oversized initial prompts are rejected rather than emitted as invalid samples.
The episode has a 600-second wall-clock guard (`TIRX_EPISODE_TIMEOUT`); expiration
is treated as an infrastructure exception in this prototype, not a kernel score.
Malformed actions and missing artifacts get observations so the model can retry.
Infrastructure exceptions propagate instead of becoming incorrect-kernel rewards.
Retry/filter handling of those exceptions remains a cluster integration task.

## Sandbox image and task

Supply a Linux image, pre-pulled on rollout workers, with:

- `/bin/sh`, GNU `timeout`, and standard command-line utilities.
- Compatible TIRx Harness/compiler dependencies and CLI.
- TIRx instructions/manuals at a readable fixed location, e.g. `/opt/tirx-docs`.
- Optionally kcoral CLI configured to reach an authorized benchmark endpoint.

The TIRx quick start uses `tirx-harness skills install --dest .agents/skills`.
Run preparation during image construction, not every rollout; that command
also downloads manuals/references. Make these readable by UID 65534 and tell
the model where to read them. Skills are not automatically loaded by this loop.
See https://github.com/mlc-ai/TIRx-harness/blob/main/docs/quick-start.md .

Example dataset row (task shape/dtype/semantics belong explicitly in the prompt):

```json
{"prompt":"Implement FP32 C=A+B for contiguous inputs of shape [1024], returning C. Find the relevant TIRx quick-start instructions under /opt/tirx-docs; search manuals and read only relevant excerpts. Write /workspace/kernel.py with the entry point required by those instructions. Use evaluate to register candidates.","metadata":{"task_id":"add_f32_1024"}}
```

This is a schema illustration, not a verified runnable TIRx workload. The entry
point, operator definition, target GPU and CLI configuration must be supplied
from an actual task contract. A small known-good starter kernel can be baked
into the image for the model to copy into its workspace.

Containers have no host mounts, no GPU devices, a read-only root, a nonroot user,
bounded tmpfs, and CPU/memory/process limits. The default network is `none`.
For remote kcoral, set `TIRX_NETWORK` to a prepared Docker network and enforce
endpoint access/rate limits outside the agent. Docker network selection alone
does not enforce an endpoint allowlist. Never mount the Docker socket or trainer
credentials into a rollout container. Docker here is a development isolation
example, not a claim of hardened protection against hostile code.

Command output retention is capped at 16 KB; commands have a 30-second limit.
Every observation is additionally capped at 2048 tokenizer tokens by default
(`TIRX_MAX_OBSERVATION_TOKENS`), with an explicit truncation notice. The total
context limit still applies. Search-first instructions recommend narrow `rg`
queries and bounded `sed` excerpts, not whole-manual reads. Supply a small
documentation index in the task/image; do not inject the knowledge base into
the initial prompt. This limits what enters context, not which files a shell
command can read: scanning a large file and returning a few matches is useful.
Long benchmark calls may need a larger limit or async CLI submit/poll. Background
processes can survive a command but are destroyed with the episode container.
There is no full disk log archive in this prototype.

## Trusted evaluator: intentionally an integration seam

Set `TIRX_EVALUATOR` to a trusted **async Python callable** with this contract:

```python
async def evaluate(source: str, metadata: dict) -> dict:
    # Resolve the trusted task definition using metadata["task_id"].
    # Submit source + definition to kcoral; await the completed report.
    # Return normalized results; raise on infrastructure failure.
    return {"correct": True, "baseline_ms": 2.0, "latency_ms": 1.0}
```

The return above illustrates the schema; do not use constant results in training.
No real kcoral request adapter is implemented here: its deployed API/version
must be verified on the cluster. Resolve tests/reference inputs outside the
agent workspace. Never execute submitted source on the trainer host, and never
trust agent-generated timing JSON. The evaluator must use independent execution
isolation and authoritative tests/timings.

Reward is deliberately provisional:

- Incorrect or no verified correct candidate within budget: -1.
- Correct: `1 + clip(log2(baseline_ms / latency_ms), -0.5, 1)`.

Thus correct slow kernels score at least 0.5, baseline speed scores 1, and 2×
speedup scores 2. This bounded reward is just for wiring; select a real reward
recipe after examining task baseline distributions. Evaluation runs before
container cleanup. Candidate reports and hashes are retained in
`sample.metadata["tirx_candidates"]`; the immutable winning source and its
initial report are in `tirx_best`, and the final recheck report is in
`tirx_report`. Reward uses the final recheck. These are Sample metadata, not a
separate persistent artifact archive. Evaluation latency/noise handling and a
separate evaluation-call budget remain production integration work.

## Integration sketch (not a standalone launch command)

Keep the working PithTrain launcher/backend configuration. Replace math-specific
data, reward and validation settings with the kernel task settings:

```bash
export TIRX_IMAGE=your-prepared-tirx-image:tag
export TIRX_EVALUATOR=your_project.kcoral_adapter.evaluate
export TIRX_MAX_TURNS=16
export TIRX_MAX_OBSERVATION_TOKENS=2048
# export TIRX_NETWORK=your-restricted-benchmark-network

# Add/replace these Slime arguments in the working launcher:
--custom-generate-function-path examples.tirx_agent.generate.generate
--prompt-data /path/to/kernel_tasks.jsonl
--input-key prompt
--metadata-key metadata
--rollout-max-context-len 8192
--rollout-max-response-len 1024
```

Do not pre-render prompts with `--apply-chat-template`: the custom loop does it.
Remove math reward/eval settings, use kernel evaluation tasks, disable routing
replay, partial rollout and group RM. Generation fills `sample.reward`, so the
outer Slime loop skips its default reward call. Ensure final context limits fit
both SGLang and the PithTrain token/microbatch configuration. Pass environment
variables through Ray runtime settings to workers. This example requires Docker
access on rollout workers, not on the training GPU execution path.

## Mac validation

From the repository root:

```bash
python3 -m unittest examples.tirx_agent.test_core -v
```

The tests use a fake tokenizer, fake Sample, fake inference and fake environment.
They validate loop flow, masks/token alignment, parsing recovery, budgets, reward
validation, immutable best-candidate selection, full-trace retention, final
recheck failure, observation token caps and bounded subprocess output/timeouts.
They do NOT validate real
Slime imports, Docker, TIRx, kcoral, SGLang, PithTrain or GPU performance.

Cluster validation should proceed from one sandbox command, to one real kernel
evaluation, to one recorded multi-turn rollout, then a tiny training step.
Inspect actual Sample token/logprob/mask alignment before scaling up.
