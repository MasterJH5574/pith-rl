# Review and reproduce TIRx rollouts

**Current integration:** [stable release migration and resume plan](../../artifacts/tirx-b200/stable-20261116/README.md),
[cluster operation](rl/CLUSTER.md), and [Enroot execution](rl/ENROOT.md).
The cluster integration uses Enroot with a remote B200 judge. The local Docker
commands below describe the historical standalone setup, not the current
cluster launch procedure. Historical studies require their frozen manifests.

[Historical rc0 migration, validation and queue](../../artifacts/tirx-b200/rc0-20261110/README.md) · [Live status](../../artifacts/tirx-b200/rc0-20261110/STATUS.md)

Start with the [short findings report](../../examples/tirx_agent/README.md), then
[recommendations](NEXT.md). The main repo is `~/Workspace/pith-rl`
(`/raid/user_data/ruihangl/pith-rl`); run commands from its root.

The latest [environment-friction fixes and validation](../../artifacts/tirx-b200/environment-friction-20261101/README.md) add clearer failure feedback and a CPU probe command.

The [reward v2 report](../../artifacts/tirx-b200/reward-validation-20261103/README.md)
covers final scoring on the calibrated B200 tasks. The optional
[compaction pilot](../../artifacts/tirx-b200/compaction-pilot-20261103/README.md)
is inference-only; the default continues to use full history.

The [pre-integration checks and queue](../../artifacts/tirx-b200/pre-rl-20261103/README.md) run without training-framework imports. They distinguish archived acquisition outcomes from fresh optimization groups and reference replay from eventual trainer parity.

## Review in this order

| Area | Files / behavior |
|---|---|
| What the model is asked | [GEMM prompt](prompts/gemm-bf16-nt.txt), [attention prompt](prompts/attention-causal-window.txt), [neutral instructions](profiles/provider-neutral-coding.json). Empty workspace, public references, no instruction mandate; stop at first correctness. |
| Model-visible environment | [GEMM guide](docs/EXPLORATION.md), [attention guide](docs/ATTENTION.md), [CPU tools](harness_check.py). CPU Torch, executable zoo, PTX docs, SyncCheck, RaceCheck, NumSim, PTX dump and `apply_patch`. |
| Local rollout | [entry point](../../examples/tirx_agent/explore_b200.py), [episode loop](../../examples/tirx_agent/core.py), [inference](../../examples/tirx_agent/inference.py). Native tool protocols, budget accounting, failed-submit feedback, terminal grading and fresh final recheck. |
| Isolation / evaluation | [Docker environment](../../examples/tirx_agent/environment.py), `CheckedEvaluator` in the entry point, [GPU adapter](../../examples/tirx_agent/kcoral_evaluator.py), [remote sandbox](remote_executor.py), [GEMM worker](b200_worker.py), [attention worker](attention_worker.py). Immutable source identity, independent CPU checks and GPU numerical tests. |
| Submission interface | [factory contract](factory_contract.py), [DSL contract](exploration_contract.py). One native kernel, including supported factory/tensor-map host setup; not arbitrary host computation or multiple GPU kernels. |
| API / harness comparisons | [API runner](run_api_study.py), [shared MCP tools](codex_baseline_bridge.py), [DeepSeek Harness runner](run_dsh_study.py). Same task tools/judge; native OpenAI Codex used a separately archived runner without our submission ABI. |
| Evidence / training boundary | [milestones](../../examples/tirx_agent/milestones.py), [alignment](../../examples/tirx_agent/alignment.py), [reward](../../artifacts/tirx-b200/REWARDS.md). Local sampled IDs/log probabilities are retained. API usage is not RL policy data. `generate.py` is an unvalidated Slime/SGLang prototype, not the current rollout baseline. |

## Current runtime and commands

[Runtime pins](runtime.json) now select the validated stable Enroot image for
GEMM and attention. Use the cluster launchers linked above with their explicit
Enroot configuration. The following standalone commands require the historical
study's Docker manifests and sources; the stable Enroot image is not a Docker image.
Those launchers respect the explicitly selected Docker endpoint and use
`B200_PYTHON` (or the invoking Python for API tools).

```sh
source setup/tirx-b200/runtime-env.sh
```

The Python environments, package cache, and private Docker data now live on
permanent `/raid` storage. See [durable runtime and restoration](DURABLE_RUNTIME.md)
for the image archive, exact package locks, validation, and restart commands.

For a local Qwen run, explicitly select an idle, usable inference GPU:

```sh
export INFERENCE_GPU_UUID=GPU-...  # actual idle inference device, separate from judge
setup/tirx-b200/run-exploration.sh \
  --model /raid/catalyst/models/Qwen3.8-27B \
  --task attention --output "$B200_RUNTIME_ROOT/runs/qwen-attention-new" --seed 200
```

Use `--task gemm` for GEMM; `--size 128` or `--size 1024` selects its square shape.
Attention's shape is fixed. Defaults: 48 turns, 131,072 context tokens, 8,192
output tokens per generation chunk with prefix continuation, thinking enabled,
temperature 0.6, top-p 0.95, top-k 20, 10,800 seconds. Resource controls such as
sharding/prefill chunking remain available for other checkpoints. They are not
extra baseline ablations. The launcher checks GPU idleness; the device ending
`5769dc1f229c` is known unusable. NVML idleness alone does not establish usability.

For DeepSeek, run a budgeted proxy in a separate terminal. Only the proxy needs
`DPSK_API_KEY`; it can read the literal value from `.zshrc` without printing it.

```sh
"$B200_PYTHON" setup/tirx-b200/deepseek_proxy.py \
  --output "$B200_RUNTIME_ROOT/runs/proxy-new" --port 8913 \
  --cap-usd 2 --max-generated-per-run 100000
"$B200_PYTHON" setup/tirx-b200/run_api_study.py \
  --output "$B200_RUNTIME_ROOT/runs/deepseek-attention-new" --controller direct \
  --model deepseek-flash --task attention --proxy http://127.0.0.1:8913
```

`--controller codex` selects Codex with the shared tools. Stop the proxy after
use. The optional `--instructions-json` changes the direct/local instruction
profile; the longer neutral profile remains the default. Model reasoning,
resource limits and explicit image overrides remain supported controls.

The DeepSeek Harness GEMM comparator uses `run_dsh_study.py --output PATH
--proxy URL` and the pinned SDK 0.2.1rc2 installation/profile described in the
[original setup provenance](../../artifacts/tirx-b200/harness-qwen38-20261026/setup/).
Its retired connection-only `--smoke` mode is in the backup. No attention trial
through that harness has been claimed.

## Read one trajectory

For a [local Qwen example](../../artifacts/tirx-b200/planned-tests-20261026/qwen-reliability/seed-110/),
start with `result.json` and `milestones.json`, then `sample.json` for actions and
observations, `inference/` for native generations, `commands/` for full tool output,
`kernel.py` for the verified incumbent and `evaluations/` for independent reports.
`last_kernel.py` may differ from the best verified candidate.

For [API/shared Codex examples](../../artifacts/tirx-b200/codex-attention-20261029/),
read the study README, `bridge/bridge-events.jsonl`, `bridge/recheck.json`, source
and instruction audits. `raw-session.jsonl` / `cli.jsonl` preserve Codex activity;
direct API runs use `history.json` and request/response records. Native Codex
workspaces retain agent-built test drivers plus our independent rechecks. Treat
later operator compilation as post-hoc evidence, not feedback the agent received.

## Validation and historical reproduction

```sh
"$B200_PYTHON" -m unittest examples.tirx_agent.test_core \
  examples.tirx_agent.test_b200 examples.tirx_agent.test_b200_numerics \
  examples.tirx_agent.test_baseline examples.tirx_agent.test_attention
"$B200_PYTHON" setup/tirx-b200/audit_exploration.py /path/to/completed/episode
```

The current evaluator pins and rechecks are documented in the [archived failure audit](../../artifacts/tirx-b200/evaluator-adjudication/README.md).

The [cleanup record](../../artifacts/tirx-b200/cleanup-20261029/README.md) contains
before/after source snapshots and actual GPU regression evidence. No paid model
rollouts were run for this cleanup. Rebuild the current GEMM image from
[Dockerfile.gemm](Dockerfile.gemm); its attention parent is reconstructible from
[the recovered build context](../../artifacts/tirx-b200/planned-tests-20261026/runtime-recovery-20261028/).
Use a small build context containing only the Dockerfile and the copied guide.

Historical reproduction must use the study's source/profile/image snapshots.
The [frozen Qwen manifest](baselines/qwen38-27b.json) and `run_reliability.py` still
identify the October 26 implementation and deliberately reject today's changed
sources. Restore root commit `38ba1967c0f11b28097a759635374e2af8d6a369` plus
[its source overlay](../../artifacts/tirx-b200/baseline-cleanup-20261026/after-cleanup.tar.gz)
in a separate checkout. Old `/tmp` Docker layers were damaged; use archived build
provenance to restore them, or label a rebuilt runtime as a new experiment.
