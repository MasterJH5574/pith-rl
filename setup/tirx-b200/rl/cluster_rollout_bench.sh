#!/usr/bin/env bash
# Rollout-only step on one node: one group of twenty siblings of one task with real sandboxes and
# judge, SGLang engines on this step's eight GPUs, no trainer, no weight sync, no checkpoint. Runs in
# the cluster checkout that holds the PithTrain venv. Launch as one srun step with --nodes=1
# --gres=gpu:8 --cpus-per-task=24 --mem=300G (it uses 8.3 CPUs on average and at most 9.5 in one second, measured
# 2026-12-24). Of the node's 128 CPUs, 104 are left for the sandbox steps: twenty tool sandboxes of 4 and six CPU checks or judge builds of 4
# at once; no other limit but Slurm's holds a check back. The memory is that of the training layout's engine node
# (cluster_one_step_pithtrain.sh, which has the budget of the sandbox steps that run beside it). A step that
# leaves less than the tool sandboxes and two CPU gates is refused (sandbox_memory.py): --mem above 806G needs
# a smaller "sandbox_memory" in the config.
# The node is prepared as a training run's is (launch_env.sh, prepare_launch.py): the executor, task runtime
# and RL config come from one validated directory (TIRX_SOURCE_EXECUTOR, default the live validated one; the
# config can be overridden with TIRX_RL_CONFIG), the task image is localized and verified, and
# outputs go to this node's /tmp and are published to workspace/rollout-bench/<job>.<step>-<label>.
# usage: cluster_rollout_bench.sh <label> --prompt-data setup/tirx-b200/rl/<task>.jsonl [slime args]
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
: "${SLURM_JOB_ID:?Run inside the authorized allocation}"
: "${CUDA_VISIBLE_DEVICES:?Slurm must assign eight GPUs}"
label=${1:?Provide a label}; shift
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
python3 setup/tirx-b200/rl/check_prompt_data.py "$@"
source setup/tirx-b200/rl/launch_env.sh "$PWD/workspace/rollout-bench/$SLURM_JOB_ID.$SLURM_STEP_ID-$label"
export TIRX_SANDBOX_SLOTS=${TIRX_SANDBOX_SLOTS:-24}
# The tee outlives Slurm's SIGTERM: without a reader, bash died of SIGPIPE before its exit trap published anything.
exec > >(trap '' TERM; exec tee "$TIRX_RL_OUTPUT/console.log") 2>&1
echo "label=$label executor=$TIRX_SOURCE_EXECUTOR config=$TIRX_RL_CONFIG args=$*"
uv run --no-project --python /usr/bin/python3 python setup/tirx-b200/rl/prepare_launch.py "$@"
bash setup/tirx-b200/rl/with_kcoral_tunnel.sh \
bash -c '
  uv run --no-project --python "$PWD/workspace/runtime/controller-venv/bin/python" \
    python setup/tirx-b200/rl/probe_remote_cuda.py "$TIRX_RL_OUTPUT/judge-liveness" &&
  bash setup/tirx-b200/rl/megatron_env.sh bash -c "export PATH=\"\$0/bin:\$PATH\" RAY_AUTH_MODE=token; exec bash setup/tirx-b200/rl/run_rollout_bench.sh \"\$@\"" "$0" "$@"
' "$VENV" "$@"
python3 setup/tirx-b200/rl/rollout_timeline.py "$TIRX_RL_OUTPUT" --json "$TIRX_RL_OUTPUT/timeline.json" || true
# Source-contract refusals by rule (candidates and tool results), so contract changes are judged on data.
python3 examples/tirx_agent/contract_refusals.py "$TIRX_RL_OUTPUT" --json "$TIRX_RL_OUTPUT/contract-refusals.json" || true
