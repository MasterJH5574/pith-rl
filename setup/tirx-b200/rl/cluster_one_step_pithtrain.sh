#!/usr/bin/env bash
# The PithTrain arm of the one-step run on two nodes of one Slurm allocation: one srun step with a task and
# --gres=gpu:8 on each, run in the cluster checkout that holds the PithTrain
# venv (.venv-pithtrain). Both tasks run this script:
#   node 0: verification, then one container that starts the Ray head with its eight GPUs (the
#           trainer, pp1 x cp8), waits for node 1, and runs the driver (run_one_step_pithtrain.sh);
#   node 1: one container that joins the head as a Ray worker exposing its eight GPUs (the SGLang
#           engines, run_one_step_pithtrain.sh) once the head's Ray port answers, and leaves when
#           it stops answering. No marker file: Ray's readiness is the only handshake.
# The actor placement group (eight bundles, created first, PACK) can only fit on node 0, and the
# rollout group then takes node 1's eight GPUs.
# The step is heterogeneous (srun <node 0's options> <command> : <node 1's> <command>), so that each node has
# its own --mem; defer_cpu_validation.py builds the command. It is still one step: the same SLURM_STEP_ID, node
# 0 first, and either side's failure ends the other. Its node list is sorted by name, so TIRX_STEP_NODES names
# "<node 0>,<node 1>".
# Sandbox steps run beside the GPU step: tool sandboxes at sandbox_cpus with 32 GB, or the config's
# sandbox_memory, judge builds at sandbox_cpus with 16 GB, CPU gates at gate_cpus with 64 GB
# (TIRX_SANDBOX_CPUS and TIRX_GATE_CPUS override the executor's, sandbox_widths.py).
# TIRX_SANDBOX_SLOTS="<node 0>,<node 1>" is how many each node takes. The default is 0,24: none beside the
# trainer, whose step then has 1,500 GB of its node's 1,575 GB (1,612,640 MB). On node 1 the engine's step has
# 300 GB (it used at most 160), twenty tool sandboxes take 640 GB and four gates 256 GB, which leaves
# 378 GB. Of the 96 CPUs beside the step, twenty tool sandboxes of 4 leave 16: four gates of 4.
# A second group (24,24) puts twenty tool sandboxes beside the trainer, whose step then has 800 GB: the 134 GB
# left there hold two gates. A layout without room for the tool sandboxes and two gates on every
# node it uses is refused (sandbox_memory.py).
# A node with slots localizes the task rootfs, node 1 before it joins Ray (so the head starts the driver only
# once it is ready). Node 0, where the episodes' process runs, lists those nodes in the run's executor.json, and
# environment.make_environment puts each sandbox on the one with the most free slots. A sandbox's state is on
# its own node's /tmp (enroot_environment.STATE_COMMAND).
# Each node writes only to its own /tmp (node_local_output.sh) and copies its results to the shared
# workspace at exit; the checkpoint stays on node 0.
# cluster_async_pithtrain.sh runs the asynchronous multi-step run through this script on the same
# layout: it sets TIRX_RUN_SCRIPT (what node 0 runs) and TIRX_RESULTS_ROOT (where results go).
# TIRX_VERIFY_CHECKPOINT=1 loads the saved checkpoint back on the trainer's GPUs at the end (check_saved_checkpoint.py).
# usage: cluster_one_step_pithtrain.sh <passed PithTrain broad-replay result.json> <step-0 DCP root>
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
: "${SLURM_JOB_ID:?Run inside the authorized allocation}"
: "${CUDA_VISIBLE_DEVICES:?Slurm must assign eight GPUs per node}"
export TIRX_CONTEXT_REPLAY_RESULT=$(readlink -f "${1:?Supply a passed PithTrain broad-replay result.json}")
export TIRX_PITHTRAIN_LOAD=$(readlink -f "${2:?Supply the step-0 DCP root (holding torch-dcp/)}")
node=${SLURM_NODEID:?}
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
# The data of the script node 0 runs: only the asynchronous run reads TIRX_PROMPT_DATA.
prompt_data=setup/tirx-b200/rl/gemm.jsonl
[[ ${TIRX_RUN_SCRIPT:-} != run_async_pithtrain.sh ]] || prompt_data=${TIRX_PROMPT_DATA:-$prompt_data}
python3 setup/tirx-b200/rl/check_prompt_data.py --prompt-data "$prompt_data"
export TIRX_RUN_SCRIPT=${TIRX_RUN_SCRIPT:-run_one_step_pithtrain.sh}
source setup/tirx-b200/rl/launch_env.sh \
  "$PWD/${TIRX_RESULTS_ROOT:-workspace/one-step-pithtrain}/$SLURM_JOB_ID.$SLURM_STEP_ID"
# A staged checkout's workspace is a directory of links, whose targets the container does not see by itself.
export TIRX_EXTRA_RO_MOUNTS="$TIRX_EXTRA_RO_MOUNTS,$(dirname -- "$TIRX_CONTEXT_REPLAY_RESULT"),$TIRX_PITHTRAIN_LOAD"
step_nodes=${TIRX_STEP_NODES:-$(scontrol show hostnames "$SLURM_STEP_NODELIST" | paste -sd,)}
export TIRX_STEP_NODES=$step_nodes
IFS=, read -r -a step_nodes <<< "$step_nodes"
[[ ${#step_nodes[@]} == 2 && ${step_nodes[$node]} == "$SLURMD_NODENAME" ]] || {
  echo "TIRX_STEP_NODES ($TIRX_STEP_NODES) must name the step's two nodes, this one ($SLURMD_NODENAME) as node $node" >&2
  exit 2; }
head_host=${step_nodes[0]}
head_ip=$(getent ahostsv4 "$head_host" | awk 'NR==1{print $1}')
port=$((6400 + (10#${SLURM_JOB_ID//[!0-9]/} + SLURM_STEP_ID) % 500))
export TIRX_RAY_ADDRESS="$head_ip:$port"
IFS=, read -r slots0 slots1 <<< "${TIRX_SANDBOX_SLOTS:-0,24}"
[[ $slots0,$slots1 =~ ^[0-9]+,[0-9]+$ ]] && (( 10#$slots0 + 10#$slots1 > 0 )) || {
  echo "TIRX_SANDBOX_SLOTS must be <node 0 slots>,<node 1 slots>, not both 0" >&2; exit 2; }
export TIRX_SANDBOX_SLOTS="$slots0,$slots1"
# W&B (TIRX_WANDB_NAME, wandb_args.sh) logs in with the key it finds in the account's netrc. Node 0 checks that
# login with the server before any GPU work rather than fail at the first log.
if [[ -n ${TIRX_WANDB_NAME:-} && ${TIRX_WANDB_OFFLINE:-0} == 0 ]]; then
  export NETRC=${NETRC:-$HOME/.netrc}
  if [[ $node == 0 ]]; then
    "$VENV/bin/python" setup/tirx-b200/rl/wandb_login_check.py "${TIRX_WANDB_HOST:-https://api.forge.coreweave.com}" || {
      echo 'W&B login failed; fix the credentials or set TIRX_WANDB_OFFLINE=1' >&2; exit 2; }
  fi
fi

if [[ $node != 0 ]]; then
  exec > "$TIRX_RL_OUTPUT/worker-node$node.log" 2>&1
  if (( slots1 > 0 )); then
    # This node's own verified extraction of the validated image, at the path node 0's executor
    # names; a failure ends this task and, through --kill-on-bad-exit, node 0's.
    uv run --no-project --python /usr/bin/python3 python setup/tirx-b200/rl/localize_rootfs.py \
      "$TIRX_SOURCE_EXECUTOR"
  fi
  # Node 0 verifies, localizes the task image and probes the judge before it starts Ray. Bounded,
  # in case it dies without srun ending this task.
  deadline=$((SECONDS + ${TIRX_RAY_HEAD_WAIT_SECONDS:-7200}))
  until timeout 5 bash -c 'exec 3<>"/dev/tcp/$0/$1"' "$head_ip" "$port" 2>/dev/null; do
    if (( SECONDS > deadline )); then echo "Ray head $TIRX_RAY_ADDRESS never answered" >&2; exit 1; fi
    sleep 5
  done
  bash setup/tirx-b200/rl/megatron_env.sh bash setup/tirx-b200/rl/pithtrain_ray_node.sh \
    worker "$VENV" "$TIRX_RAY_ADDRESS" "$TIRX_RAY_TEMP"
  exit 0
fi

# The tee outlives Slurm's SIGTERM: without a reader, bash died of SIGPIPE before its exit trap published anything.
exec > >(trap '' TERM; exec tee "$TIRX_RL_OUTPUT/console.log") 2>&1
uv run --no-project --python /usr/bin/python3 python - <<'PY'
import hashlib
import json
import os
from pathlib import Path
import sys

sources = [*Path('setup/tirx-b200').glob('*.py'), *Path('examples/tirx_agent').glob('*.py'),
           *Path('setup/tirx-b200/rl').glob('*.py'), *Path('setup/tirx-b200/rl').glob('*.sh'),
           *Path('slime/backends/pithtrain_utils').rglob('*.py'), Path('slime/utils/data.py')]
Path(os.environ['TIRX_RL_OUTPUT'], 'source-manifest.json').write_text(json.dumps(
    {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources}, indent=2))
report = json.loads(Path(os.environ['TIRX_CONTEXT_REPLAY_RESULT']).read_text())
# A passed single-capture replay, or group evidence (validated in full by one_step_driver.py).
if (report.get('kind') != 'group_replay'
        and (report.get('status') != 'passed' or len(report.get('contexts', [])) != 3)):
    raise RuntimeError('PithTrain broad replay has not passed')
if not Path(os.environ['TIRX_PITHTRAIN_LOAD'], 'torch-dcp', '00000000').is_dir():
    raise RuntimeError('Missing the step-0 DCP checkpoint')
sys.path.insert(0, 'setup/tirx-b200/rl')
from examples.tirx_agent.async_steps import training_context
from prepare_launch import check_training_rows, prepare
print('Context length:', training_context(os.environ['TIRX_RL_CONFIG']), flush=True)
print('Training tasks:', json.dumps(check_training_rows(os.environ)), flush=True)
# The nodes with sandbox slots, node 0 first.
devices = prepare([(node, int(slots)) for node, slots in
                   zip(os.environ['TIRX_STEP_NODES'].split(','), os.environ['TIRX_SANDBOX_SLOTS'].split(','))])
print('Verified checkpoint, PithTrain replay gate, step-0 DCP and eight idle GPUs:', devices, flush=True)
PY
echo "Ray head $TIRX_RAY_ADDRESS"
status=0
# A dry run (TIRX_DRY_RUN=1, launch_trial.py --dry-run) has no GPU and sends the judge nothing: it stops in the driver
# after the last check, once Ray joins the two nodes.
tunnel=(bash setup/tirx-b200/rl/with_kcoral_tunnel.sh)
[[ ${TIRX_DRY_RUN:-0} != 1 ]] || tunnel=()
"${tunnel[@]}" \
bash -c '
  if [[ ${TIRX_DRY_RUN:-0} != 1 ]]; then
    uv run --no-project --python "$PWD/workspace/runtime/controller-venv/bin/python" \
      python setup/tirx-b200/rl/probe_remote_cuda.py "$TIRX_RL_OUTPUT/judge-liveness"
  fi &&
  bash setup/tirx-b200/rl/megatron_env.sh bash setup/tirx-b200/rl/pithtrain_ray_node.sh \
    head "$0" "$1" "$2" "$TIRX_RAY_TEMP"
' "$VENV" "$head_ip" "$port" || status=$?
(( status == 0 )) || exit "$status"
# A run that stopped at a held batch before its first update saved nothing (alignment_hold.py).
if [[ -e $TIRX_RL_OUTPUT/alignment-stop.json && ! -e $TIRX_RL_OUTPUT/keep-checkpoint ]]; then TIRX_VERIFY_CHECKPOINT=0; fi
if [[ ${TIRX_VERIFY_CHECKPOINT:-0} == 1 && ${TIRX_DRY_RUN:-0} != 1 ]]; then
  # Ray has stopped, so the trainer's GPUs are free: load the node-local checkpoint back before it is deleted.
  echo 'Loading the checkpoint back'
  bash setup/tirx-b200/rl/megatron_env.sh "$VENV/bin/torchrun" --standalone --nproc-per-node=8 \
    setup/tirx-b200/rl/check_saved_checkpoint.py --checkpoint "$TIRX_RL_OUTPUT/checkpoint" --step0 "$TIRX_PITHTRAIN_LOAD" \
    --driver-result "$TIRX_RL_OUTPUT/driver-result.json" --output "$TIRX_RL_OUTPUT/checkpoint-verification.json"
fi
cat "$TIRX_RL_OUTPUT/driver-result.json"
