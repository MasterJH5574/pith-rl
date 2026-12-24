# Sourced by cluster_rollout_bench.sh and cluster_one_step_pithtrain.sh, in the repository root, on each node of
# the step: source launch_env.sh <results dir>
# The environment that a rollout has whether or not a trainer runs beside it: the PithTrain venv and the
# containers' extra mounts, the checkpoint, the node-local output directory (node_local_output.sh, which copies it to
# <results dir> at exit), the executor with its task runtime and RL config, and the judge's key. It also sets
# VENV and RL_REPO for the caller. The checks and the run's executor.json are prepare_launch.py.
RL_REPO=$PWD
# The checkout's venv, or the one TIRX_PITHTRAIN_VENV names. It may be a symlink to another checkout's: mount its
# real path.
VENV=$(readlink -f "${TIRX_PITHTRAIN_VENV:-$RL_REPO/.venv-pithtrain}")
PITHTRAIN_DIR=$(python3 -c "import json;print(json.load(open('$VENV/environment-versions.json'))['pithtrain_dir'])")
BASE_PYTHON=$(dirname "$(dirname "$(dirname "$(readlink -f "$VENV/bin/python")")")")
# The PithTrain source: the venv's editable checkout, or a copy that megatron_env.sh puts ahead of it. A rollout-only
# run parses the trainer's configuration too, so both need a PithTrain whose TrainingCfg takes prepare.
export TIRX_PITHTRAIN_SRC=${TIRX_PITHTRAIN_SRC:-$PITHTRAIN_DIR}
grep -q 'cfg\.prepare(model)' "$TIRX_PITHTRAIN_SRC/pithtrain/modules/training.py" || {
  echo "No PithTrain with training.prepare (upstream main, 2f9cbaa or later) at $TIRX_PITHTRAIN_SRC; name one in TIRX_PITHTRAIN_SRC" >&2
  exit 2; }
CONTROLLER_WORKSPACE=$(sed -n 's#^home = \(.*/workspace\)/.*#\1#p' workspace/runtime/controller-venv/pyvenv.cfg)
export TIRX_EXTRA_RO_MOUNTS="$BASE_PYTHON,$TIRX_PITHTRAIN_SRC,$CONTROLLER_WORKSPACE"
[[ $VENV == "$RL_REPO"/* ]] || TIRX_EXTRA_RO_MOUNTS="$TIRX_EXTRA_RO_MOUNTS,$VENV"
export TIRX_CONTAINER_ENGINE=enroot TIRX_TRAINING_SLURM=1 TIRX_SANDBOX_BACKEND=enroot
export TIRX_RL_RUNTIME=$(readlink -f workspace/runtime)
export TIRX_HF_CHECKPOINT=$(readlink -f workspace/models/Qwen3.8-27B)
source setup/tirx-b200/rl/node_local_output.sh "${1:?Supply the shared results directory}"
export TIRX_ENROOT_CONFIG="$TIRX_RL_OUTPUT/executor.json"
# The executor the run copies and localizes: the validated one unless an arm names a validated candidate.
export TIRX_SOURCE_EXECUTOR=${TIRX_SOURCE_EXECUTOR:-$TIRX_RL_RUNTIME/tirx-enroot/validated/executor.json}
# The task runtime and the default RL config come from the executor's own directory (a validated
# candidate holds all three), so a candidate image is never paired with the live runtime's ID.
executor_dir=$(dirname -- "$(readlink -f -- "$TIRX_SOURCE_EXECUTOR")")
[[ -e $executor_dir/task-runtime.json ]] || executor_dir=$TIRX_RL_RUNTIME/tirx-enroot/validated
export TIRX_TASK_RUNTIME="$executor_dir/task-runtime.json"
export TIRX_RL_CONFIG=${TIRX_RL_CONFIG:-$executor_dir/config.json}
export TIRX_KCORAL_KEY="$PWD/workspace/ssh/kcoral"
export TIRX_KCORAL_KNOWN_HOSTS="$PWD/workspace/ssh/known_hosts"
export PITH_TIRX_JUDGE_WAIT_SECONDS=${PITH_TIRX_JUDGE_WAIT_SECONDS:-3600}
export OMP_NUM_THREADS=6
