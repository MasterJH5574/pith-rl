# Sourced by launch_env.sh on each node of the step: source node_local_output.sh <results dir>
# The shared Weka quota fills up for hours at a time (other tenants), so a run writes only to this
# node's /tmp: outputs ($TIRX_RL_OUTPUT), its checkpoint and Ray's temp. On exit, publish_results
# copies everything but the checkpoint and the sandbox state to <results dir> on Weka, retrying
# every minute for an hour. checkpoint.json records the node, the path and checkpoint.sha256 (a
# hash of every file), the proof that it was saved; the checkpoint itself (about 300 GB at 27B) is
# then deleted, since nothing resumes from a node's /tmp. TIRX_KEEP_NODE_CHECKPOINT=1 keeps it.
# (The async run's TIRX_CHECKPOINT_ROOT puts its checkpoint on shared storage instead; none is
# left here.)
# When a batch fails the alignment check, the driver saves the weights and writes keep-checkpoint into the output
# directory (examples/tirx_agent/alignment_hold.py): such a checkpoint is never deleted here.
TIRX_RESULTS=${1:?Supply the shared results directory}
# Where the driver writes that alert and reads the decision, on shared storage while the run goes.
export TIRX_ALIGNMENT_DIR="$TIRX_RESULTS/alignment"
mkdir -p "$TIRX_ALIGNMENT_DIR" || unset TIRX_ALIGNMENT_DIR
export TIRX_RUN_LOCAL="/tmp/tirx-run-$SLURM_JOB_ID.$SLURM_STEP_ID"
export TIRX_RL_OUTPUT="$TIRX_RUN_LOCAL/output"
# Short: Ray's AF_UNIX socket paths under its session directory must stay within 107 bytes.
export TIRX_RAY_TEMP="$TIRX_RUN_LOCAL/ray"
# The home directory is on shared storage too: when it filled, `uv run` failed on ~/.cache/uv before the run
# began. Tools on this node keep their caches here instead (enroot creates its cache directory at every call);
# the container has its own (megatron_env.sh). Explicit names win over ones the launching shell exports.
export XDG_CACHE_HOME="$TIRX_RUN_LOCAL/cache"
export UV_CACHE_DIR="$XDG_CACHE_HOME/uv" PIP_CACHE_DIR="$XDG_CACHE_HOME/pip" HF_HOME="$XDG_CACHE_HOME/huggingface"
export TORCH_HOME="$XDG_CACHE_HOME/torch" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton" CUDA_CACHE_PATH="$XDG_CACHE_HOME/nv"
export ENROOT_CACHE_PATH="$XDG_CACHE_HOME/enroot" WANDB_CACHE_DIR="$XDG_CACHE_HOME/wandb"
mkdir -p "$TIRX_RL_OUTPUT" "$TIRX_RAY_TEMP" "$XDG_CACHE_HOME"
TIRX_NODE_LOCAL_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

# A cancelled run leaves its sandbox steps running: Slurm kills their srun clients with this step,
# but each worker waits on its stdin until its step's time limit, holding CPUs and memory that the next
# run on its node needs. Node 0, whose controller started every sandbox of the run on either node, cancels
# the ones still running: cancel_sandbox_steps.py matches only this allocation's
# pith-rl/tirx-enroot steps whose state directory is this run's (the directories name its step).
cancel_sandbox_steps() {
  [[ ${SLURM_NODEID:-0} == 0 ]] || return 0
  timeout 60 python3 "$TIRX_NODE_LOCAL_DIR/cancel_sandbox_steps.py" --job "$SLURM_JOB_ID" \
    --state-root "$TIRX_RL_OUTPUT/workers" \
    || echo "Could not cancel this run's leftover sandbox steps" >&2
}

publish_results() {
  local status=$? attempt
  set +e
  # On SIGTERM Slurm also ends the console tee; a closed pipe must not stop the copy.
  trap '' PIPE
  # First, within Slurm's kill wait after a cancel.
  cancel_sandbox_steps
  local checkpoint="$TIRX_RL_OUTPUT/checkpoint" TIRX_KEEP_NODE_CHECKPOINT=${TIRX_KEEP_NODE_CHECKPOINT:-0}
  [[ ! -e $TIRX_RL_OUTPUT/keep-checkpoint ]] || TIRX_KEEP_NODE_CHECKPOINT=1
  if [[ -d $checkpoint ]] && (( status >= 128 )); then
    # A preempted or cancelled step has 30 s (Slurm's KillWait), too short to hash 300 GB: publish the results.
    [[ ${TIRX_KEEP_NODE_CHECKPOINT:-0} == 1 ]] || rm -rf -- "$checkpoint" &
  elif [[ -d $checkpoint ]]; then
    # Batches of eight lines stay below PIPE_BUF, so parallel hashers never interleave a line.
    (cd "$checkpoint" && find . -type f -print0 | xargs -0 -r -n 8 -P 16 sha256sum | sort -k 2) \
      > "$TIRX_RL_OUTPUT/checkpoint.sha256"
    printf '{"node": "%s", "path": "%s", "files": %d, "bytes": %d, "manifest": "checkpoint.sha256"}\n' \
      "$(hostname)" "$checkpoint" "$(wc -l < "$TIRX_RL_OUTPUT/checkpoint.sha256")" \
      "$(du -sb "$checkpoint" | cut -f1)" > "$TIRX_RL_OUTPUT/checkpoint.json"
    cat "$TIRX_RL_OUTPUT/checkpoint.json"
    if [[ ${TIRX_KEEP_NODE_CHECKPOINT:-0} != 1 ]]; then
      rm -rf -- "$checkpoint" && echo "Deleted the node-local checkpoint $checkpoint"
    fi
  fi
  echo "Publishing $(hostname):$TIRX_RL_OUTPUT to $TIRX_RESULTS (exit status $status)"
  for attempt in $(seq 1 "${TIRX_PUBLISH_ATTEMPTS:-60}"); do
    if mkdir -p "$TIRX_RESULTS" &&
        tar -C "$TIRX_RL_OUTPUT" --exclude=./checkpoint --exclude=./workers -cf - . |
        tar -C "$TIRX_RESULTS" -xf -; then
      echo "Published results to $TIRX_RESULTS"
      exit "$status"
    fi
    echo "Publishing attempt $attempt failed (shared quota full?); retrying in 60 s" >&2
    sleep 60
  done
  echo "Results not published; they remain on $(hostname):$TIRX_RL_OUTPUT" >&2
  exit $(( status ? status : 1 ))
}
trap publish_results EXIT
# Slurm's SIGTERM (cancel, time limit, a failed peer task) still publishes what exists.
trap 'exit 143' TERM
