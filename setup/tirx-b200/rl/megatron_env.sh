#!/usr/bin/env bash
# Separate persistent environment; host networking keeps the existing judge reachable.
set -euo pipefail
RL_REPO=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)
RL_RUNTIME=${TIRX_RL_RUNTIME:-/raid/user_data/ruihangl/pith-rl-runtime/rl-integration-20261112}
RL_CHECKPOINT=${TIRX_HF_CHECKPOINT:-/raid/catalyst/models/Qwen3.8-27B}
export PYTHONPATH="$RL_REPO:/root/Megatron-LM"
# The PithTrain arm can pin its trainer source ahead of the venv's editable install.
if [[ -n ${TIRX_PITHTRAIN_SRC:-} ]]; then
  export PYTHONPATH="$TIRX_PITHTRAIN_SRC:$PYTHONPATH"
fi
if [[ -d "$RL_RUNTIME/rl-overlay" ]]; then
  export PYTHONPATH="$RL_RUNTIME/rl-overlay:$PYTHONPATH"
fi
if [[ ${TIRX_CONTAINER_ENGINE:-apptainer} == enroot ]]; then
  if [[ ! -s "$RL_RUNTIME/megatron.sqsh.sha256" ]]; then
    echo 'Finish image preparation and checksum verification before starting the runtime' >&2
    exit 1
  fi
  # This regenerable extraction cache is node-local, as is a one-step run's directory
  # (node_local_output.sh). The immutable image, model and home/cache remain on persistent storage.
  export ENROOT_DATA_PATH="/tmp/pith-rl-tirx-enroot-$UID-${SLURM_JOB_ID:?}"
  export ENROOT_RUNTIME_PATH="/tmp/pith-rl-tirx-enroot-${SLURM_JOB_ID:?}-${SLURM_STEP_ID:?}"
  export ENROOT_MOUNT_HOME=no
  export ENROOT_MAX_PROCESSORS=${SLURM_CPUS_PER_TASK:-4}
  mkdir -p "$ENROOT_RUNTIME_PATH" "$ENROOT_DATA_PATH" "$RL_RUNTIME/home"
  chmod 700 "$ENROOT_RUNTIME_PATH" "$ENROOT_DATA_PATH"
  (
    flock -x 9
    if [[ -d "$ENROOT_DATA_PATH/megatron" ]] && \
       ! cmp -s "$RL_RUNTIME/megatron.sqsh.sha256" "$ENROOT_DATA_PATH/megatron.ready"; then
      enroot remove --force megatron
    fi
    if [[ ! -d "$ENROOT_DATA_PATH/megatron" ]]; then
      enroot create --name megatron "$RL_RUNTIME/megatron.sqsh"
      cp "$RL_RUNTIME/megatron.sqsh.sha256" "$ENROOT_DATA_PATH/megatron.ready"
    fi
  ) 9> "$ENROOT_DATA_PATH/create.lock"
  mounts=(--mount "$RL_REPO:$RL_REPO:none:bind,rw,x-create=dir"
          --mount "$(command -v uv):/usr/local/bin/uv:none:bind,ro,x-create=file")
  # The cluster checkout's workspace is a symlink into persistent shared storage.
  if [[ -L "$RL_REPO/workspace" ]]; then
    workspace=$(readlink -f "$RL_REPO/workspace")
    mounts+=(--mount "$workspace:$workspace:none:bind,rw,x-create=dir")
  fi
  mounts+=(--mount "$RL_RUNTIME:$RL_RUNTIME:none:bind,rw,x-create=dir"
           --mount "$RL_CHECKPOINT:$RL_CHECKPOINT:none:bind,ro,x-create=dir")
  # Triton, Inductor and CUDA JIT caches live on this node for the whole allocation: on shared
  # storage, a compile failed reading its own cache entry with ESTALE. FlashInfer keeps its
  # prebuilt workspace under $RL_RUNTIME/home.
  compile_cache="/tmp/pith-rl-compile-cache-$UID-${SLURM_JOB_ID:?}"
  mkdir -p "$compile_cache"/{triton,inductor,nv}
  mounts+=(--mount "$compile_cache:$compile_cache:none:bind,rw,x-create=dir")
  if [[ -n ${TIRX_RUN_LOCAL:-} ]]; then
    mounts+=(--mount "$TIRX_RUN_LOCAL:$TIRX_RUN_LOCAL:none:bind,rw,x-create=dir")
  fi
  # The asynchronous run's durable checkpoint root (run_async_pithtrain.sh), written by the trainer
  # ranks, the rollout manager and the driver, wherever Ray placed them.
  if [[ -n ${TIRX_CHECKPOINT_ROOT:-} ]]; then
    mkdir -p "$TIRX_CHECKPOINT_ROOT"
    mounts+=(--mount "$TIRX_CHECKPOINT_ROOT:$TIRX_CHECKPOINT_ROOT:none:bind,rw,x-create=dir")
  fi
  if [[ ${TIRX_TRAINING_SLURM:-0} == 1 ]]; then
    # Enroot's shadow hook replaces passwd/group in the shared extraction.
    # A file bind can disappear from a live container when a later launch
    # replaces that mountpoint. Mount a private parent directory instead.
    # enroot start resets its runtime directory; keep the bind source outside it.
    training_etc=$(mktemp -d "$ENROOT_DATA_PATH/training-etc-${SLURM_STEP_ID}.XXXXXX")
    # Read the immutable image, not the live extraction whose hooks may be
    # rewriting /etc concurrently in another container startup.
    unsquashfs -f -no-progress -no-xattrs -processors "$ENROOT_MAX_PROCESSORS" \
      -d "$training_etc" "$RL_RUNTIME/megatron.sqsh" etc >/dev/null
    training_etc="$training_etc/etc"
    cp --remove-destination /etc/passwd "$training_etc/passwd"
    cp --remove-destination /etc/group "$training_etc/group"
    # The parent mount also covers Enroot's default network-file binds.
    for name in hosts hostname resolv.conf; do
      cp --remove-destination "/etc/$name" "$training_etc/$name"
    done
    mkdir -p "$training_etc/slurm"
    mounts+=(--mount "$training_etc:/etc:none:bind,rw")
    # Trusted controller only: use the cluster's matching client/plugins and
    # Munge socket. Never expose these mounts to generated kernel commands.
    for path in /usr/bin/srun /lib/libmunge.so.2 \
        /lib/x86_64-linux-gnu/liblz4.so.1 \
        /usr/lib/x86_64-linux-gnu/slurm /var/spool/slurmd/conf-cache \
        /run/munge /run/slurm /etc/slurm; do
      [[ -e "$path" ]] || { echo "Missing Slurm controller dependency: $path" >&2; exit 1; }
      kind=file
      [[ ! -d "$path" ]] || kind=dir
      mounts+=(--mount "$path:$path:none:bind,ro,x-create=$kind")
    done
  fi
  # The W&B credentials file (wandb_args.sh), read-only at the same path; its key never enters the
  # command line or the environment.
  if [[ -n ${NETRC:-} ]]; then
    [[ -f $NETRC ]] || { echo "NETRC ($NETRC) is not a file" >&2; exit 1; }
    mounts+=(--mount "$NETRC:$NETRC:none:bind,ro,x-create=file")
  fi
  # Extra read-only directories at the same path, comma-separated: the PithTrain arm's venv runs
  # its uv-managed interpreter from the host home.
  if [[ -n ${TIRX_EXTRA_RO_MOUNTS:-} ]]; then
    IFS=, read -ra extra_mounts <<< "$TIRX_EXTRA_RO_MOUNTS"
    for path in "${extra_mounts[@]}"; do
      mounts+=(--mount "$path:$path:none:bind,ro,x-create=dir")
    done
  fi
  # Where a held batch's alert and decision are exchanged (node_local_output.sh), on shared storage.
  if [[ -n ${TIRX_ALIGNMENT_DIR:-} ]]; then
    mounts+=(--mount "$TIRX_ALIGNMENT_DIR:$TIRX_ALIGNMENT_DIR:none:bind,rw,x-create=dir")
  fi
  # An extra writable directory at the same path (cluster_pithtrain_contexts.sh's output).
  if [[ -n ${TIRX_EXTRA_RW_MOUNT:-} ]]; then
    mounts+=(--mount "$TIRX_EXTRA_RW_MOUNT:$TIRX_EXTRA_RW_MOUNT:none:bind,rw,x-create=dir")
  fi
  environment=(--env "PYTHONPATH=$PYTHONPATH" --env "HOME=$RL_RUNTIME/home"
    --env "UV_CACHE_DIR=$RL_RUNTIME/home/uv-cache"
    --env "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"
    --env "HF_HUB_OFFLINE=1" --env "TRANSFORMERS_OFFLINE=1"
    --env "OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}"
    --env "FLASHINFER_WORKSPACE_BASE=$RL_RUNTIME/home/flashinfer"
    --env "TRITON_CACHE_DIR=$compile_cache/triton" --env "TORCHINDUCTOR_CACHE_DIR=$compile_cache/inductor"
    --env "CUDA_CACHE_PATH=$compile_cache/nv"
    --env "TIRX_RL_RUNTIME=$RL_RUNTIME"
    --env "TIRX_MEGATRON_SMOKE_OUTPUT=${TIRX_MEGATRON_SMOKE_OUTPUT:-$RL_REPO/workspace/megatron-smoke}")
  for name in MASTER_ADDR MASTER_PORT RANK WORLD_SIZE LOCAL_RANK \
      SLURM_JOB_ID SLURM_JOB_UID SLURM_JOB_USER \
      TIRX_SANDBOX_BACKEND TIRX_ENROOT_CONFIG TIRX_TASK_RUNTIME TIRX_SOURCE_EXECUTOR \
      TIRX_RL_CONFIG TIRX_RL_OUTPUT TIRX_KCORAL_URL TIRX_BRIDGE_OUTPUT TIRX_REPLAY_INPUT \
      TIRX_HF_CHECKPOINT TIRX_CONTEXT_REPLAY_RESULT PITH_TIRX_JUDGE_WAIT_SECONDS \
      TIRX_SGLANG_PYTHON TIRX_PITHTRAIN_REPLAY_OUTPUT \
      TIRX_DIAGNOSTIC_COMPACTION_TRIGGER TIRX_DIAGNOSTIC_TOKEN_BUDGET TIRX_DIAGNOSTIC_MAX_TURNS \
      TIRX_DIAGNOSTIC_TURN_TOKENS TIRX_DIAGNOSTIC_TASK \
      TIRX_PITHTRAIN_LOAD TIRX_RAY_ADDRESS TIRX_RAY_NUM_GPUS TIRX_RAY_TEMP TIRX_REPLAY_CP \
      TIRX_RUN_SCRIPT TIRX_ASYNC_STEPS TIRX_GROUPS_IN_FLIGHT TIRX_SAVE_EVERY TIRX_PROMPT_DATA \
      TIRX_CHECKPOINT_ROOT TIRX_RESUME TIRX_PITHTRAIN_RECOMPUTE \
      TIRX_ALIGNMENT_DIR TIRX_ALIGNMENT_POLICY TIRX_ALIGNMENT_LIMITS TIRX_ALIGNMENT_WAIT_MINUTES TIRX_ALIGNMENT_NO_ANSWER \
      TIRX_CHECK_ENGINE_WEIGHTS \
      TIRX_WANDB_NAME TIRX_WANDB_OFFLINE TIRX_WANDB_HOST NETRC TIRX_SLOT_CLASS TIRX_DRY_RUN; do
    if [[ -v $name ]]; then environment+=(--env "$name=${!name}"); fi
  done
  # A dry run has no GPU: keep Enroot's NVIDIA hook from looking for one.
  if [[ ${TIRX_DRY_RUN:-0} == 1 ]]; then environment+=(--env NVIDIA_VISIBLE_DEVICES=void); fi
  if [[ -v TIRX_RUNTIME_PROBE_OUTPUT ]]; then
    environment+=(--env "TIRX_RUNTIME_PROBE_OUTPUT=$TIRX_RUNTIME_PROBE_OUTPUT")
  fi
  if [[ ${TIRX_TRAINING_SLURM:-0} == 1 ]]; then
    # The private /etc hides the NVIDIA hook's linker cache. Rebuild only this
    # invocation's cache after driver mounts are visible, so Triton can find CUDA.
    exec enroot start --root "${mounts[@]}" "${environment[@]}" megatron \
      /usr/bin/env --chdir="$RL_REPO" /bin/bash -c \
      '/sbin/ldconfig && exec "$@"' bash "$@"
  fi
  exec enroot start --root "${mounts[@]}" "${environment[@]}" megatron \
    /usr/bin/env --chdir="$RL_REPO" "$@"
fi
exec apptainer exec --nv --cleanenv \
  --home "$RL_RUNTIME/home:/home/ruihangl" \
  --bind "$RL_REPO:$RL_REPO" \
  --bind "$RL_RUNTIME:$RL_RUNTIME" \
  --bind "$RL_CHECKPOINT:$RL_CHECKPOINT:ro" \
  --env "PYTHONPATH=$PYTHONPATH" \
  --env "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}" \
  --env "FLASHINFER_WORKSPACE_BASE=$RL_RUNTIME/home/flashinfer" \
  --env "TIRX_RL_RUNTIME=$RL_RUNTIME" \
  --env "HF_HUB_OFFLINE=1,TRANSFORMERS_OFFLINE=1,OMP_NUM_THREADS=4" \
  --env "MASTER_ADDR=${MASTER_ADDR:-127.0.0.1},MASTER_PORT=${MASTER_PORT:-29473},RANK=${RANK:-0},WORLD_SIZE=${WORLD_SIZE:-1},LOCAL_RANK=${LOCAL_RANK:-0}" \
  --env "TIRX_MEGATRON_SMOKE_OUTPUT=${TIRX_MEGATRON_SMOKE_OUTPUT:-$RL_REPO/artifacts/tirx-b200/rl-integration-20261112/megatron-smoke}" \
  ${TIRX_CHECKPOINT_ROOT:+--bind "$TIRX_CHECKPOINT_ROOT:$TIRX_CHECKPOINT_ROOT"} \
  --pwd "$RL_REPO" "$RL_RUNTIME/megatron.sif" "$@"
