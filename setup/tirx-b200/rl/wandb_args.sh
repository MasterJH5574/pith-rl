# Sourced by run_smoke_pithtrain.sh and run_async_pithtrain.sh (inside the container): sets wandb_args.
# TIRX_WANDB_NAME=<run name> logs to W&B project PithRL/tirx-b200-rl on TIRX_WANDB_HOST (default the
# Forge host https://api.forge.coreweave.com, exported as WANDB_BASE_URL), as one run whose id is the
# name, so every attempt of a preempted run resumes the same run (WANDB_RESUME=allow).
# TIRX_WANDB_OFFLINE=1 writes that run offline under $TIRX_RL_OUTPUT/wandb instead. Without a name
# W&B is off. Credentials come only from the netrc file NETRC names (megatron_env.sh mounts it read-only;
# cluster_one_step_pithtrain.sh verifies the login with wandb_login_check.py); never a key on the
# command line or in env.
wandb_args=()
if [[ -n ${TIRX_WANDB_NAME:-} ]]; then
  [[ $TIRX_WANDB_NAME =~ ^[A-Za-z0-9._-]{1,128}$ ]] || {
    echo "TIRX_WANDB_NAME ($TIRX_WANDB_NAME) must be letters, digits, '.', '_' or '-'" >&2; exit 2; }
  case ${TIRX_WANDB_OFFLINE:-0} in
    0) wandb_mode=online ;;
    1) wandb_mode=offline ;;
    *) echo "TIRX_WANDB_OFFLINE ($TIRX_WANDB_OFFLINE) must be 0 or 1" >&2; exit 2 ;;
  esac
  export WANDB_BASE_URL=${TIRX_WANDB_HOST:-https://api.forge.coreweave.com}
  export WANDB_RUN_ID=$TIRX_WANDB_NAME WANDB_RESUME=allow WANDB_MODE=$wandb_mode
  wandb_args=(--use-wandb --wandb-mode "$wandb_mode" --wandb-host "$WANDB_BASE_URL"
    --wandb-team PithRL --wandb-project tirx-b200-rl --wandb-group "$TIRX_WANDB_NAME"
    --disable-wandb-random-suffix --wandb-dir "$TIRX_RL_OUTPUT/wandb")
elif [[ ${TIRX_WANDB_OFFLINE:-0} != 0 ]]; then
  echo 'TIRX_WANDB_OFFLINE needs TIRX_WANDB_NAME (the run name)' >&2; exit 2
fi
