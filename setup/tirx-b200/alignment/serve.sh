#!/usr/bin/env bash
# serve.sh <task> <output dir> <judge tunnel port> [bridge args...]
# Run on the login node. Starts one CPU step in the allocation that serves bridge.py on this
# process's stdin/stdout (the MCP stream). The step's sandboxes nest inside it as the RL
# controller's do. ALIGN_JOB and ALIGN_NODE (required) name the allocation and the node; ALIGN_MINUTES
# bounds the step. Other ALIGN_* variables (ALIGN_EXECUTOR, ALIGN_RL_CONFIG) reach step.sh.
#
# The step outlives this connection: srun runs in its own session, reads a FIFO this script feeds
# and writes a file this script follows. A client that kills its server (pi and Codex do, on exit)
# then only closes the FIFO, which the bridge reads as end of input, so it still runs its final
# evaluation and archives the workspace instead of being cancelled with the connection.
set -euo pipefail
: "${ALIGN_JOB:?Set ALIGN_JOB to the Slurm allocation}" "${ALIGN_NODE:?Set ALIGN_NODE to a node of it}"
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
task=${1:?task} out=${2:?output directory} port=${3:?judge tunnel port}
shift 3
mkdir -p "$out"
relay=$(mktemp -d /tmp/pith-rl-alignment-relay.XXXXXX)
mkfifo "$relay/in"
: > "$relay/out"
setsid nohup bash -c '
  srun --jobid="$0" --overlap --gres=none -w "$1" -N1 -n1 --cpus-per-task=2 --mem=8G --time="$2" \
    --job-name=pith-rl/alignment --export=ALL bash "$3/step.sh" "${@:5}" < "$4/in" > "$4/out" 2>> "$6/srun.stderr"
  echo "srun exit $? $(date -u +%FT%TZ)" >> "$6/srun.stderr"
  rm -rf -- "$4"
' "$ALIGN_JOB" "$ALIGN_NODE" "${ALIGN_MINUTES:-150}" "$here" "$relay" \
  "$task" "$out" "$port" "$@" < /dev/null > /dev/null 2>&1 &
exec 3> "$relay/in"
tail -n +1 -F "$relay/out" 2>/dev/null &
follower=$!
cat >&3 || true
exec 3>&-
kill "$follower" 2>/dev/null || true
