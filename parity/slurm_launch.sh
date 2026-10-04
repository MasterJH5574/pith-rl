#!/bin/bash
# Run one arm of a parity pair across the nodes of a SLURM step. Node 0 runs the arm script, which
# starts the ray head; the other nodes join it as ray workers and exit when node 0 finishes.

set -uo pipefail

BACKEND=${1:?usage: slurm_launch.sh <backend> <task>}
TASK=${2:?usage: slurm_launch.sh <backend> <task>}
export PATH=${PARITY_BIN:?set to the bin directory of this arm environment}:$PATH
export MASTER_ADDR=${MASTER_ADDR:-$(getent hosts "$(scontrol show hostnames "$SLURM_STEP_NODELIST" | head -1)" | awk '{print $1}')}

# One per step, so a file left by an earlier run in the same allocation cannot stop the workers.
SENTINEL=logging/.parity-$SLURM_JOB_ID.$SLURM_STEP_ID.done

if [ "$SLURM_NODEID" = 0 ]; then
    rm -f "$SENTINEL"
    bash parity/run-qwen3-30B-A3B-$TASK-$BACKEND.sh
    rc=$?
    touch "$SENTINEL"
    exit $rc
fi

for _ in $(seq 60); do (echo > /dev/tcp/$MASTER_ADDR/6379) 2>/dev/null && break; sleep 5; done
ray start --address="$MASTER_ADDR:6379" --num-gpus 8 --disable-usage-stats
until [ -f "$SENTINEL" ]; do sleep 20; done
ray stop --force
rm -vf "$SENTINEL"
