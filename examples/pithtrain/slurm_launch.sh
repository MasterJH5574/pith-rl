#!/bin/bash
# Run the RL example across the nodes of a SLURM step. Node 0 runs the example script, which starts the
# ray head; the other nodes join it as ray workers and exit when node 0 finishes. Activate the
# environment built by build_pithtrain.sh before calling srun, and launch from the repository root.

set -uo pipefail

export MASTER_ADDR=${MASTER_ADDR:-$(getent hosts "$(scontrol show hostnames "$SLURM_STEP_NODELIST" | head -1)" | awk '{print $1}')}

# One per step, so a file left by an earlier run in the same allocation cannot stop the workers.
mkdir -p logging
SENTINEL=logging/.pithtrain-$SLURM_JOB_ID.$SLURM_STEP_ID.done

if [ "$SLURM_NODEID" = 0 ]; then
    rm -f "$SENTINEL"
    bash examples/pithtrain/run-qwen3-30B-A3B-rl.sh
    rc=$?
    touch "$SENTINEL"
    exit $rc
fi

for _ in $(seq 60); do (echo > /dev/tcp/$MASTER_ADDR/6379) 2>/dev/null && break; sleep 5; done
ray start --address="$MASTER_ADDR:6379" --num-gpus 8 --disable-usage-stats
until [ -f "$SENTINEL" ]; do sleep 20; done
ray stop --force
rm -vf "$SENTINEL"
