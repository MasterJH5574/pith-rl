#!/usr/bin/env bash
# One-time judge check of the MXFP8/NVFP4 oracles against FlashInfer (crosscheck_quant_oracles.py).
# Talks to the kcoral judge only: run it in a small CPU step of the allocation (like
# probe_remote_cuda.sh), when our kcoral-using runs can spare one request of up to 30 minutes.
# Evidence: workspace/quant-crosscheck/<job>.<step>/ (request.json, result.json, crosscheck.json).
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
export TIRX_KCORAL_KEY="$PWD/workspace/ssh/kcoral"
export TIRX_KCORAL_KNOWN_HOSTS="$PWD/workspace/ssh/known_hosts"
export TIRX_RL_RUNTIME=$(readlink -f workspace/runtime)  # holds the kcoral request slots
output="$PWD/workspace/quant-crosscheck/$SLURM_JOB_ID.$SLURM_STEP_ID"
mkdir -p "$output"
exec > >(tee "$output/console.log") 2>&1
bash setup/tirx-b200/rl/with_kcoral_tunnel.sh \
  workspace/runtime/controller-venv/bin/python setup/tirx-b200/rl/crosscheck_quant_oracles.py "$output"
