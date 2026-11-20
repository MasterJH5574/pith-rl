#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
output=${1:?Unique output directory required}
mkdir -p "$output"
exec > >(tee "$output/console.log") 2>&1
trap 'code=$?; printf "exit_code=%s\n" "$code" > "$output/exit-status.txt.tmp"; mv "$output/exit-status.txt.tmp" "$output/exit-status.txt"' EXIT
python="$PWD/workspace/runtime/controller-venv/bin/python"
"$python" -m unittest examples.tirx_agent.test_environment examples.tirx_agent.test_core examples.tirx_agent.test_b200 examples.tirx_agent.test_performance_reward -q
export TIRX_KCORAL_KEY="$PWD/workspace/ssh/kcoral"
export TIRX_KCORAL_KNOWN_HOSTS="$PWD/workspace/ssh/known_hosts"
export TIRX_RL_RUNTIME=$(readlink -f workspace/runtime)  # holds the kcoral request slots
bash setup/tirx-b200/rl/with_kcoral_tunnel.sh "$python" setup/tirx-b200/rl/probe_remote_cuda.py "$output/probe"
