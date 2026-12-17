#!/usr/bin/env bash
# CPU-only: measure one task's reference-kernel CPU-gate time with a warm NumSim cache and print its
# derived CPU-gate budget (measure_cpu_gate_budget.py). Nothing is graded or activated. Run on the
# node holding the executor's local extraction (the image's prebuilt NumSim cache is built for that
# node's CPU), with 2 + gate_cpus free CPUs (the executor's sandbox_cpus without gate_cpus) and
# 40 GB. Evidence:
# workspace/cpu-gate-budget/<job>.<step>-<task>/ (summary.json, per-run timing and reports).
# usage: measure_cpu_gate_budget.sh <executor.json> <task> [--shape LABEL] [--kernel PATH] [--repeats N]
#   e.g. $S --cpus-per-task=10 --mem=40G --time=120 --job-name=pith-rl/cpu-gate-budget \
#          bash setup/tirx-b200/rl/measure_cpu_gate_budget.sh "$C/executor/executor.json" silu_and_mul
set -euo pipefail
: "${SLURM_JOB_ID:?Run in the authorized allocation}" "${SLURM_STEP_ID:?Run in a Slurm step}"
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
executor=$(readlink -f "${1:?executor.json}"); task=${2:?task}; shift 2
final="$PWD/workspace/cpu-gate-budget/$SLURM_JOB_ID.$SLURM_STEP_ID-$task"
output="/tmp/pith-rl-cpu-gate-budget-$SLURM_JOB_ID.$SLURM_STEP_ID-$task"
mkdir -p "$output"
exec > >(tee "$output/console.log") 2>&1
publish() { mkdir -p "$final" && cp -r "$output/." "$final/"; }
trap 'code=$?; printf "exit_code=%s\n" "$code" > "$output/exit-status.txt"; rm -rf "$output/workers"; publish || true' EXIT
python="$PWD/workspace/runtime/controller-venv/bin/python"
"$python" setup/tirx-b200/rl/measure_cpu_gate_budget.py "$executor" "$output" "$task" --evidence "$final" "$@"
