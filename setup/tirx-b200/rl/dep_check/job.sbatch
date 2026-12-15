#!/bin/bash
#SBATCH -p cpuonly
#SBATCH -A ci
#SBATCH --exclude=fs-mbz-cpu-012
#SBATCH -N 1
#SBATCH -n 1
# usage: sbatch -c <cpus> --mem=<mem> -J dc-<name> -o <log> job.sbatch <spec> <outdir> <par> <step_mem> <step_cpus>
# spec lines: <name> <task> <kernel.py> [extra args...]. Plain srun steps, no --overlap.
set -uo pipefail
G=/mnt/weka/shrd/ci/haok/pith-rl/dep-check
spec=$1 out=$2 par=$3 smem=$4 scpu=$5
J=/tmp/dc-$UID-$SLURM_JOB_ID
cleanup() { trap '' TERM INT; chmod -R u+w "${J:?}" 2>/dev/null; rm -rf -- "${J:?}"; echo "cleaned $J $(date -u +%FT%TZ)"; }
trap cleanup EXIT
trap 'exit 143' TERM INT
mkdir -p "$out"
srun -N1 -n1 --exact --cpus-per-task=$scpu --mem=$smem bash $G/rig/setup.sh < /dev/null || { echo setup failed; exit 1; }
[[ -e $J/ready ]] || { echo not ready; exit 1; }
n=0
while read -r name task kernel rest; do
  [[ -z $name || $name == \#* ]] && continue
  while (( $(jobs -rp | wc -l) >= par )); do sleep 5; done
  d=$out/$name
  [[ -e $d/summary.json ]] && continue
  srun -N1 -n1 --exact --cpus-per-task=$scpu --mem=$smem bash $G/rig/dep_step.sh "$name" "$task" "$kernel" "$d" nokeep $rest < /dev/null >> "$out/rows.jsonl" 2>> "$out/steps.err" &
  n=$((n+1)); sleep 2
done < "$spec"
wait
echo "== all done ($n runs) $(date -u +%FT%TZ)"
