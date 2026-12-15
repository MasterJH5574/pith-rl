#!/bin/bash
# One prototype dependency check in the private image. usage: dep_step.sh <name> <task> <kernel.py> <outdir> [keep] [-- extra args]
set -uo pipefail
. /mnt/weka/shrd/ci/haok/pith-rl/dep-check/rig/env.sh
name=$1 task=$2 kernel=$3 out=$4 keep=${5:-}
shift 5 2>/dev/null || shift $#
extra="$*"
cpus=${SLURM_CPUS_PER_TASK:-4}
W=$J/w-$name-${SLURM_STEP_ID:-x}
[[ $keep == keep ]] && W=$J/keep-ws
mkdir -p "$W/out" "$out"
[[ -d $J/numsim-cache ]] && mkdir -p "$W/.cache" && cp -a "$J/numsim-cache" "$W/.cache/tirx-numsim"
[[ $kernel == "$W/kernel.py" ]] || cp "$kernel" "$W/kernel.py"
cg=/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup | sed -E "s#(/step_[^/]+).*#\1#")
t0=$(date +%s.%N)
enroot start --root --rw --mount "$W:/workspace" gate /bin/bash -c "
  export PATH=/opt/venv/bin:/opt/cargo/bin:/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin HOME=/workspace CARGO_HOME=/workspace/cargo RUSTUP_HOME=/opt/rustup TIRX_TASK=$task CARGO_NET_OFFLINE=true OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TVM_FFI_CACHE_DIR=/tmp/tvm-ffi TVM_CACHE_DIR=/tmp/tvm-cache CUDA_VISIBLE_DEVICES= NVIDIA_VISIBLE_DEVICES=void PYTHONDONTWRITEBYTECODE=1 DEP_WORKERS=$cpus ${DEP_ENV:-}
  cd /workspace && mkdir -p /workspace/cargo && cp -r /opt/cargo/registry /workspace/cargo/ &&
  python /opt/dependency_check.py /workspace/out/result.json /workspace/kernel.py --save-inputs /workspace/out/inputs $extra > /workspace/out/stdout 2> /workspace/out/stderr; echo \$? > /workspace/out/rc"
t1=$(date +%s.%N)
peak=$(cat "$cg/memory.peak" 2>/dev/null || echo NA)
cp -r "$W/out/." "$out/"
python3 - "$out" "$name" "$task" "$t0" "$t1" "$peak" "$cpus" "$(hostname)" <<'PY'
import json, sys
out, name, task, t0, t1, peak, cpus, host = sys.argv[1:]
row = {'name': name, 'task': task, 'cpus': int(cpus), 'seconds': round(float(t1) - float(t0), 1),
       'cgroup_peak_gb': round(int(peak) / 2**30, 2) if peak.isdigit() else peak, 'host': host}
try:
    r = json.load(open(out + '/result.json'))
    row.update({k: r.get(k) for k in ('verdict', 'selection', 'classes', 'chosen_clusters', 'launch', 'runs',
                                      'cluster_runs', 'timings', 'deterministic', 'refused', 'error')})
    row['findings'] = (r.get('findings') or [])[:2]
    row['severity'] = r.get('severity')
    if row.get('error'):
        row['error'] = row['error'][-600:]
except Exception as e:
    row['error'] = 'no result: ' + repr(e)
open(out + '/summary.json', 'w').write(json.dumps(row) + '\n')
print(json.dumps(row), flush=True)
PY
[[ $keep == keep ]] || rm -rf -- "${W:?}"
