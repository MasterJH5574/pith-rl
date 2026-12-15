#!/bin/bash
# Step 1: extract the v12q image privately, mount the checkout's pinned gate and task files over /opt
# (as enroot_worker does), add the prototype, warm a NumSim cache with one control kernel.
set -uo pipefail
. /mnt/weka/shrd/ci/haok/pith-rl/dep-check/rig/env.sh
mkdir -p "$J"/{data,run,cache,tmp,config}; chmod 700 "$J"
echo "== $(hostname) checkout=$CHECKOUT $(date -u +%FT%TZ)"
enroot create --name gate "$IMG" > "$J/create.log" 2>&1 || { tail "$J/create.log"; exit 1; }
R=$J/data/gate
python3 - "$CHECKOUT" "$R" <<'PY' || exit 1
import os, shutil, sys
sys.path.insert(0, sys.argv[1])
from examples.tirx_agent import task_registry as t
root = sys.argv[2]
files = {d: t.BASE / p['source'] for d, p in t.gate_file_pins().items()}
for name in ('gqa_prefill_d256', 'gqa_causal_prefill', 'gqa_window_attention'):
    files.update(t.task_mounts(name))
for dest, src in files.items():
    os.makedirs(os.path.dirname(root + dest), exist_ok=True); shutil.copyfile(src, root + dest)
print('mounted', len(files))
PY
cp "$G/rig/dependency_check.py" "$R/opt/dependency_check.py"
mkdir -p "$J/warm"
W=$J/keep-ws; mkdir -p "$W/out"
cp "$CHECKOUT/setup/tirx-b200/rl/controls/gqa_causal_prefill.py" "$W/kernel.py" 2>/dev/null || cp "$G/kernels/fixed.py" "$W/kernel.py"
bash "$G/rig/dep_step.sh" warm gqa_causal_prefill "$W/kernel.py" "$J/warm" keep < /dev/null || echo "warm failed"
cat "$J/warm/stdout" 2>/dev/null | tail -2
if [[ -d $J/keep-ws/.cache/tirx-numsim ]]; then mv "$J/keep-ws/.cache/tirx-numsim" "$J/numsim-cache"; fi
rm -rf -- "${J:?}/keep-ws"
echo "== warmed $(du -sh "$J/numsim-cache" 2>/dev/null | cut -f1) $(date -u +%FT%TZ)"
touch "$J/ready"
