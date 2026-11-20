# Model actions

Only parsed model tool calls are listed. Complete raw sampled tokens, log probabilities, observations, command logs and evaluator requests are in the trajectory archive.

## Action 1: run_command

```sh
cat /opt/tirx-docs/EXPLORATION.md
```

## Action 2: run_command

```sh
ls /opt/tirx-docs/tirx-wiki/references/ /opt/tirx-docs/tirx-wiki/references/repos/tirx-kernels/ 2>/dev/null; echo ---; cat /opt/tirx-docs/tirx-wiki/references/INDEX.md 2>/dev/null | head -80
```

## Action 3: run_command

```sh
find /opt/tirx-docs/tirx-wiki/references/repos/tirx-kernels/tirx_kernels -type f | head -40; echo ---; ls /opt/venv/lib/python3.12/site-packages/tirx_kernels/
```

## Action 4: run_command

```sh
ls /opt/venv/lib/python3.12/site-packages/tirx_kernels/gemm/; echo ---; head -50 /opt/venv/lib/python3.12/site-packages/tirx_kernels/gemm/*.py 2>/dev/null | head -80
```

## Action 5: run_command

```sh
wc -l /opt/venv/lib/python3.12/site-packages/tirx_kernels/gemm/fp16_bf16_gemm.py; sed -n '1,120p' /opt/venv/lib/python3.12/site-packages/tirx_kernels/gemm/fp16_bf16_gemm.py
```

## Action 6: run_command

```sh
grep -n 'def \|@txl\|txl\.' /opt/venv/lib/python3.12/site-packages/tirx_kernels/gemm/fp16_bf16_gemm.py | head -60
```

## Action 7: run_command

```sh
sed -n '1,100p' /opt/venv/lib/python3.12/site-packages/tirx_kernels/tirx_lite/__init__.py
```

## Action 8: run_command

```sh
grep -n 'def ' /opt/venv/lib/python3.12/site-packages/tirx_kernels/tirx_lite/idioms.py | head -60; echo ---; wc -l /opt/venv/lib/python3.12/site-packages/tirx_kernels/tirx_lite/idioms.py
```

## Action 9: run_command

```sh
sed -n '360,520p' /opt/venv/lib/python3.12/site-packages/tirx_kernels/gemm/fp16_bf16_gemm.py
```

## Action 10: run_command

```sh
sed -n '1,140p' /opt/venv/lib/python3.12/site-packages/tirx_kernels/tirx_lite/smem.py
```

## Action 11: run_command

```sh
sed -n '140,320p' /opt/venv/lib/python3.12/site-packages/tirx_kernels/tirx_lite/smem.py
```

## Action 12: run_command

```sh
sed -n '320,460p' /opt/venv/lib/python3.12/site-packages/tirx_kernels/tirx_lite/smem.py
```

## Action 13: run_command

```sh
sed -n '210,330p' /opt/venv/lib/python3.12/site-packages/tirx_kernels/tirx_lite/idioms.py
```

## Action 14: run_command

```sh
sed -n '330,470p' /opt/venv/lib/python3.12/site-packages/tirx_kernels/tirx_lite/idioms.py
```

## Action 15: run_command

```sh
grep -rn 'encode_instr_descriptor' /opt/venv/lib/python3.12/site-packages/tvm/ --include=*.py | grep -v test | head; echo ---; grep -rn 'def.*instr_desc\|INSTR_DESC\|idesc' /opt/venv/lib/python3.12/site-packages/tvm/tirx/cuda/*.py 2>/dev/null | head -20
```

## Action 16: run_command

```sh
grep -n 'encode_instr_descriptor_dense_uint32' /opt/venv/lib/python3.12/site-packages/tvm/backend/cuda/tile_primitive/gemm_async/tcgen05.py | head -3; sed -n '/def encode_instr_descriptor_dense_uint32/,/^def /p' /opt/venv/lib/python3.12/site-packages/tvm/backend/cuda/tile_primitive/gemm_async/tcgen05.py | head -80
```

## Action 17: run_command

```sh
grep -rn 'def encode_instr_descriptor_dense_uint32' /opt/venv/lib/python3.12/site-packages/tvm/ | head -3
```

## Action 18: run_command

```sh
sed -n '600,760p' /opt/venv/lib/python3.12/site-packages/tvm/backend/cuda/cpp/descriptors.py
```

## Action 19: run_command

```sh
sed -n '1,120p' /opt/venv/lib/python3.12/site-packages/tirx_kernels/tirx_lite/entry.py
```

## Action 20: run_command

```sh
grep -n 'def kernel\|class Kernel' /opt/venv/lib/python3.12/site-packages/tirx_kernels/tirx_lite/entry.py; sed -n "$(grep -n 'def kernel' /opt/venv/lib/python3.12/site-packages/tirx_kernels/tirx_lite/entry.py | head -1 | cut -d: -f1),+80p" /opt/venv/lib/python3.12/site-packages/tirx_kernels/tirx_lite/entry.py
```

## Action 21: run_command

```sh
wc -l /opt/venv/lib/python3.12/site-packages/tirx_kernels/tirx_lite/README.md; grep -n 'def \|@txl' /opt/venv/lib/python3.12/site-packages/tirx_kernels/tirx_lite/README.md | head -40
```

## Action 22: run_command

```sh
sed -n '1,120p' /opt/harness_check.py
```

## Action 23: run_command

```sh
find / -name 'exploration_contract*' -not -path '*/proc/*' 2>/dev/null | head; 
```

## Action 24: run_command

```sh
sed -n '1,200p' /opt/exploration_contract.py
```

## Action 25: run_command

```sh
sed -n '457,560p' /opt/venv/lib/python3.12/site-packages/tirx_kernels/tirx_lite/entry.py
```

## Action 26: run_command

```sh
python3 -c "
import tvm
from tvm.script import tirx as T
tbl = T.ptx
import re
names = [n for n in dir(tbl) if 'tcgen05' in n]
print(len(names))
for n in names: print(n)
" 2>/dev/null | head -80
```

## Action 27: run_command

```sh
python3 -c "
import tvm
from tvm.script import tirx as T
ns = T.ptx.tcgen05
names = [n for n in dir(ns) if not n.startswith('__')]
print(len(names))
for n in names: print(n)
" 2>/dev/null
```

## Action 28: run_command

```sh
python3 -c "
import tvm
from tvm.script import tirx as T
def show(name, obj):
    try:
        doc = (obj.__doc__ or '')[:600]
        print('=====', name)
        print(doc)
    except Exception as e:
        print(name, 'ERR', e)
show('alloc', T.ptx.tcgen05.alloc.cta_group__1.sync.aligned.shared__cta.b32)
show('ld', T.ptx.tcgen05.ld.sync.aligned.32x32b.x128.b32)
show('commit', T.ptx.tcgen05.commit.cta_group__1.mbarrier__arrive__one.shared__cluster.b64)
" 2>/dev/null
```

## Action 29: run_command

```sh
python3 -c "
import tvm
from tvm.script import tirx as T
print(type(T.ptx.tcgen05))
print(type(T.ptx.tcgen05.alloc))
print(type(T.ptx.tcgen05.alloc.cta_group__1))
" 2>&1 | tail -5
```

## Action 30: run_command

```sh
grep -n 'class _InstrChain\|def __getattr__\|def __call__\|def __getitem__' /opt/venv/lib/python3.12/site-packages/tvm/backend/cuda/ptx/engine.py | head; sed -n "$(grep -n 'class _InstrChain' /opt/venv/lib/python3.12/site-packages/tvm/backend/cuda/ptx/engine.py | head -1 | cut -d: -f1),+60p" /opt/venv/lib/python3.12/site-packages/tvm/backend/cuda/ptx/engine.py
```

## Action 31: run_command

```sh
grep -rln 'tcgen05' /opt/venv/lib/python3.12/site-packages/tvm/backend/cuda/ptx/ | head; echo ---; grep -rn 'tcgen05_mma\b\|tcgen05_ld\|tcgen05_alloc\|tcgen05_commit' /opt/venv/lib/python3.12/site-packages/tvm/backend/cuda/ptx/*.py | head -20
```

## Action 32: run_command

```sh
sed -n '11219,11320p' /opt/venv/lib/python3.12/site-packages/tvm/backend/cuda/ptx/table.py
```

## Action 33: run_command

```sh
sed -n '5150,5250p' /opt/venv/lib/python3.12/site-packages/tvm/backend/cuda/ptx/table.py
```

## Action 34: run_command

```sh
grep -n 'name="tcgen05_mma' /opt/venv/lib/python3.12/site-packages/tvm/backend/cuda/ptx/table.py; sed -n "$(grep -n 'name="tcgen05_mma_ss"' /opt/venv/lib/python3.12/site-packages/tvm/backend/cuda/ptx/table.py | head -1 | cut -d: -f1),+40p" /opt/venv/lib/python3.12/site-packages/tvm/backend/cuda/ptx/table.py
```

## Action 35: run_command

```sh
grep -n 'tcgen05_mma' /opt/venv/lib/python3.12/site-packages/tvm/backend/cuda/ptx/table.py | grep 'name=' | head
```

## Action 36: run_command

```sh
sed -n '11440,11520p' /opt/venv/lib/python3.12/site-packages/tvm/backend/cuda/ptx/table.py
```
