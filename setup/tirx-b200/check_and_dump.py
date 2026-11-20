"""Trusted CPU-only runner for a source supplied on stdin inside a container."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np
import tvm
import tvm.tirx
from tirx_harness import synccheck,racecheck
from tirx_harness.dump_kernel import dump_module

source=sys.stdin.read()
path=Path('/workspace/check_kernel.py');path.write_text(source)
spec=importlib.util.spec_from_file_location('check_kernel',path)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
inputs={x:np.zeros((128,128),dtype='uint16') for x in ['A','B','C']}
result={'source_sha256':hashlib.sha256(source.encode()).hexdigest(),
        'tvm':tvm.__version__, 'target':'sm_100a',
        'synccheck':synccheck(module.gemm,inputs).to_dict(),
        'racecheck':racecheck(module.gemm,inputs).to_dict()}
target=tvm.target.Target({'kind':'cuda','arch':'sm_100a'})
with target:
 ex=tvm.compile(tvm.IRModule({'main':module.gemm}),target=target,tir_pipeline='tirx')
d=dump_module(ex,ptx=True,sass=True,arch='sm_100a')
result['dump']={'ok':d.ok,'errors':d.errors,'cuda':d.cuda,'ptx':d.ptx,'sass':d.sass,'ptxas':d.ptxas,'symbols':d.symbols}
print(json.dumps(result,indent=2))
