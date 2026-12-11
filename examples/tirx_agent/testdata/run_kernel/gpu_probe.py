# A model-style GPU script: compile a kernel file and check it on the GPU with Torch tensors.
import importlib.util

import torch
import tvm_tirx as tvm

spec = importlib.util.spec_from_file_location('affine', 'affine.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
executable = tvm.compile(tvm.IRModule({'main': module.affine.func}),
                         target=tvm.target.Target({'kind': 'cuda', 'arch': 'sm_100a'}))
x = torch.arange(64, dtype=torch.float32, device='cuda').reshape(8, 8)
y = torch.zeros_like(x)
executable(x, y)
torch.cuda.synchronize()
print('device', torch.cuda.get_device_name(0))
print('max error', float((y - (2 * x + 1)).abs().max()))
