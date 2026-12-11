# The Python API: run a kernel from a driver and check the outputs in NumPy.
import sys
sys.path.insert(0, '/workspace/.tirx')
import numpy as np
from run_kernel import run_kernel

x = np.random.default_rng(0).standard_normal((8, 8)).astype(np.float32)
out = run_kernel('/workspace/samples/affine.py', inputs={'X': x})
print('outputs', {k: (v.dtype.name, v.shape) for k, v in out.items()})
print('max error', float(np.abs(out['Y'] - (2 * x + 1)).max()))
